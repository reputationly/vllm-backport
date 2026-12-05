# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING, NamedTuple

from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.entrypoints.openai.chat_completion.message_assembly import (
    keeps_tool_calls,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.serve.utils.tool_calls_utils import (
    maybe_filter_parallel_tool_calls,
    resolve_finish_reason,
)
from vllm.entrypoints.openai.chat_completion.sampling_policy import (
    profile_gate_enabled as vendor_profile_enabled,
)
from vllm.parser.abstract_parser import Parser

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.sampling_policy import (
        VendorProfile,
        VendorState,
    )


class ChatStreamStep(NamedTuple):
    delta: DeltaMessage | None
    """None when the parser has nothing to emit for this chunk yet."""
    finish_reason: str | None
    """The chat `finish_reason` or None while the choice is still running."""


class ChatStreamProcessor:
    """Turn one chat choice generated chunks into stream deltas.

    Shared by `OpenAIServingChat` streaming and streaming chat derender, so
    both emit the same `reasoning` / `content` / `tool_calls` deltas and
    `finish_reason` for the same chunks. Use one instance per choice and call
    `step` once per chunk, in order and with the chunking the engine produced.
    """

    def __init__(
        self,
        request: ChatCompletionRequest,
        parser: Parser | None,
        *,
        enable_auto_tools: bool,
        parser_cls: type[Parser] | None,
        policy: "VendorProfile | None" = None,
        vendor_state: "VendorState | None" = None,
    ) -> None:
        self.request = request
        self.parser = parser
        self.keep_tool_calls = keeps_tool_calls(
            request, enable_auto_tools=enable_auto_tools, parser_cls=parser_cls
        )
        self.num_output_tokens = 0
        self.tools_streamed = False
        # Logprobs and token IDs would leak hidden reasoning through decoded
        # logprob tokens or raw IDs, so callers drop both on every chunk.
        self.hide_metadata = parser is not None and not request.include_reasoning
        # Vendor profile (see sampling_policy.py): models without one keep
        # vLLM's own finish_reason and output rules.
        self.policy: VendorProfile | None = policy
        self._vendor_state: VendorState | None = vendor_state
        self.body_limit = (
            vendor_state.body_limit
            if (
                policy is not None
                and policy.answer_only_max_tokens
                and vendor_state is not None
                and vendor_state.thinking
            )
            else None
        )
        self.generated_token_ids: list[int] = []
        self.answer_tokens = 0
        self.answer_started = self.body_limit is not None and (
            parser is None or not vendor_state.thinking
        )
        self.budget_spent = False
        self._abort_requested = False
        self.content_started = False

    def step(
        self,
        delta_text: str,
        delta_token_ids: list[int],
        finish_reason: str | None,
        prompt_token_ids: list[int] | None,
    ) -> ChatStreamStep:
        """Parse one chunk and resolve its chat `finish_reason`.

        Args:
            delta_text: Text decoded from this chunk's tokens.
            delta_token_ids: This chunk's token IDs.
            finish_reason: The engine finish reason. None if not finished.
            prompt_token_ids: Prompt token IDs if known.

        Returns:
            The delta to stream, filtered for `tool_choice` and
            `parallel_tool_calls`, and the chat `finish_reason`.

        """
        delta: DeltaMessage | None
        if not delta_text and not delta_token_ids and not self.num_output_tokens:
            # Finished without output. Send the final chunk unparsed.
            delta = DeltaMessage()
        elif self.parser is not None:
            delta = self.parser.parse_delta(
                delta_text=delta_text,
                delta_token_ids=delta_token_ids,
                request=self.request,
                prompt_token_ids=prompt_token_ids,
                finished=finish_reason is not None,
            )
            if delta is not None and delta.tool_calls:
                if self.keep_tool_calls:
                    self.tools_streamed = True
                else:
                    delta.tool_calls = []
                    if not delta.content and not delta.reasoning:
                        delta = None
        else:
            delta = DeltaMessage(content=delta_text)
        self.num_output_tokens += len(delta_token_ids)
        self.generated_token_ids.extend(delta_token_ids)

        if delta is not None and self.policy is not None:
            delta = self._apply_profile_output(delta)

        was_spent = self.budget_spent
        self._count_answer_tokens(delta_token_ids)
        if was_spent:
            # The budget was already spent before this chunk: the engine is
            # shutting down, so drop whatever tail it still emits.
            delta = None

        if delta is not None:
            delta = maybe_filter_parallel_tool_calls(delta, self.request)
        if finish_reason is not None:
            if self.budget_spent and finish_reason in ("abort", "cancelled"):
                # We stopped the engine at the answer-only budget; the hosted
                # API reports that as a length cap, not an abort.
                finish_reason = "length"
            finish_reason = resolve_finish_reason(
                finish_reason,
                self.request,
                self.tools_streamed,
                profiled=self.policy is not None and vendor_profile_enabled(),
                legacy_functions=self._legacy_functions,
            )
        return ChatStreamStep(delta, finish_reason)

    def take_abort_request(self) -> bool:
        """Whether the answer-only budget was just spent; clears the flag."""
        requested, self._abort_requested = self._abort_requested, False
        return requested

    @property
    def _legacy_functions(self) -> bool:
        state = self._vendor_state
        return bool(state is not None and state.legacy_functions)

    def _apply_profile_output(self, delta: DeltaMessage) -> DeltaMessage | None:
        """Profile output rules: drop the blank line a template emits."""
        assert self.policy is not None
        if (
            vendor_profile_enabled()
            and self.policy.strip_leading_newlines
            and not self.content_started
            and delta.content
        ):
            stripped = delta.content.lstrip("\n")
            if stripped or delta.reasoning or delta.tool_calls:
                delta.content = stripped
            else:
                return None
        if delta.content and not delta.content.isspace():
            self.content_started = True
        return delta

    def _count_answer_tokens(self, delta_token_ids: list[int]) -> bool:
        """Track the answer-only budget (design D2) and report when it is spent.

        Counted from the token IDs rather than the decoded text - markdown
        answers stream in tiny whitespace-only chunks, which would make a
        text-based count undershoot the budget - and counted incrementally:
        re-walking the whole generation on every chunk is quadratic in the
        number of thinking tokens, which stalls the API event loop on long
        reasoning. The reasoning/answer boundary is crossed at most once.
        """
        if self.body_limit is None or self.budget_spent:
            return self.budget_spent
        delta_ids = list(delta_token_ids)
        if delta_ids and not self.answer_started:
            if self.parser is None or self.parser.is_reasoning_end(list(delta_ids)):
                self.answer_started = True
                if self.parser is not None:
                    delta_ids = self.parser.extract_content_ids(list(delta_ids))
            else:
                delta_ids = []
        self.answer_tokens += len(delta_ids)
        if self.answer_tokens >= self.body_limit:
            self.budget_spent = True
            self._abort_requested = True
        return self.budget_spent
