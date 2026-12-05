# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Output-stage rules of a vendor API profile.

The hosted APIs strip the blank line their template emits after the thinking
block, cap the answer (not the reasoning) at ``max_tokens``, and report
``tool_calls`` / ``function_call`` as the finish reason whenever a call was
emitted. Models without a profile keep vLLM's own rules.
"""

import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from vllm.entrypoints.generate.base.protocol import (
    DeltaMessage,
)
from vllm.entrypoints.openai.chat_completion import sampling_policy as sp
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.chat_completion.sampling_policy import VendorState
from vllm.entrypoints.openai.chat_completion.stream_processor import (
    ChatStreamProcessor,
)
from vllm.entrypoints.serve.utils.tool_calls_utils import resolve_finish_reason

TOOLS = [
    {
        "type": "function",
        "function": {"name": "f", "parameters": {"type": "object"}},
    }
]
PARSER_CLS: Any = SimpleNamespace(tool_parser_cls=object)


def _request(**kwargs) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], **kwargs
    )


def _profile(**overrides) -> sp.VendorProfile:
    base = {
        "name": "test",
        "thinking_style": "qwen",
        "gate": lambda data: data,
        "sampling": lambda inputs: inputs,
        "state": lambda raw: VendorState(thinking=True),
    }
    base.update(overrides)
    return sp.VendorProfile(**base)


def _processor(request, parser, policy=None, state=None) -> ChatStreamProcessor:
    return ChatStreamProcessor(
        request,
        parser,
        enable_auto_tools=True,
        parser_cls=PARSER_CLS,
        policy=policy,
        vendor_state=state,
    )


# ---------------------------------------------------------------------------
# finish_reason
# ---------------------------------------------------------------------------


def test_unprofiled_tool_calls_keep_vllm_rules():
    request = _request(tools=TOOLS, tool_choice="auto")
    # vLLM only reports tool_calls when the engine stopped on its own.
    assert resolve_finish_reason("stop", request, True) == "tool_calls"
    assert resolve_finish_reason("length", request, True) == "length"


def test_profiled_tool_calls_always_report_tool_calls():
    request = _request(tools=TOOLS, tool_choice="auto")
    assert resolve_finish_reason("stop", request, True, profiled=True) == "tool_calls"
    # A truncated call is still a call for a profiled family.
    assert resolve_finish_reason("length", request, True, profiled=True) == "tool_calls"


def test_profiled_legacy_functions_use_the_legacy_spelling():
    request = _request(tools=TOOLS)
    assert (
        resolve_finish_reason(
            "stop", request, True, profiled=True, legacy_functions=True
        )
        == "function_call"
    )


def test_profiled_without_tool_calls_keeps_the_engine_reason():
    request = _request()
    assert resolve_finish_reason("stop", request, False, profiled=True) == "stop"
    assert resolve_finish_reason("length", request, False, profiled=True) == "length"


# ---------------------------------------------------------------------------
# trailing blank line
# ---------------------------------------------------------------------------


def test_profile_strips_the_template_blank_line():
    policy = _profile(strip_leading_newlines=True)
    processor = _processor(_request(), None, policy, VendorState(thinking=True))

    delta, _ = processor.step("\n\nHello", [1, 2, 3], None, [0])
    assert delta is not None
    assert delta.content == "Hello"


def test_profile_keeps_newlines_inside_the_answer():
    policy = _profile(strip_leading_newlines=True)
    processor = _processor(_request(), None, policy, VendorState(thinking=True))

    processor.step("Hello\n", [1], None, [0])
    delta, _ = processor.step("\nworld", [2], None, [0])
    assert delta is not None
    assert delta.content == "\nworld"


def test_profile_does_not_emit_a_blank_only_delta():
    policy = _profile(strip_leading_newlines=True)
    parser = MagicMock()
    parser.parse_delta.side_effect = [DeltaMessage(content="\n\n"), None]
    processor = _processor(_request(), parser, policy, VendorState(thinking=True))

    delta, finish_reason = processor.step("\n\n", [1], None, [0])
    assert delta is None
    assert finish_reason is None


def test_unprofiled_keeps_the_blank_line():
    processor = _processor(_request(), None)
    delta, _ = processor.step("\n\nHello", [1, 2, 3], None, [0])
    assert delta is not None
    assert delta.content == "\n\nHello"


# ---------------------------------------------------------------------------
# answer-only max_tokens
# ---------------------------------------------------------------------------


class _ReasoningParser:
    """Everything up to and including ``-1`` counts as reasoning."""

    def __init__(self) -> None:
        self.saw_end = False

    def parse_delta(self, **_kwargs):
        return DeltaMessage(content="x")

    def is_reasoning_end(self, input_ids):
        if -1 in input_ids:
            self.saw_end = True
        return self.saw_end

    def extract_content_ids(self, input_ids):
        ids = list(input_ids)
        if -1 not in ids:
            return []
        return ids[ids.index(-1) + 1 :]

    def count_reasoning_tokens(self, token_ids):
        ids = list(token_ids)
        if -1 in ids:
            return ids.index(-1) + 1
        return len(ids)


def test_answer_budget_counts_only_answer_tokens():
    policy = _profile(answer_only_max_tokens=True)
    parser = _ReasoningParser()
    state = VendorState(thinking=True, body_limit=1)
    processor = _processor(_request(), parser, policy, state)

    # Two reasoning tokens: nothing counts against the budget yet.
    processor.step("think", [7, 8], None, [0])
    assert processor.budget_spent is False
    assert processor.take_abort_request() is False

    # The chunk that closes reasoning is still reasoning (the end marker is
    # part of it), so the answer budget is still untouched.
    processor.step("done-", [9, -1], None, [0])
    assert processor.budget_spent is False

    # The first real answer token reaches a budget of 1.
    processor.step("x", [10], None, [0])
    assert processor.budget_spent is True
    assert processor.take_abort_request() is True
    # The flag is one-shot: the caller aborts the engine once.
    assert processor.take_abort_request() is False


def test_answer_budget_maps_abort_to_length():
    policy = _profile(answer_only_max_tokens=True)
    parser = _ReasoningParser()
    state = VendorState(thinking=True, body_limit=1)
    processor = _processor(_request(), parser, policy, state)

    processor.step("-", [-1], None, [0])
    _delta, finish_reason = processor.step("", [10], "abort", [0])
    assert finish_reason == "length"


def test_answer_budget_ignored_without_thinking():
    policy = _profile(answer_only_max_tokens=True)
    processor = _processor(
        _request(), None, policy, VendorState(thinking=False, body_limit=1)
    )

    assert processor.body_limit is None
    processor.step("abcdef", [1, 2, 3, 4, 5, 6], None, [0])
    assert processor.budget_spent is False


def test_answer_budget_counting_is_incremental_not_quadratic():
    """Long reasoning must not re-walk the whole generation on every chunk.

    The previous implementation recounted ``count_reasoning_tokens(tuple(all
    generated ids))`` per chunk, which is quadratic; 20K thinking tokens stalled
    the API event loop for seconds. Counting is now incremental, so the
    whole-generation recount is never called and the loop stays cheap.
    """
    policy = _profile(answer_only_max_tokens=True)
    parser = _ReasoningParser()
    state = VendorState(thinking=True, body_limit=131072)
    processor = _processor(_request(), parser, policy, state)

    parser.count_reasoning_calls = 0
    original = parser.count_reasoning_tokens

    def counting(ids):
        parser.count_reasoning_calls += 1
        return original(ids)

    parser.count_reasoning_tokens = counting

    started = time.perf_counter()
    for _ in range(20_000):
        processor.step("t", [7], None, [0])
    elapsed = time.perf_counter() - started

    # The primary guard: the whole-generation recount is never called.
    assert parser.count_reasoning_calls == 0
    # Sanity bound only - the laptop/container this runs on may be slow, but a
    # quadratic implementation takes seconds here (0.15/0.64/2.44s at 5K/10K/20K).
    assert elapsed < 1.0, f"20K thinking chunks took {elapsed:.3f}s"
    assert processor.budget_spent is False


def test_deltas_after_the_budget_is_spent_are_dropped():
    """Once the answer budget is spent the engine is aborting; a tail it still
    emits must not reach the client."""
    policy = _profile(answer_only_max_tokens=True)
    parser = _ReasoningParser()
    state = VendorState(thinking=True, body_limit=1)
    processor = _processor(_request(), parser, policy, state)

    processor.step("-", [-1], None, [0])
    first, _ = processor.step("answer", [10], None, [0])
    assert first is not None
    assert processor.budget_spent is True

    tail, _ = processor.step("more", [11], None, [0])
    assert tail is None


def test_finish_reason_is_not_rewritten_when_the_gate_is_off(monkeypatch):
    """Both switches off must restore plain vLLM behaviour, even though the
    process still knows which profile the model belongs to."""
    from vllm.entrypoints.openai.chat_completion import sampling_policy as sp

    monkeypatch.setattr(sp.envs, "VLLM_VENDOR_SAMPLING_POLICY", False, raising=False)
    monkeypatch.setattr(sp.envs, "VLLM_VENDOR_API_PROFILE", False, raising=False)

    policy = _profile(answer_only_max_tokens=True)
    processor = _processor(_request(), None, policy, VendorState(thinking=False))

    _delta, finish_reason = processor.step("", [1], "stop", [0])
    assert finish_reason == "stop"
