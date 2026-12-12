# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`ChatStreamProcessor` applies the per choice rules that chat streaming and
streaming chat derender must share which means both emit the same deltas."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.chat_completion.sampling_policy import (
    QWEN3_8,
    VendorState,
)
from vllm.entrypoints.openai.chat_completion.stream_processor import (
    ChatStreamProcessor,
)
from vllm.parser.engine.registered_adapters import Qwen3ParserReasoningAdapter
from vllm.parser.parser_manager import ParserManager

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


def _processor(request, parser) -> ChatStreamProcessor:
    return ChatStreamProcessor(
        request, parser, enable_auto_tools=True, parser_cls=PARSER_CLS
    )


def _tool_call(index: int) -> DeltaToolCall:
    return DeltaToolCall(
        id=f"call_{index}",
        index=index,
        function=DeltaFunctionCall(name="f", arguments="{}"),
    )


def test_tool_calls_set_finish_reason_and_respect_parallel_tool_calls():
    """A streamed tool call turns a later `stop` into `tool_calls` and
    `parallel_tool_calls=False` keeps only the first call."""
    parser = MagicMock()
    parser.parse_delta.side_effect = [
        DeltaMessage(tool_calls=[_tool_call(0), _tool_call(1)]),
        None,
    ]
    processor = _processor(
        _request(tools=TOOLS, tool_choice="auto", parallel_tool_calls=False), parser
    )

    delta, finish_reason = processor.step("x", [1], None, [0])
    assert delta is not None
    assert [tc.index for tc in delta.tool_calls] == [0]
    assert finish_reason is None

    delta, finish_reason = processor.step("", [2], "stop", [0])
    assert delta is None
    assert finish_reason == "tool_calls"
    assert processor.num_output_tokens == 2


@pytest.mark.parametrize("tool_choice", ["none", None])
def test_drops_tool_calls_like_non_streaming(tool_choice):
    """Tool calls the parser extracts for `"none"` (Harmony ignores it) or
    null are dropped like on the non-streaming path. A delta left empty is
    not sent and `finish_reason` stays `stop`."""
    parser = MagicMock()
    parser.parse_delta.side_effect = [
        DeltaMessage(content="text", tool_calls=[_tool_call(0)]),
        DeltaMessage(tool_calls=[_tool_call(0)]),
    ]
    request = _request(tools=TOOLS)
    request.tool_choice = tool_choice
    processor = _processor(request, parser)

    delta, _ = processor.step("x", [1], None, [0])
    assert delta == DeltaMessage(content="text")

    delta, finish_reason = processor.step("y", [2], "stop", [0])
    assert delta is None
    assert finish_reason == "stop"


def test_finished_without_output_skips_parser():
    """A choice that finishes before generating anything sends an empty
    delta without asking the parser."""
    parser = MagicMock()
    processor = _processor(_request(), parser)

    delta, finish_reason = processor.step("", [], "length", [0])

    assert delta == DeltaMessage()
    assert finish_reason == "length"
    parser.parse_delta.assert_not_called()


def test_hidden_reasoning_hides_metadata_only_with_a_parser():
    """Logprobs and token IDs are hidden only when there is reasoning to hide."""
    request = _request(include_reasoning=False)
    assert _processor(request, MagicMock()).hide_metadata
    assert not _processor(request, None).hide_metadata


class _TinyTokenizer:
    """ASCII tokenizer plus the special markers the qwen3 parser scans."""

    def __init__(self) -> None:
        self._vocab = {
            "<think>": 200,
            "</think>": 201,
            "<tool_call>": 202,
            "</tool_call>": 203,
        }
        self._id_to_text = {v: k for k, v in self._vocab.items()}
        self.all_special_tokens = list(self._vocab)
        self.all_special_ids = list(self._vocab.values())

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def decode(self, token_ids: list[int]) -> str:
        return "".join(
            self._id_to_text.get(token_id, chr(token_id)) for token_id in token_ids
        )


def _ascii_ids(text: str) -> list[int]:
    return [ord(c) for c in text]


def test_qwen_vendor_answer_budget_streams_with_real_reasoning_parser():
    """The qwen answer-only budget must use the composed parser's public API.

    This is the production streaming shape: qwen3 reasoning plus qwen3_xml
    tools composed by `ParserManager`, with the qwen vendor profile active.
    """
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen3_xml",
        reasoning_parser_name="qwen3",
        enable_auto_tools=True,
    )
    assert parser_cls is not None
    parser = parser_cls(
        _TinyTokenizer(),
        chat_template_kwargs={"enable_thinking": True},
    )
    assert isinstance(parser.reasoning_parser, Qwen3ParserReasoningAdapter)

    processor = ChatStreamProcessor(
        _request(max_tokens=8),
        parser,
        enable_auto_tools=True,
        parser_cls=parser_cls,
        policy=QWEN3_8,
        vendor_state=VendorState(thinking=True, body_limit=8),
    )

    delta, _ = processor.step("think", _ascii_ids("think"), None, None)
    assert delta is not None
    assert delta.reasoning == "think"

    delta, _ = processor.step("</think>", [201], None, None)
    assert delta is None or not delta.content

    delta, _ = processor.step("\n\nHello", _ascii_ids("\n\nHello"), None, None)
    assert delta is not None
    assert delta.content == "Hello"
    assert processor.answer_tokens == 7
