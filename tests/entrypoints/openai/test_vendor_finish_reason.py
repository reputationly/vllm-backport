# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""finish_reason decisions at the serving boundary.

The vendor profiles deliberately change one thing about tool calls: every
emitted call reports ``finish_reason="tool_calls"``, including a named
``tool_choice`` where vLLM itself says ``"stop"``. A model without a profile
must keep vLLM's own rule, because OpenAI clients gate tool execution on this
field -- regressing it silently breaks their tool loop.
"""

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
)
from vllm.entrypoints.serve.utils.tool_calls_utils import resolve_finish_reason

NAMED = ChatCompletionNamedToolChoiceParam(
    function={"name": "f"}, type="function"
)


class _Request:
    """Only the attributes ``resolve_finish_reason`` reads."""

    def __init__(self, tool_choice) -> None:
        self.tool_choice = tool_choice


@pytest.mark.parametrize(
    "profiled,tool_choice,tool_calls_made,engine_reason,expected",
    [
        # no profile: vLLM's rule
        (False, "auto", True, "stop", "tool_calls"),
        (False, "auto", False, "stop", "stop"),
        # a named tool_choice reports "stop" without a profile
        (False, NAMED, True, "stop", "stop"),
        # no emitted call: the engine's own reason passes through
        (False, "required", False, "stop", "stop"),
        (False, "required", False, "length", "length"),
        # with a profile every emitted call is a tool call
        (True, "auto", True, "stop", "tool_calls"),
        (True, NAMED, True, "stop", "tool_calls"),
        (True, None, False, "stop", "stop"),
    ],
)
def test_tool_calls_finish_reason(
    profiled, tool_choice, tool_calls_made, engine_reason, expected
):
    assert (
        resolve_finish_reason(
            engine_reason, _Request(tool_choice), tool_calls_made, profiled=profiled
        )
        == expected
    )


@pytest.mark.parametrize("engine_reason", ["stop", "length", "abort"])
def test_no_tool_calls_keeps_the_engine_reason(engine_reason):
    assert (
        resolve_finish_reason(engine_reason, _Request(None), False, profiled=True)
        == engine_reason
    )


def test_legacy_functions_use_the_function_call_spelling():
    assert (
        resolve_finish_reason(
            "stop", _Request("auto"), True, profiled=True, legacy_functions=True
        )
        == "function_call"
    )
