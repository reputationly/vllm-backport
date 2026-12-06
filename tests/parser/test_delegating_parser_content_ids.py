# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

CKPT = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="module")
def parser():
    from transformers import AutoTokenizer

    from vllm.parser import ParserManager

    tokenizer = AutoTokenizer.from_pretrained(CKPT)
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen3_xml",
        reasoning_parser_name="qwen3",
        enable_auto_tools=True,
    )
    return parser_cls(tokenizer), tokenizer


def test_composed_parser_splits_answer_ids_after_reasoning_end(parser):
    """The answer-only budget calls is_reasoning_end + extract_content_ids on
    the serving parser; a composed reasoning/tool parser must expose both
    (it used to raise AttributeError on every budgeted Qwen request)."""
    parser, tokenizer = parser
    think = tokenizer.encode("still thinking", add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("</think>")
    answer = tokenizer.encode("\n\nThe answer is 42.", add_special_tokens=False)

    assert not parser.is_reasoning_end(think)
    assert parser.is_reasoning_end(think + [end] + answer)
    assert parser.extract_content_ids(think + [end] + answer) == answer
