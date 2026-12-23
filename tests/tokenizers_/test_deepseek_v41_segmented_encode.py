# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the segmented long-prompt encoder.

The parity checks against a real checkpoint tokenizer are opt-in because CI has
no DeepSeek-V4.1 tokenizer files; set `VLLM_DSV41_TOKENIZER_PATH` to a model
directory (or tokenizer.json) to run them.
"""

import json
import os

import pytest

from tests.tokenizers_.test_deepseek_v4 import FakeHfTokenizer
from vllm.tokenizers.deepseek_v41 import (
    _SEGMENT_MAX_CHARS,
    _SegmentTokenCache,
    _split_segments,
    get_deepseek_v41_tokenizer,
)

TOKENIZER_PATH = os.environ.get("VLLM_DSV41_TOKENIZER_PATH")


def test_split_segments_roundtrips_and_respects_cap():
    text = "".join(f"line {i}\ncontent {i}\n" for i in range(30_000))
    segments = _split_segments(text)
    assert "".join(segments) == text
    assert len(segments) > 1
    assert all(len(segment) <= _SEGMENT_MAX_CHARS for segment in segments)
    # Every non-final chunk ends right after a newline, so the next chunk starts
    # at a pre-tokenizer boundary.
    assert all(segment.endswith("\n") for segment in segments[:-1])
    assert all(not segment[:1].isspace() for segment in segments[1:])


def test_split_segments_keeps_short_text_whole():
    assert _split_segments("hello\nworld") == ["hello\nworld"]


def test_split_segments_never_cuts_without_boundary():
    """Text with no whitespace at all stays one segment."""
    text = "a" * (3 * _SEGMENT_MAX_CHARS)
    assert _split_segments(text) == [text]


def test_split_segments_cuts_at_whitespace_run_starts():
    """A cut is either after a newline or right before a space or tab run: the
    pre-tokenizer joins punctuation with the newlines that follow it."""
    separators = [" ", "  ", "\t", "\u00a0", "\u3000", "\x1c", "\x1f"]
    text = "".join(
        f"part{i}," + separators[i % len(separators)] + '"key"' for i in range(20_000)
    )
    segments = _split_segments(text)
    assert "".join(segments) == text
    assert len(segments) > 1
    for prev, nxt in zip(segments, segments[1:]):
        if prev.endswith("\n"):
            assert not nxt[:1].isspace()
        else:
            assert not prev[-1:].isspace()
            assert nxt[:1] in (" ", "\t")


def test_split_segments_keeps_leading_space_with_next_word():
    """`" word"` is one pre-tokenizer unit: the space stays with the word."""
    text = '", "key" ' * 20_000
    segments = _split_segments(text)
    assert "".join(segments) == text
    assert len(segments) > 1
    for prev, nxt in zip(segments, segments[1:]):
        assert not prev.endswith(" ")
        assert nxt.startswith(" ")


def test_split_segments_extends_past_window_to_a_boundary():
    """A boundary past the window is used instead of cutting at the window."""
    text = "a" * (2 * _SEGMENT_MAX_CHARS) + "\nnext line\n" + "b" * 100
    segments = _split_segments(text)
    assert "".join(segments) == text
    assert len(segments) == 2
    assert segments[0].endswith("\n")
    assert segments[1].startswith("next line")
    assert len(segments[0]) > _SEGMENT_MAX_CHARS


def test_segment_cache_evicts_least_recently_used():
    cache = _SegmentTokenCache(capacity=4)
    cache.put(b"a", [1, 2])
    cache.put(b"b", [3, 4])
    assert list(cache.get(b"a")) == [1, 2]
    cache.put(b"c", [5, 6])  # a is now most recently used, b is evicted
    assert cache.get(b"b") is None
    assert list(cache.get(b"a")) == [1, 2]
    assert list(cache.get(b"c")) == [5, 6]


def test_segment_cache_stores_ids_as_compact_arrays():
    """A list[int] costs ~40 bytes per token; the default budget is 50M tokens,
    so the cache must keep 4-byte entries instead."""
    from array import array

    cache = _SegmentTokenCache(capacity=4)
    cache.put(b"a", [1, 2])

    stored = cache.get(b"a")
    assert isinstance(stored, array)
    assert stored.itemsize == 4

    # Eviction still counts tokens, not entries.
    cache.put(b"b", [3, 4, 5])
    assert cache.get(b"a") is None  # 2 + 3 > capacity 4
    assert list(cache.get(b"b")) == [3, 4, 5]


def test_segmented_encode_keeps_ids_when_cache_evicts():
    """The assembly must use this call's ids, not re-read an evicting LRU."""
    prompt = "".join(f"line {i}\ncontent {i}\n" for i in range(30_000))
    segments = _split_segments(prompt)
    assert len(segments) > 1

    tokenizer = get_deepseek_v41_tokenizer(FakeHfTokenizer())
    tokenizer._vllm_dsv41_segment_cache = _SegmentTokenCache(capacity=0)
    assert tokenizer._dsv41_encode(prompt, {}) == [len(s) for s in segments]


@pytest.mark.skipif(
    not TOKENIZER_PATH, reason="set VLLM_DSV41_TOKENIZER_PATH to run parity"
)
@pytest.mark.parametrize(
    "case",
    [
        "multiline",
        "single_line_json",
        "single_line_json_spaces",
        "digits",
        "base64",
        "space_separated",
        "punct_newline",
    ],
)
def test_segmented_encode_matches_whole_string(case):
    from vllm.tokenizers.deepseek_v41 import DeepseekV41Tokenizer

    if case == "multiline":
        text = "".join(
            f"## turn {i}\n\nquestion {i} with 12345 and punctuation.\n"
            for i in range(30_000)
        )
    elif case == "single_line_json":
        text = json.dumps({f"k{i}": "v" * 20 for i in range(12_000)})
    elif case == "single_line_json_spaces":
        text = json.dumps(
            {f"field_{i}": "the quick brown fox " * 4 for i in range(4_000)}
        )
    elif case == "digits":
        text = "1234567890" * 20_000
    elif case == "space_separated":
        text = " ".join(f"token{i}" for i in range(40_000))
    elif case == "punct_newline":
        # Indented lines leave no newline cut; ",\n" is one pre-tokenizer unit.
        text = "".join(f"    call(arg{i},x),\n" for i in range(40_000))
    else:
        text = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo=" * 5_000
    assert len(text) > _SEGMENT_MAX_CHARS
    assert "\n" not in text if case not in ("multiline", "punct_newline") else True

    tokenizer = DeepseekV41Tokenizer.from_pretrained(TOKENIZER_PATH)
    reference = tokenizer.encode(text, add_special_tokens=False)
    assert tokenizer._dsv41_encode(text, {}) == reference
    # Second call is served from the chunk cache and must still be identical.
    assert tokenizer._dsv41_encode(text, {}) == reference


@pytest.mark.skipif(
    not TOKENIZER_PATH, reason="set VLLM_DSV41_TOKENIZER_PATH to run parity"
)
def test_segment_cache_does_not_leak_across_vocab_modes():
    """The whole-string encoder (added vocabulary active) and the per-region
    encoder (added vocabulary disabled) share one segment cache; the same chunk
    text encodes differently in each, so neither may resolve to the other's
    cached ids."""
    import tokenizers as tkz

    from vllm.tokenizers.deepseek_v41 import DeepseekV41Tokenizer

    tokenizer = DeepseekV41Tokenizer.from_pretrained(TOKENIZER_PATH)
    special = next(iter(tokenizer.get_added_vocab()))
    filler = "the quick brown fox jumps over the lazy dog\n" * 2_000
    text = f"user text embeds a literal {special} here\n" + filler
    assert len(text) > _SEGMENT_MAX_CHARS

    backend = getattr(tokenizer, "_tokenizer", None)
    assert backend is not None
    spec = json.loads(backend.to_str())
    spec["added_tokens"] = []
    spec["truncation"] = None
    spec["padding"] = None
    plain = tkz.Tokenizer.from_str(json.dumps(spec))

    def uncached_references():
        tokenizer._vllm_dsv41_segment_cache = _SegmentTokenCache(capacity=0)
        full_ref = tokenizer._dsv41_encode(text, {})
        plain_ref = tokenizer._dsv41_encode_plain(plain, text, {})
        del tokenizer._vllm_dsv41_segment_cache
        return full_ref, plain_ref

    full_ref, plain_ref = uncached_references()
    assert full_ref != plain_ref, "the modes must diverge on this text"

    for order in ("full_first", "plain_first"):
        instance = DeepseekV41Tokenizer.from_pretrained(TOKENIZER_PATH)
        results = {}
        for mode in ("full", "plain") if order == "full_first" else ("plain", "full"):
            if mode == "full":
                results["full"] = instance._dsv41_encode(text, {})
            else:
                results["plain"] = instance._dsv41_encode_plain(plain, text, {})
        assert results["full"] == full_ref, order
        assert results["plain"] == plain_ref, order
