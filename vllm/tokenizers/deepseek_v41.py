# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import functools
import hashlib
import json
import threading
import time
import uuid
from array import array
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import regex as re
import tokenizers
from transformers import TokenizersBackend

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.renderers.chat_utils import ChatCompletionMessageParam

from .deepseek_v41_encoding import (
    IMAGE_PLACEHOLDER,
    REASONING_EFFORT_MAPPINGS,
    encode_messages,
    parse_tool_call_arguments,
)
from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike

logger = init_logger(__name__)

_SEGMENT_MAX_CHARS = 64 * 1024
_MIN_SEGMENTED_CHARS = 8 * 1024

# Cut right after a newline whose next character is not whitespace: the word
# regex never spans it.
_BOUNDARY_AFTER_NEWLINE = re.compile(r"\n(?=\S)")
# Cut right before a run starting with a space or tab (previous character is
# non-whitespace). The word regex attaches one leading space to the following
# word, so the run must stay with the segment that starts at it, never with the
# one that ends before it. Not before a newline: punctuation absorbs the
# newlines that follow it. Added tokens contain no whitespace, so this cannot
# split one.
_BOUNDARY_BEFORE_WHITESPACE = re.compile(r"(?<=\S)(?=[ \t])")
# Only the tail of a window is scanned for a boundary in the common case.
_BOUNDARY_TAIL_CHARS = 4 * 1024


def _last_boundary(
    pattern: re.Pattern[str], text: str, start: int, end: int, *, after: bool
) -> int:
    cut = -1
    for match in pattern.finditer(text, start, end):
        cut = match.end() if after else match.start()
    return cut


def _first_boundary(
    pattern: re.Pattern[str], text: str, start: int, end: int, *, after: bool
) -> int:
    match = pattern.search(text, start, end)
    if match is None:
        return -1
    return match.end() if after else match.start()


def _find_cut(text: str, start: int, end: int) -> int:
    """Return a pre-tokenizer-safe cut position in `(start, len(text))`.

    Boundaries are dense in practice, so scan only the tail of the window first;
    the full-window scan runs only for long unbroken runs.
    """
    n = len(text)
    tail = max(start, end - _BOUNDARY_TAIL_CHARS)
    cut = _first_boundary(_BOUNDARY_AFTER_NEWLINE, text, tail, end, after=True)
    if cut > start:
        return cut
    cut = _first_boundary(_BOUNDARY_BEFORE_WHITESPACE, text, tail, end, after=False)
    if cut > start:
        return cut
    cut = _last_boundary(_BOUNDARY_AFTER_NEWLINE, text, start, end, after=True)
    if cut > start:
        return cut
    cut = _last_boundary(_BOUNDARY_BEFORE_WHITESPACE, text, start, end, after=False)
    if cut > start:
        return cut
    cut = _first_boundary(_BOUNDARY_AFTER_NEWLINE, text, end, n, after=True)
    if cut > start:
        return cut
    return _first_boundary(_BOUNDARY_BEFORE_WHITESPACE, text, end, n, after=False)


def _split_segments(text: str) -> list[str]:
    """Split `text` at pre-tokenizer-safe boundaries, at most 64k chars each.

    Boundaries are a newline followed by a non-whitespace character, or the
    start of a whitespace run whose previous character is not whitespace.
    Neither can change how the DeepSeek V4.1 pre-tokenizer groups the text, so
    the chunks encode to the same ids as the whole string.
    """
    n = len(text)
    if n <= _SEGMENT_MAX_CHARS:
        return [text]
    segments: list[str] = []
    start = 0
    while start < n:
        end = min(start + _SEGMENT_MAX_CHARS, n)
        if end < n:
            cut = _find_cut(text, start, end)
            if cut <= start:
                # No safe boundary anywhere in the rest: keep it whole.
                segments.append(text[start:])
                break
            end = cut
        segments.append(text[start:end])
        start = end
    return segments


def _segment_key(segment: str, plain: bool = False) -> bytes:
    # The added-vocab-disabled regions and the whole-string encoder share one
    # cache; the same text encodes differently in each, so key by mode too.
    mode = b"\x01" if plain else b"\x00"
    return hashlib.blake2b(mode + segment.encode("utf-8"), digest_size=16).digest()


class _SegmentTokenCache:
    """LRU cache of chunk token ids, bounded by total cached tokens.

    Ids are stored as `array('I')` rather than `list[int]`: a Python int
    costs ~28 bytes plus an 8-byte pointer, so the default 50M-token budget
    would pin ~2GB of RSS per API process, and every extra API process doubles
    it. Token ids are unsigned 32-bit, so the array is exact.
    """

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._items: OrderedDict[bytes, array[int]] = OrderedDict()
        self._tokens = 0
        self._lock = threading.Lock()

    def get(self, key: bytes) -> array[int] | None:
        with self._lock:
            ids = self._items.get(key)
            if ids is not None:
                self._items.move_to_end(key)
            return ids

    def put(self, key: bytes, ids: Sequence[int]) -> None:
        with self._lock:
            if key in self._items:
                return
            stored = array("I", ids)
            self._items[key] = stored
            self._tokens += len(stored)
            while self._tokens > self._capacity and self._items:
                _, evicted = self._items.popitem(last=False)
                self._tokens -= len(evicted)


# As in deepseek-recipe, every added token in client text is plain text; images
# come from image parts. Escaped text is wrapped in per-call sentinels.
_ESCAPE_OPEN = "\ue000"
_ESCAPE_CLOSE = "\ue001"
# Message keys the encoder reads that no client may set.
_ENCODER_KEYS = ("content_blocks", "updated_tools", "wo_eos", "_tool_references")

# As in deepseek-recipe, the only special tokens that assistant content and
# reasoning content can contain are the grounding tokens; every other added
# token there is plain text.
_ASSISTANT_SPECIAL_TOKENS = frozenset(
    {
        "<｜ref｜>",
        "<｜/ref｜>",
        "<｜box｜>",
        "<｜/box｜>",
        "<｜point｜>",
        "<｜/point｜>",
        "<｜polygon｜>",
        "<｜/polygon｜>",
    }
)


def _make_escape(
    added_tokens_re: re.Pattern[str] | None, nonce: str
) -> Callable[[Any], Any]:
    prefix = f"{_ESCAPE_OPEN}{nonce}:"

    def escape(text: Any) -> Any:
        if text is not None and not isinstance(text, str):
            raise ValueError(f"DeepSeek V4.1 expects text, got {type(text).__name__}")
        if added_tokens_re is None or text is None:
            return text
        return added_tokens_re.sub(
            lambda m: f"{prefix}{m.group(0)}{_ESCAPE_CLOSE}", text
        )

    return escape


def _escape_deep(value: Any, escape: Callable[[Any], Any]) -> Any:
    """Escape every key and string of a JSON-like value."""
    if isinstance(value, dict):
        return {
            _escape_deep(k, escape): _escape_deep(v, escape) for k, v in value.items()
        }
    if isinstance(value, list):
        return [_escape_deep(v, escape) for v in value]
    return escape(value) if isinstance(value, str) else value


def _normalize_messages(
    messages: list[ChatCompletionMessageParam],
    escape: Callable[[Any], Any],
    escape_assistant: Callable[[Any], Any],
) -> list[dict[str, Any]]:
    # vLLM additions to the reference: Responses API part types, image_pil,
    # tool_reference, and ValueError (400) instead of the reference's asserts.
    # A tool_reference renders as the tool name; `_add_updated_tool_schemas`
    # lists the referenced tools after the user turn.
    result: list[dict[str, Any]] = []
    for original_message in messages:
        content = original_message.get("content")
        if isinstance(content, Iterator):
            original_message["content"] = list(content)
        result.append(dict(copy.deepcopy(original_message)))
    image_idx = 0
    for message in result:
        for key in _ENCODER_KEYS:
            message.pop(key, None)
        image_indices = message["_image_indices"] = []
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError(f"Invalid role: {role}")
        if "reasoning" in message:
            message["reasoning_content"] = message["reasoning"]

        # Assistant text keeps the grounding tokens, as in deepseek-recipe.
        text_escape = escape_assistant if role == "assistant" else escape
        if "reasoning_content" in message:
            message["reasoning_content"] = text_escape(message["reasoning_content"])
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            tool_references = []
            for block in content:
                part_type = block.get("type")
                if part_type in ("text", "input_text", "output_text"):
                    parts.append(text_escape(block.get("text", "")))
                elif part_type in (
                    "image_url",
                    "input_image",
                    "image_pil",
                    "image_embeds",
                ):
                    parts.append(IMAGE_PLACEHOLDER)
                    image_indices.append(image_idx)
                    image_idx += 1
                elif part_type == "tool_reference":
                    parts.append(escape(block.get("name", "")))
                    tool_references.append(block.get("name", ""))
                else:
                    raise ValueError(
                        "DeepSeek V4.1 supports text and image content only; "
                        f"got {part_type!r}"
                    )
            message["content"] = "\n\n".join(parts)
            if tool_references:
                message["_tool_references"] = tool_references
        elif content is not None:
            message["content"] = text_escape(content)
        # Tool call names and arguments are plain text for every token.
        for tool_call in message.get("tool_calls") or []:
            function = tool_call["function"]
            function["name"] = escape(function.get("name"))
            # The same parsing as the encoder, so what it renders is escaped.
            function["arguments"] = _escape_deep(
                parse_tool_call_arguments(function.get("arguments")), escape
            )

    return result


def _is_deferred(tool: dict[str, Any]) -> bool:
    return bool(
        tool.get("defer_loading") or tool.get("function", {}).get("defer_loading")
    )


def _tool_schema(tool: dict[str, Any]) -> dict[str, Any]:
    function = {
        k: v
        for k, v in tool["function"].items()
        if k != "defer_loading" and v is not None
    }
    return {"type": "function", "function": function}


def _add_updated_tool_schemas(
    conversation: list[dict[str, Any]], tools: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """Like deepseek-recipe, follow each user turn whose tool results reference
    tools with a system turn listing those tools' schemas, in reference order."""
    tools_by_name = {tool["function"]["name"]: tool for tool in tools or []}
    result: list[dict[str, Any]] = []
    referenced: list[dict[str, Any]] = []
    for message, next_message in zip(conversation, [*conversation[1:], {}]):
        result.append(message)
        names = message.pop("_tool_references", [])
        # Without tools (e.g. tool_choice "none"), references stay unlisted.
        for name in names if tools else []:
            if name not in tools_by_name:
                raise ValueError(f"tool_reference {name!r} not found in tools")
            referenced.append(_tool_schema(tools_by_name[name]))
        if referenced and next_message.get("role") not in ("user", "tool"):
            result.append(
                {"role": "system", "content": "", "updated_tools": referenced}
            )
            referenced = []
    return result


def _compile_added_tokens_pattern(tokens: list[str]) -> re.Pattern[str] | None:
    """Match the longest added token at each position using shared prefixes."""
    if not tokens:
        return None

    trie: dict[str, Any] = {}
    for token in tokens:
        node = trie
        for char in token:
            node = node.setdefault(char, {})
        node[""] = {}  # End of a token, even if the node has children.

    def build(node: dict[str, Any]) -> str:
        branches = [
            re.escape(char) + build(child) for char, child in node.items() if char
        ]
        if not branches:
            return ""
        if "" in node:
            # Prefer a longer token before falling back to this prefix.
            return f"(?:{'|'.join(branches)})?"
        return branches[0] if len(branches) == 1 else f"(?:{'|'.join(branches)})"

    return re.compile(build(trie))


def get_deepseek_v41_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    """Wrap an HF tokenizer with the V4.1 prompt encoder."""
    wrapped = copy.copy(tokenizer)
    added_vocab = tokenizer.get_added_vocab()

    added_tokens_re = _compile_added_tokens_pattern(list(added_vocab))
    assistant_tokens_re = _compile_added_tokens_pattern(
        [t for t in added_vocab if t not in _ASSISTANT_SPECIAL_TOKENS]
    )

    @functools.cache
    def plain_tokenizer() -> tokenizers.Tokenizer:
        # A copy of the backend without the added vocabulary, so reserved
        # tokens in a text are encoded as the ordinary text they spell, as in
        # deepseek-recipe.
        backend = getattr(tokenizer, "_tokenizer", None)
        if backend is None:
            raise RuntimeError(
                "DeepSeek V4.1 needs a tokenizers-backed tokenizer to encode "
                "reserved tokens in text as plain text"
            )
        spec = json.loads(backend.to_str())
        spec["added_tokens"] = []
        spec["truncation"] = None
        spec["padding"] = None
        return tokenizers.Tokenizer.from_str(json.dumps(spec))

    class _DeepseekV41Tokenizer(tokenizer.__class__):  # type: ignore
        def apply_chat_template(
            self,
            messages: list[ChatCompletionMessageParam],
            tools: list[dict[str, Any]] | None = None,
            image_order: list[int] | None = None,
            **kwargs,
        ) -> str | list[int]:
            # The generic renderer's conversation has already flattened text
            # parts with '\n'. V4.1 encodes the original messages with '\n\n'.
            nonce = uuid.uuid4().hex
            escape = _make_escape(added_tokens_re, nonce)
            conversation = _normalize_messages(
                messages, escape, _make_escape(assistant_tokens_re, nonce)
            )
            conversation = _add_updated_tool_schemas(conversation, tools)
            # As in deepseek-recipe, deferred tools load through tool search.
            listed = [_tool_schema(t) for t in tools or [] if not _is_deferred(t)]
            if tools and not listed:
                raise ValueError(
                    "At least one tool must have defer_loading=false; "
                    "all tools cannot be deferred."
                )
            if listed:
                system = next(
                    (
                        m
                        for m in conversation
                        if m["role"] == "system" and "updated_tools" not in m
                    ),
                    None,
                )
                if system is None:
                    system = {"role": "system", "content": ""}
                    conversation.insert(0, system)
                system["tools"] = listed
            # Tool definitions and the response format schema are plain text.
            for message in conversation:
                for key in ("tools", "updated_tools", "response_format"):
                    if key in message:
                        message[key] = _escape_deep(message[key], escape)

            thinking = bool(kwargs.get("thinking") or kwargs.get("enable_thinking"))
            if "thinking" not in kwargs and "enable_thinking" not in kwargs:
                thinking = True
            effort = kwargs.get("reasoning_effort")
            if effort == "none":
                thinking = False
                effort = None
            if effort is None:
                effort = "high"
            if not (
                (type(effort) is int and 1 <= effort <= 100)
                or (isinstance(effort, str) and effort in REASONING_EFFORT_MAPPINGS)
            ):
                raise ValueError(
                    "DeepSeek V4.1 reasoning_effort must be one of "
                    f"{sorted(REASONING_EFFORT_MAPPINGS)}, or an integer within "
                    "[1, 100] in chat_template_kwargs"
                )

            prompt = encode_messages(
                conversation,
                thinking_mode="thinking" if thinking else "chat",
                drop_thinking=kwargs.get("drop_thinking", True),
                reasoning_effort=effort,
                image_order=image_order,
                add_generation_prompt=kwargs.get("add_generation_prompt", True),
                continue_final_message=kwargs.get("continue_final_message", False),
            )
            tokenizer_kwargs = {
                key: kwargs[key]
                for key in ("truncation", "max_length")
                if key in kwargs
            }
            if nonce not in prompt:
                if not kwargs.get("tokenize", True):
                    return prompt
                return self._dsv41_encode(prompt, tokenizer_kwargs)

            sentinel_re = re.compile(
                f"{_ESCAPE_OPEN}{nonce}:(.*?){_ESCAPE_CLOSE}", re.DOTALL
            )
            # Tokenizing this text again would make the escaped tokens special.
            if not kwargs.get("tokenize", True):
                return sentinel_re.sub(lambda m: m.group(1), prompt)

            # Added tokens outside the sentinels (even split parts) are special;
            # the text between two of them is encoded whole, as in deepseek-recipe.
            assert added_tokens_re is not None
            regions: list[str] = []
            special_ids: list[int] = []
            run: list[str] = []
            for index, part in enumerate(sentinel_re.split(prompt)):
                if index % 2:
                    run.append(part)
                    continue
                pos = 0
                for m in added_tokens_re.finditer(part):
                    run.append(part[pos : m.start()])
                    regions.append("".join(run))
                    run.clear()
                    special_ids.append(added_vocab[m.group(0)])
                    pos = m.end()
                run.append(part[pos:])
            regions.append("".join(run))
            # Each region is encoded on its own: a long run between two
            # special tokens still goes through the segmented, cache-backed
            # encoder, and every chunk is encoded with the added vocabulary
            # disabled so reserved tokens stay plain text.
            plain = plain_tokenizer()
            region_ids = [
                self._dsv41_encode_plain(plain, region, tokenizer_kwargs)
                for region in regions
            ]
            ids = []
            for encoding, special_id in zip(region_ids, special_ids):
                ids.extend(encoding)
                ids.append(special_id)
            ids.extend(region_ids[-1])
            max_length = tokenizer_kwargs.get("max_length")
            if tokenizer_kwargs.get("truncation") and max_length is not None:
                if getattr(self, "truncation_side", "right") == "left":
                    ids = ids[max(len(ids) - max_length, 0) :]
                else:
                    ids = ids[:max_length]
            return ids

        def _segment_cache(self) -> "_SegmentTokenCache":
            cache = getattr(self, "_vllm_dsv41_segment_cache", None)
            if cache is None:
                cache = _SegmentTokenCache(int(envs.VLLM_DSV41_ENCODE_CACHE_TOKENS))
                self._vllm_dsv41_segment_cache = cache
            return cache

        def _dsv41_encode_plain(
            self,
            plain: tokenizers.Tokenizer,
            prompt: str,
            tokenizer_kwargs: dict[str, Any],
        ) -> list[int]:
            """Segmented encode of one region with the added vocabulary disabled."""

            def encode_all(text: str) -> list[int]:
                return plain.encode(text, add_special_tokens=False).ids

            if (
                not envs.VLLM_DSV41_SEGMENTED_ENCODE
                or tokenizer_kwargs
                or len(prompt) < _MIN_SEGMENTED_CHARS
            ):
                return encode_all(prompt)
            segments = _split_segments(prompt)
            if len(segments) <= 1:
                return encode_all(prompt)

            cache = self._segment_cache()
            keys = [_segment_key(segment, plain=True) for segment in segments]
            encoded: list[Sequence[int] | None] = [None] * len(segments)
            missing: list[tuple[int, str]] = []
            for idx, (segment, key) in enumerate(zip(segments, keys)):
                cached = cache.get(key)
                if cached is not None:
                    encoded[idx] = cached
                else:
                    missing.append((idx, segment))
            if missing:
                new_ids = plain.encode_batch_fast(
                    [segment for _, segment in missing], add_special_tokens=False
                )
                for (idx, _), encoding in zip(missing, new_ids):
                    encoded[idx] = encoding.ids
                    cache.put(keys[idx], encoding.ids)
            return [token for chunk in encoded for token in (chunk or [])]

        def _dsv41_encode(
            self, prompt: str, tokenizer_kwargs: dict[str, Any]
        ) -> list[int]:
            """Encode a long prompt in parallel chunks, reusing cached chunks.

            Long agent prompts repeat their prefix every turn; encoding each chunk
            once and caching it by content makes the first turn pay for the whole
            prompt while later turns only encode the new tail.
            """
            timing = envs.VLLM_DSV41_FRONTEND_TIMING
            started = time.monotonic() if timing else 0.0

            def _log_whole_string() -> None:
                logger.info(
                    "dsv41 whole-string encode: chars=%d segments=1 "
                    "cache_miss=0 took_ms=%.1f",
                    len(prompt),
                    (time.monotonic() - started) * 1000.0,
                )

            if (
                not envs.VLLM_DSV41_SEGMENTED_ENCODE
                or tokenizer_kwargs
                or len(prompt) < _MIN_SEGMENTED_CHARS
            ):
                ids = self.encode(prompt, add_special_tokens=False, **tokenizer_kwargs)
                if timing:
                    _log_whole_string()
                return ids
            segments = _split_segments(prompt)
            if len(segments) <= 1:
                ids = self.encode(prompt, add_special_tokens=False, **tokenizer_kwargs)
                if timing:
                    _log_whole_string()
                return ids

            cache = self._segment_cache()
            keys = [_segment_key(segment) for segment in segments]
            # Keep this call's ids locally: a concurrent encode may evict a
            # segment from the LRU between the lookup and the final assembly.
            encoded: list[Sequence[int] | None] = [None] * len(segments)
            missing: list[tuple[int, str]] = []
            for idx, (segment, key) in enumerate(zip(segments, keys)):
                cached = cache.get(key)
                if cached is not None:
                    encoded[idx] = cached
                else:
                    missing.append((idx, segment))
            if missing:
                backend = getattr(self, "backend_tokenizer", None)
                if backend is not None and hasattr(backend, "encode_batch"):
                    encodings = backend.encode_batch(
                        [segment for _, segment in missing],
                        add_special_tokens=False,
                    )
                    encoded_missing = [list(encoding.ids) for encoding in encodings]
                else:
                    encoded_missing = [
                        list(self.encode(segment, add_special_tokens=False))
                        for _, segment in missing
                    ]
                for (idx, _), chunk_ids in zip(missing, encoded_missing):
                    encoded[idx] = chunk_ids
                    cache.put(keys[idx], chunk_ids)

            ids = []
            for chunk in encoded:
                assert chunk is not None
                ids.extend(chunk)
            if timing:
                logger.info(
                    "dsv41 segmented encode: chars=%d segments=%d longest=%d "
                    "cache_miss=%d took_ms=%.1f",
                    len(prompt),
                    len(segments),
                    max(len(segment) for segment in segments),
                    len(missing),
                    (time.monotonic() - started) * 1000.0,
                )
            return ids

        def num_special_tokens_to_add(self) -> int:
            return len(self.encode(""))

        def get_added_vocab(self) -> dict[str, int]:
            return added_vocab.copy()

        def __reduce__(self):
            return get_deepseek_v41_tokenizer, (tokenizer,)

    _DeepseekV41Tokenizer.__name__ = f"DSV41{tokenizer.__class__.__name__}"
    wrapped.__class__ = _DeepseekV41Tokenizer
    return wrapped


class DeepseekV41Tokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> HfTokenizer:  # type: ignore[override]
        tokenizer = TokenizersBackend.from_pretrained(*args, **kwargs)
        return get_cached_tokenizer(get_deepseek_v41_tokenizer(tokenizer))
