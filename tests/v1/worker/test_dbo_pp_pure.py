# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-Python contracts of the opt-in PP+DBO helpers."""

import importlib.util
from pathlib import Path

import pytest

_MODULE_PATH = (
    Path(__file__).parents[3] / "vllm" / "utils" / "dbo_pp.py"
).resolve()
_SPEC = importlib.util.spec_from_file_location("dbo_pp_pure", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
dbo_pp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dbo_pp)


def test_stage_list_parsing():
    assert dbo_pp.parse_dbo_pp_stages(None) == frozenset()
    assert dbo_pp.parse_dbo_pp_stages("") == frozenset()
    assert dbo_pp.parse_dbo_pp_stages("0,2 2") == frozenset({0, 2})
    assert dbo_pp.dbo_pp_stage_enabled("0,2", 2)
    assert not dbo_pp.dbo_pp_stage_enabled("0,2", 1)

    for invalid in ("x", "0,-1"):
        with pytest.raises(ValueError, match="VLLM_DBO_PP_STAGES"):
            dbo_pp.parse_dbo_pp_stages(invalid)

    assert dbo_pp.validate_dbo_pp_stages("0,1", 2) == frozenset({0, 1})
    with pytest.raises(ValueError, match="outside the pipeline"):
        dbo_pp.validate_dbo_pp_stages("0,2", 2)


def test_decode_never_microbatched_threshold():
    # Strictly greater: equality still permits a decode step to microbatch.
    assert dbo_pp.decode_never_microbatched(129, 64, 1)
    assert not dbo_pp.decode_never_microbatched(128, 64, 1)
    assert dbo_pp.decode_never_microbatched(65, 64, 0)
    assert not dbo_pp.decode_never_microbatched(64, 64, 0)


def test_candidate_microbatch_startup_refusal():
    assert not dbo_pp.candidate_microbatch_violation(0, 20, -1, 20, True)

    # Without split replay, the source layer itself runs in a microbatch thread.
    assert dbo_pp.candidate_microbatch_violation(20, 40, 20, 20, False)

    # With split replay, a pre-cut source is still microbatched and is refused.
    assert dbo_pp.candidate_microbatch_violation(0, 40, 19, 20, True)

    # A source at the replay cut runs in the whole-batch replay, so it is safe.
    assert not dbo_pp.candidate_microbatch_violation(0, 40, 20, 20, True)

    message = dbo_pp.candidate_error_message(2, 0, 40, 19)
    assert "PP stage 2" in message
    assert "candidate_source_layer_id=19" in message
    assert "VLLM_DBO_PP_STAGES" in message


def test_lookback_request_spanning_cut():
    # Three requests of 5, 4 and 5 tokens. The second microbatch starts at
    # token 7, inside request 1 [5, 9), with depth 3.
    query_start_loc = [0, 5, 9, 14]
    count, source_start = dbo_pp.lookback_row_update(query_start_loc, 1, 7, 3)
    assert (count, source_start) == (2, 5)

    # The first row is nearest-token-first: token 6, token 5, then the oldest
    # prior-window row that still fits.
    input_ids = list(range(100, 114))
    old_row = [10, 11, 12]
    prefix = list(reversed(input_ids[source_start:7]))
    merged = (prefix + old_row)[:3]
    assert prefix == [106, 105]
    assert merged == [106, 105, 10]

    # Adjacent request slices independently say that request 1 spans the cut.
    assert dbo_pp.request_spans_cut(slice(0, 2), slice(1, 3))


def test_lookback_request_starting_exactly_at_cut():
    query_start_loc = [0, 5, 9, 14]
    count, source_start = dbo_pp.lookback_row_update(query_start_loc, 2, 9, 3)
    assert (count, source_start) == (0, 9)
    assert not dbo_pp.request_spans_cut(slice(0, 2), slice(2, 3))


def test_lookback_multiple_requests_after_cut_only_first_can_span():
    query_start_loc = [0, 5, 9, 14, 20]
    # Request 2 starts exactly at the cut and request 3 starts later. Neither
    # takes tokens from the preceding microbatch; their existing rows are used.
    assert dbo_pp.lookback_row_update(query_start_loc, 2, 9, 8) == (0, 9)
    # A later request inside the same microbatch is not at the cut. Even if its
    # row is passed to the primitive, the token boundary is before its start.
    assert dbo_pp.lookback_row_update(query_start_loc, 3, 9, 8) == (0, 9)
