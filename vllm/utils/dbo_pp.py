# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure helpers for opt-in pipeline-parallel dual-batch overlap."""

from collections.abc import Sequence


def parse_dbo_pp_stages(value: str | None) -> frozenset[int]:
    """Parse `VLLM_DBO_PP_STAGES` (comma/whitespace separated stage indices)."""
    if value is None or not value.strip():
        return frozenset()
    stages: set[int] = set()
    for item in value.replace(",", " ").split():
        try:
            stage = int(item)
        except ValueError as exc:
            raise ValueError(
                "VLLM_DBO_PP_STAGES must be a comma-separated list of "
                f"non-negative PP stage indices, got {item!r}"
            ) from exc
        if stage < 0:
            raise ValueError(
                "VLLM_DBO_PP_STAGES must contain only non-negative PP stage "
                f"indices, got {stage}"
            )
        stages.add(stage)
    return frozenset(stages)


def validate_dbo_pp_stages(value: str | None, world_size: int) -> frozenset[int]:
    """Parse the stage list and reject indices outside the pipeline."""
    stages = parse_dbo_pp_stages(value)
    if stages and max(stages) >= world_size:
        raise ValueError(
            "VLLM_DBO_PP_STAGES contains a stage outside the pipeline: "
            f"{sorted(stages)} for pipeline_parallel_size={world_size}"
        )
    return stages


def dbo_pp_opt_in(value: str | None) -> bool:
    return bool(parse_dbo_pp_stages(value))


def dbo_pp_stage_enabled(value: str | None, pp_rank: int) -> bool:
    return pp_rank in parse_dbo_pp_stages(value)


def decode_never_microbatched(
    dbo_decode_token_threshold: int,
    max_num_seqs: int,
    num_speculative_tokens: int,
) -> bool:
    """Whether no possible decode step reaches the DBO decode threshold."""
    return dbo_decode_token_threshold > max_num_seqs * (1 + num_speculative_tokens)


def request_spans_cut(previous_request_slice: slice, request_slice: slice) -> bool:
    """Whether the first request of a microbatch is the request straddling the
    preceding microbatch boundary, using adjacent slices' exclusive stops."""
    return request_slice.start == previous_request_slice.stop - 1


def lookback_row_update(
    query_start_loc: Sequence[int],
    request_index: int,
    token_start: int,
    depth: int,
) -> tuple[int, int]:
    """`(count, source_start)` for the in-step look-back rows of a microbatch.

    `count` is nonzero only when the request containing `request_index` spans
    the microbatch cut. The rows are the request's `count` immediate preceding
    tokens in reverse position order; `source_start` is their oldest in-step
    token index in the unsplit batch.
    """
    request_start = int(query_start_loc[request_index])
    request_end = int(query_start_loc[request_index + 1])
    if not request_start < token_start < request_end:
        return 0, token_start
    count = min(depth, token_start - request_start)
    return count, token_start - count


def candidate_microbatch_violation(
    start_layer: int,
    end_layer: int,
    candidate_source_layer: int,
    replay_start_layer: int,
    split_replay: bool,
) -> bool:
    """Whether candidate-block writer/reader layers execute in microbatch threads.

    The source layer and every later indexer layer use the shared candidate-block
    buffer. In split-replay mode microbatch threads execute only layers before
    the replay cut in full (the cut layer itself only writes KV); otherwise they
    execute every local layer.
    """
    if candidate_source_layer < 0:
        return False
    microbatch_end = min(end_layer, replay_start_layer) if split_replay else end_layer
    return any(
        layer >= candidate_source_layer
        for layer in range(start_layer, microbatch_end)
    )


def candidate_error_message(
    pp_rank: int,
    start_layer: int,
    end_layer: int,
    candidate_source_layer: int,
) -> str:
    return (
        "VLLM_DBO_PP_STAGES cannot microbatch PP stage "
        f"{pp_rank}: layers {start_layer}..{end_layer - 1} include the "
        "two-level candidate-block buffer writer or readers "
        f"(candidate_source_layer_id={candidate_source_layer}). Those layers "
        "share one batch-row-indexed buffer and cannot run inside overlapping "
        "microbatch threads. Remove this stage from VLLM_DBO_PP_STAGES or use "
        "the split-replay stage mode with those layers at/after the replay cut."
    )
