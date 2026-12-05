# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A PP stage that begins at the replay cut owns no pre-cut layers.

With ``VLLM_PP_LAYER_PARTITION=8,12,20`` the third stage starts exactly at
``max(kv_source_layer_ids)`` (20), so the decoder-replay path runs every one of
its layers and the pre-cut ``_run_layers`` range is empty. That is legal, and
must not trip the carried-state assertion.
"""

from typing import Any

import torch

from vllm.models.deepseek_v41.nvidia.model import DeepseekV4Model


class _NoopLayer:
    """A layer that returns its carried state untouched."""

    def __call__(self, hidden, positions, input_ids, pre_mix, post_mix, res_mix,
                 residual, engram_hashes=None, engram_mask=None, **kwargs):
        return hidden, residual, post_mix, res_mix, pre_mix, None


class _Stub:
    """Just enough of the model to call ``_run_layers``."""

    layers: list[Any] = []
    aux_hidden_state_layers: tuple[int, ...] = ()
    use_sequence_parallel = False
    use_mega_gate = False

    _mega_gate_metadata = DeepseekV4Model._mega_gate_metadata

    _run_layers = DeepseekV4Model._run_layers


def test_empty_stage_range_returns_the_carried_state_unchanged():
    stub = _Stub()
    hidden = torch.zeros(2, 4)
    positions = torch.zeros(2, dtype=torch.long)
    pre_mix = torch.ones(2, 1)

    out = stub._run_layers(
        range(20, 20),
        hidden,
        positions,
        None,
        pre_mix,
        None,
        None,
        None,
        {},
    )

    assert out[0] is hidden
    assert out[4] is pre_mix
    # ``residual``/``post_mix``/``res_mix`` stay None: the replay path owns them.
    assert out[1] is None and out[2] is None and out[3] is None


def test_non_empty_stage_range_still_requires_carried_state():
    """The assertion is still a guard for a real stage that ran no layer."""
    stub = _Stub()
    stub.layers = [_NoopLayer()]
    try:
        stub._run_layers(
            range(0, 1),
            torch.zeros(2, 4),
            torch.zeros(2, dtype=torch.long),
            None,
            None,
            None,
            None,
            None,
            {},
        )
    except AssertionError:
        return
    raise AssertionError("expected the carried-state guard to fire")
