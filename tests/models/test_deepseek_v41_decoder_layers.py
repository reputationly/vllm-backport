# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The decoder layer runner must agree whether or not a replay wrapper splits it."""

import torch

from vllm.models.deepseek_v4_1.nvidia.model import DeepseekV4Model

START, CUT, END = 0, 2, 4
NUM_TOKENS = 8


def _fake_run_layer_range(
    self, layer_range, hidden, positions, input_ids, pre_mix, post_mix, res_mix,
    residual, aux_hidden_by_layer, engram_hashes, engram_mask,
):
    layers = list(layer_range)
    self.calls.append(layers)
    return (
        hidden * float(len(layers)),
        residual,
        post_mix,
        res_mix,
        pre_mix,
        None,
    )


def _fake_collapse(self, hidden, residual, post_mix, res_mix, aux, final, n):
    return hidden + 1.0


class _FakeReplayLayers:
    """Stands in for DecoderReplayLayers, mirroring its pass-through branch."""

    def __init__(self, model):
        self.model = model
        self.replay_batch = None

    def __call__(self, hidden, positions, input_ids, pre_mix, post_mix, res_mix, residual):
        out = self.model._run_layer_range(
            range(self.model.decoder_replay_start, self.model.end_layer),
            hidden, positions, input_ids, pre_mix, post_mix, res_mix, residual,
            {}, None, None,
        )
        collapsed = self.model._collapse(out[0], out[1], out[2], out[3], {}, out[5], NUM_TOKENS)
        return collapsed, out[4]


def _make_model(decoder_replay_layers):
    model = object.__new__(DeepseekV4Model)
    model.start_layer = START
    model.decoder_replay_start = CUT
    model.end_layer = END
    model.aux_hidden_state_layers = []
    model.calls = []
    model.decoder_replay_layers = decoder_replay_layers
    model._run_layer_range = _fake_run_layer_range.__get__(model)
    model._collapse = _fake_collapse.__get__(model)
    return model


def _run(model):
    hidden = torch.arange(NUM_TOKENS * 3, dtype=torch.float32).reshape(NUM_TOKENS, 3)
    pre_mix = torch.ones(NUM_TOKENS, 3)
    out, pre, aux = model._run_decoder_layers(
        hidden, None, None, pre_mix, None, None, None, NUM_TOKENS, None, None,
    )
    return hidden, pre_mix, out, pre, aux


def test_single_segment_matches_split():
    single = _make_model(None)
    split = _make_model(None)
    split.decoder_replay_layers = _FakeReplayLayers(split)

    hidden, pre_mix, out_single, pre_single, _ = _run(single)
    _, _, out_split, pre_split, _ = _run(split)

    assert single.calls == [[START, START + 1, CUT, END - 1]]
    assert split.calls == [
        [START, START + 1],
        [CUT, END - 1],
    ]
    torch.testing.assert_close(out_single, out_split)
    torch.testing.assert_close(pre_single, pre_split)


def test_split_keeps_pre_mix_and_hidden_shapes():
    split = _make_model(None)
    split.decoder_replay_layers = _FakeReplayLayers(split)
    _, _, out, pre, aux = _run(split)
    assert out.shape == (NUM_TOKENS, 3)
    assert pre.shape == (NUM_TOKENS, 3)
    assert aux == []
