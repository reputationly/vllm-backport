# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio

import vllm.envs as envs
from vllm.entrypoints.launchers.api_server.entry import startup_warmup
from vllm.sampling_params import SamplingParams


class _ModelConfig:
    max_model_len = 4096

    def get_vocab_size(self) -> int:
        return 32000


class _EngineClient:
    """Stands in for the engine process, the external side of the warmup."""

    model_config = _ModelConfig()

    def __init__(self):
        self.requests = []

    async def generate(self, prompt, sampling_params, request_id):
        self.requests.append((prompt, sampling_params, request_id))
        yield None


def test_startup_warmup_prefills_the_configured_prompt(monkeypatch):
    """The warmup must actually reach the engine; a NameError used to be
    swallowed as 'Startup warmup failed; serving anyway'."""
    monkeypatch.setattr(envs, "VLLM_STARTUP_WARMUP_TOKENS", 1024)
    client = _EngineClient()

    asyncio.run(startup_warmup(client))

    [(prompt, params, request_id)] = client.requests
    assert len(prompt["prompt_token_ids"]) == 1024
    assert isinstance(params, SamplingParams)
    assert params.max_tokens > 1
    assert params.ignore_eos
    assert params.skip_reading_prefix_cache
    assert request_id == "startup-warmup"
