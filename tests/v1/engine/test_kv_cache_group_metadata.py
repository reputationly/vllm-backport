# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ParallelConfig,
    VllmConfig,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.engine.core import EngineCore
from vllm.v1.executor.abstract import Executor
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.worker.worker_base import WorkerBase

pytestmark = pytest.mark.cpu_test

BASE_BLOCK_SIZE = 1536
DCP_WORLD_SIZE = 8


@pytest.mark.parametrize("interleave,expected", [(None, 16), (8, 8)])
def test_global_layout_finalizes_worker_interleave_before_profiling(
    interleave, expected
):
    """Workers with different local blocks must use the global interleave."""
    config = VllmConfig(
        cache_config=CacheConfig(block_size=64, enable_extensible_kv_cache=False),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            decode_context_parallel_size=2,
            distributed_executor_backend="mp",
            cp_kv_cache_interleave_size=interleave or 1,
            _allow_auto_resolve_cp_interleave_size=interleave is None,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="NixlConnector", kv_role="kv_both"
        ),
    )
    config.model_config = SimpleNamespace(supports_kv_cache_grouping=False)
    config.cache_config.kv_cache_layout = "BLHNC"
    workers = []
    specs = []
    for i, block_size in enumerate((16, 64)):
        worker = object.__new__(WorkerBase)
        worker.vllm_config = deepcopy(config)
        worker.vllm_config.cache_config.kv_cache_layout = None
        workers.append(worker)
        spec = AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=64, dtype=torch.float16
        )
        specs.append({f"layer{i}": FullAttentionManager.layer_config(spec)})
    parallel_configs = [config.parallel_config] + [
        worker.vllm_config.parallel_config for worker in workers
    ]

    class ProfilingStarted(Exception):
        pass

    class LocalExecutor:
        set_kv_cache_layout = Executor.set_kv_cache_layout

        def get_kv_cache_layer_configs(self):
            return specs

        def get_supported_kv_cache_layouts(self):
            return [["BLHNC"] for _ in workers]

        def collective_rpc(self, method, args):
            for worker in workers:
                getattr(worker, method)(*args)

        def determine_available_memory(self):
            assert all(
                parallel.cp_kv_cache_interleave_size == expected
                for parallel in parallel_configs
            )
            assert all(
                worker.vllm_config.cache_config.kv_cache_layout == "BLHNC"
                for worker in workers
            )
            raise ProfilingStarted

    engine = object.__new__(EngineCore)
    engine.model_executor = LocalExecutor()
    with pytest.raises(ProfilingStarted):
        engine._initialize_kv_caches(config)


def test_mamba_page_size_is_published_to_stages_without_attention():
    """Every PP stage gets the same Mamba page size, including a stage with no
    attention layer to align against."""
    block_size = 64
    attention_page = 32768  # 16 tokens * 4 heads * 64 * 4 bytes * 2 (K/V)
    config = VllmConfig(
        cache_config=CacheConfig(
            block_size=block_size,
            enable_extensible_kv_cache=False,
            enable_prefix_caching=True,
        ),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=1,
            pipeline_parallel_size=2,
            distributed_executor_backend="mp",
        ),
    )
    config.model_config = SimpleNamespace(supports_kv_cache_grouping=False)
    config.cache_config.kv_cache_layout = "LBNHC"

    workers = []
    for page_size in (attention_page, None):
        worker = object.__new__(WorkerBase)
        worker.vllm_config = deepcopy(config)
        worker.vllm_config.cache_config.mamba_page_size_padded = page_size
        workers.append(worker)

    def layer_configs():
        configs = []
        for i, worker in enumerate(workers):
            mamba_spec = MambaSpec(
                block_size=block_size,
                shapes=((2, 512), (3, 32, 32)),
                dtypes=(torch.float32, torch.float32),
                page_size_padded=(
                    worker.vllm_config.cache_config.mamba_page_size_padded
                ),
            )
            configs.append(
                {
                    f"mamba.{i}": MambaManager.layer_config(
                        mamba_spec,
                        enable_prefix_caching=True,
                        num_speculative_blocks=0,
                    )
                }
            )
        configs[0]["csa"] = FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=16,
                num_kv_heads=4,
                head_size=64,
                dtype=torch.float32,
            )
        )
        return configs

    class ProfilingStarted(Exception):
        pass

    class LocalExecutor:
        set_kv_cache_layout = Executor.set_kv_cache_layout
        set_mamba_block_size = Executor.set_mamba_block_size
        set_mamba_page_size_padded = Executor.set_mamba_page_size_padded

        def get_kv_cache_layer_configs(self):
            return layer_configs()

        def get_supported_kv_cache_layouts(self):
            return [["LBNHC"] for _ in workers]

        def collective_rpc(self, method, args):
            for worker in workers:
                getattr(worker, method)(*args)

        def determine_available_memory(self):
            configs = layer_configs()
            assert all(
                worker.vllm_config.cache_config.mamba_page_size_padded == attention_page
                for worker in workers
            )
            assert all(
                lc.spec.page_size_bytes == attention_page
                for stage in configs
                for lc in stage.values()
                if isinstance(lc.spec, MambaSpec)
            )
            raise ProfilingStarted

    engine = object.__new__(EngineCore)
    engine.model_executor = LocalExecutor()
    with pytest.raises(ProfilingStarted):
        engine._initialize_kv_caches(config)


def _make_engine_core_with_dcp_manager() -> tuple[EngineCore, KVCacheManager]:
    mla_spec = MLAAttentionSpec(
        block_size=BASE_BLOCK_SIZE,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
    )
    mamba_spec = MambaSpec(
        block_size=BASE_BLOCK_SIZE,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
    )
    config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["mla"], mla_spec),
            new_kv_cache_group(
                ["mamba"], mamba_spec, MambaManager.config(enable_prefix_caching=True)
            ),
        ],
    )
    manager = KVCacheManager(
        config,
        max_model_len=BASE_BLOCK_SIZE * DCP_WORLD_SIZE * 2,
        scheduler_block_size=BASE_BLOCK_SIZE * DCP_WORLD_SIZE,
        hash_block_size=BASE_BLOCK_SIZE,
        dcp_world_size=DCP_WORLD_SIZE,
    )
    scheduler = SimpleNamespace(kv_cache_config=config, kv_cache_manager=manager)
    engine_core = object.__new__(EngineCore)
    engine_core.scheduler = scheduler
    return engine_core, manager


def test_kv_cache_group_metadata_uses_effective_dcp_block_sizes() -> None:
    engine_core, manager = _make_engine_core_with_dcp_manager()

    metadata = engine_core.get_kv_cache_group_metadata()

    # DCP scales attention blocks but does not scale replicated Mamba state.
    assert [item["block_size"] for item in metadata] == [12288, 1536]
    assert [item["kind"] for item in metadata] == ["mla_attention", "mamba"]

    managers = manager.coordinator.single_type_managers
    assert [item["block_size"] for item in metadata] == [
        manager.block_size for manager in managers
    ]
