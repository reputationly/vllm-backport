#!/usr/bin/env python3
"""A100 TP4 check of Ling CSA row sharding against the unsharded path.

Run inside one A100 worker container with all four GPUs visible:
    CUDA_VISIBLE_DEVICES=0,1,2,3 python3 tp4_csa_shard_check.py
It initializes a real vLLM TP4/NCCL group and exercises production all_gatherv
on dense, nondivisible, short-context, block-boundary and fallback cases.
"""

import os
import socket

import torch
import torch.multiprocessing as mp


def worker(rank, port):
    os.environ.update(
        {
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
            "WORLD_SIZE": "4",
        }
    )
    torch.cuda.set_device(rank)
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        get_tp_group,
        init_distributed_environment,
        initialize_model_parallel,
    )

    config = VllmConfig()
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=4,
            rank=rank,
            local_rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            backend="nccl",
        )
        initialize_model_parallel(tensor_model_parallel_size=4)
    group = get_tp_group()

    from vllm.models.bailing_v3.nvidia.ops.csa import csa_select_tokens, gather_csa_keys
    from vllm.models.bailing_v3.nvidia.ops.csa_prefill_sm80 import (
        csa_prefill_indices_sm80,
    )

    device = torch.device(f"cuda:{rank}")
    head_dim, heads, ratio, budget, page_size = 128, 32, 4, 2048, 4
    blocks = 1300
    pages = (blocks + page_size - 1) // page_size
    for case_id, (prefix, rows) in enumerate(
        [(0, 5), (2047, 5), (4000, 5), (5000, 8), (5000, 3)]
    ):
        torch.manual_seed(123 + case_id)
        cache = torch.zeros(
            pages, page_size, 1, head_dim + 4, dtype=torch.uint8, device=device
        )
        values = torch.randn(blocks, head_dim, device=device).clamp(-3, 3)
        cache.view(-1, head_dim + 4)[:blocks, :head_dim] = values.to(
            torch.float8_e4m3fn
        ).view(torch.uint8)
        scales = torch.rand(blocks, device=device) + 0.1
        cache.view(-1, head_dim + 4)[:blocks, head_dim : head_dim + 4] = scales.view(
            torch.uint8
        ).view(blocks, 4)
        table = torch.arange(pages, dtype=torch.int32, device=device)
        query = torch.randn(rows, heads, head_dim, device=device).to(
            torch.float8_e4m3fn
        )
        weights = torch.randn(rows, heads, device=device)
        out_plain = torch.full((rows, 2176), -1, dtype=torch.int32, device=device)
        csa_prefill_indices_sm80(
            query, weights, cache, table, page_size, prefix, ratio, budget, out_plain
        )
        out_sharded = torch.full((rows, 2176), -1, dtype=torch.int32, device=device)
        csa_prefill_indices_sm80(
            query,
            weights,
            cache,
            table,
            page_size,
            prefix,
            ratio,
            budget,
            out_sharded,
            tp_group=group,
        )
        # The unsharded csa_select_tokens reference is checked too.
        total_blocks = (prefix + rows) // ratio
        keys, key_scales = gather_csa_keys(
            cache, table, page_size, total_blocks, head_dim
        )
        visible = torch.arange(
            prefix + 1, prefix + rows + 1, device=device, dtype=torch.int32
        )
        from vllm.models.bailing_v3.nvidia.ops.csa import csa_block_scores

        expected = csa_select_tokens(
            csa_block_scores(query, keys, weights) * key_scales,
            visible,
            ratio,
            budget,
        )
        ok = (
            torch.equal(out_sharded, out_plain)
            and torch.equal(out_sharded[:, : expected.shape[1]], expected)
            and bool((out_sharded[:, expected.shape[1] :] == -1).all())
        )
        print(f"rank={rank} prefix={prefix} rows={rows} ok={ok}", flush=True)
        assert ok
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(worker, args=(port,), nprocs=4, join=True)
