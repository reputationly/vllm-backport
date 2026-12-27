# DSpark after Ling embedding-load fix (2026-12-27)

- code commit a2a9f3feeb: BailingMoeV3Model creates word_embeddings when
  `get_pp_group().is_first_rank or spec_decode_needs_target_embed(vllm_config)`.
- tests: 3 stage-parametrized cases (rank 0/3/5) in
  tests/v1/worker/test_spec_decode_embed_sharing_pp.py; full file 22 passed,14 skipped.
- image: arm64-sm80-v035-20261227-0247-a2a9f3fe
  digest sha256:d5ca685cb3585191ed28de49b0d73e77a888597d793f6817805393cbc204ef13
  workflow 52046356636 success.
- test instances 187-190 on 6 free nodes; no Mooncake; TP4 PP6; partition
  14,12,12,12,12,10; adapter config from previous round
  /root/Models/_ling33_test/dspark_config_adapter.
- progression:
  1. after embedding fix, startup got past `maybe_share_target_embed` (test5) and failed
     at QSA ring assert: capacity 12 must divide block size1024.
  2. block-size1152 (test6) -> `ValueError: ... 6.0 GiB KV ... available 4.23 GiB`
     at gpu_memory_utilization0.90.
  3. gpu0.95 (test7) -> `prefix_cache_retention_interval(32768) must be multiple of
     scheduler_block_size(1152)`.
  4. retention34560 + block1152 + gpu0.95 (test8, model190): ready_replicas=1.
- gate check: PP5=newapi-A100-0017, nvidia-smi memory.free on all 4 GPUs = 33 MiB
  (<1GiB). STOP per user gate. No concurrency1/4/8, no throughput, no meaningful
  acceptance-length or 1M test; no Mooncake. Model190 deleted, model176 ready.
- ping after startup: max_tokens8; metrics total after warmup: drafts2,
  draft_tokens10, accepted_tokens1, verified_tokens10 (too small to interpret).
