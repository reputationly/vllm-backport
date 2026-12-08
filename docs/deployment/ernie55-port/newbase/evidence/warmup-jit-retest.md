# `enable_jit_warmup` 复测：之前"必须关掉"的结论是错的（2026-12-08）

## 复测

节点 llm45（10.0.0.138，4×A100-40G，全新容器），**不传** `--kernel-config`（即 warmup 保持默认开启）：

```
[Worker_TP*] JIT kernel warmup starting.
[TileLang] TileLang begins/completes to compile kernel `mhc_pre_big_fuse_with_norm_tilelang`
[Worker_TP0] WARNING fused_moe.py:1350 Using default MoE config.
GPU KV cache size: 37,284 tokens
Application startup complete.
```

期间 GPU 峰值 25.2 GiB/卡，**没有 OOM，也没有触发 memory_summary 分支**。

## 结论与修正

| 项 | 之前（`evidence/M2-rework-sink-and-load.md` §3） | 现在 |
|---|---|---|
| warmup 开启能否起 | 断言"40G 卡上必须关掉"，依据是 llm21 上 util 0.85/0.80/0.70 三次 OOM | **能起**。llm21 那三次是**节点残留显存**污染（同节点上此前被我杀掉/中断的 runner 仍占着 ~17 GiB），不是 warmup 本身 |
| 复现命令里的 `enable_jit_warmup=false` | 保留 | **删除**。E8 性能数据应当在 warmup 开启（默认）的配置下采集 |
| mHC warmup 断言 | bring-up 时曾失败 | 换用 fork 实现后不再出现，本次 warmup 全程通过 |

## 影响

- 该条不再阻塞 M4；M4 的启动命令**不带** `--kernel-config`。
- 需要保留的教训是环境侧的：同一节点反复中断 runner 会留下孤儿进程占显存，**每次测量前必须确认
  `nvidia-smi --query-compute-apps` 为空**（此后所有测量脚本都先做这一步）。
