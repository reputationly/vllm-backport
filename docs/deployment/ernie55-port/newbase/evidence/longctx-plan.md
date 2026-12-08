# 长上下文 M3：计划、已就绪的钩子、以及首轮的三个环境坑（2026-12-09）

## 目标（决定"indexer 挑得对不对"）

| 项 | 门槛 |
|---|---|
| indexer top-k（T ≫ 2048）与 fp32 参考 | **Jaccard ≥ 0.98** |
| DSA 层输出与 fp32 参考（逐 token） | **cos ≥ 0.999** |
| 负对照：去 sink / 随机 top-k / 关 indexer | **必须让上面两条失败** |
| 档位 | 4K（先跑通）→ 8K → 32K → 128K |

## 已就绪的钩子（`ernie_compat/rc5_native.py`）

- `ERNIE_DUMP_LAYER7=1`：在 DSA 层上装模块级 + 内核级 dump；
- `ERNIE_DUMP_MIN_TOKENS`：只有 token 数 ≥ 该值的调用才记录（长上下文用，过滤 profile 批次）；
- `ERNIE_DUMP_OVERWRITE=1`：**覆盖式**记录（分块 prefill 时保留"前缀最长"的那一块，而不是第一块）；
- 模块级新增 `indexer_raw`：`indexer.indexer_op.topk_indices_buffer`，即 **indexer 自己选的 top-k**
  （`merge_swa_topk` 之前），这是与 fp32 参考比 Jaccard 的对象。

## 首轮踩到的三个环境坑（都不是模型问题）

1. **分块 prefill**：8K prompt 在 `--max-num-batched-tokens` 默认值下被切成 2048 的块，
   模块钩子的 `min_tokens=7000` 永不满足 → 只有内核级 dump（T=2048）。
   解决：要么把 batch budget 开到 ≥ prompt 长度（单块），要么用覆盖式 dump 取"前缀最长"那块。
2. **prompt 与 token 数换算错**：我的"一句话单元"是 14 个词 ≈ **8.2 token**（不是 1–2 token），
   4600 个单元 = 16385 token，直接撞 64K/16K 上限报 400。正确做法是按响应里的
   `usage.prompt_tokens` 校准，或先用小请求试长度。
3. **残留显存**：连续起停后旧 worker 成了宿主机孤儿，占着 31.6 GiB，
   新引擎 `profiling` 阶段一律 OOM（`Tried to allocate 2.00 GiB`）。
   **每次启动前必须确认 `nvidia-smi --query-compute-apps` 为 0**——
   这条我在 `controls_run.sh` 里做过，但 `lc_run2.sh` 忘了加，白跑三轮。

## 下一轮的执行顺序（脚本已定稿要点）

1. 启动前：`pkill -9` 容器内 vllm + 杀宿主孤儿 + 等到 `apps=0`；
2. `--max-num-batched-tokens 4096`、prompt ≈ 3800 token（≈460 个 14 词单元），
   `ERNIE_DUMP_MIN_TOKENS=3000`、`ERNIE_DUMP_OVERWRITE=1`；
3. 一次请求后检查 `layer7.pt` 是否含 `indexer_raw` 且 T≈3800；
4. 用 `longctx_indexer.py`（待写）在 GPU 上算 fp32 logits → top-2048 → 与 `indexer_raw` 比 Jaccard；
5. 用 `kernel_ref.py`（已有）在 `kernel.pt` 上算 cos；
6. 三个负对照各跑一遍，确认两条门槛都会失败。
