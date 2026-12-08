# M3-e：负对照 N1–N5 的端到端指纹（2026-12-08，第三版 harness）

## 方法

8 层切片（TP4/PP1、`--enforce-eager`、util 0.80），真实 prompt 30 token，
`/v1/completions` 取每个 prompt token 的 logprob 作为数值指纹。每个控制**重建容器**、
独立端口、`/health` 判就绪、校验 `fault injected: <name>` 标记。

## 结果（第三版 harness，无端口/显存污染）

| 控制 | Δsum(logprob) | mean\|Δ\| | max\|Δ\| | token 变化 | 判读 |
|---|---|---|---|---|---|
| baseline | — | — | — | — | sum = **-441.9770** |
| `dsa_skip`（第 7 层输出置 0） | **-14.0703** | 0.7018 | 2.166 | 30/30 | ✅ DSA 层确实在路径里且影响显著 |
| `vha_off`（VHA 恒等） | **-27.6027** | 1.6445 | 7.413 | 30/30 | ✅ VHA 影响很大 |
| `sink_off`（sink 全 -inf） | **0.0000** | 0.0000 | 0.0000 | 30/30 | ⚠️ 完全无变化，需查 |
| `indexer_off`（indexer top-k 清空） | **0.0000** | 0.0000 | 0.0000 | 30/30 | ⚠️ 完全无变化，**原因已明确** |
| `gate_off`（o_gate→+20） | 未取得（NOT_READY） | — | — | — | 注入实现有 bug（见下） |

## 两个 0 的解释

- **`indexer_off` = 0 是预期行为**：prompt 只有 30 token，而滑窗 `sliding_window=128`，
  所有 token 本来就在窗内，`merge_swa_topk` 的结果与 indexer 的 top-k 无关 ——
  也就是说这个 prompt **根本没触发 indexer**。要用长度 > 128 的 prompt 才能测。
- **`sink_off` = 0 需要进一步查**。离线证据（`M3-a-kernel.md`）里去掉 sink 会让
  第 7 层输出最大偏 **9.56**（out_max 9.69），所以 sink 在层内是**material** 的；
  端到端却毫无变化，说明**故障注入没真正到内核**。最可能的原因：`process_weights_after_loading`
  会用 `attn_sink` 参数重建 `impl.sinks`，把我们在 `__init__` 里的 `fill_(-inf)` 覆盖掉
  ——和 bring-up 时"sinks 身份"那个坑同源。

## `gate_off` 未就绪的原因

注入里用了 `module.output_size`（`ColumnParallelLinear` 上不存在该属性）→ 构造期抛异常，
引擎起不来。改成用 `q_c` 的宽度与 `gate_proj.weight.shape[0]` 推输出维度即可。

## 下一轮要做的三件事

1. 把参数级故障（`sink_off` / `gate_off`）挪到 **`process_weights_after_loading` 之后**施加；
2. 用 **≥ 300 token** 的 prompt 重测 `indexer_off`（并顺带复测 sink）；
3. 修 `gate_off` 的输出维度。
