# M3-e：负对照 N1–N5 最终结果（2026-12-08/09）

## 环境与口径

8 层切片（TP4/PP1、`--enforce-eager`、util 0.80），**同一个 458 token 的长 prompt**
（覆盖 `sliding_window=128`，因此 indexer 真正参与），取每个 prompt token 的 logprob 作指纹。
每个控制**重建容器** + 独立端口 + 用节点 IP 探 `/health` + 校验 `fault injected: <name>`；
驱动脚本 `evidence/controls_driver.py`（Python，避免 shell 引号问题）。

## 结果（baseline sum = **-7002.4739**）

| 控制 | sum | Δsum | mean\|Δ\| | max\|Δ\| | token 变化 |
|---|---|---|---|---|---|
| `sink_off`（sink 全 -inf） | -6970.9997 | **+31.4742** | 1.0105 | 8.526 | 457/458 |
| `dsa_skip`（第 7 层输出置 0） | -7594.9687 | **-592.4948** | 1.7432 | 9.231 | 457/458 |
| `vha_off`（VHA 恒等） | -7423.0214 | **-420.5475** | 2.2348 | 13.204 | 457/458 |
| `gate_off`（o_gate→+20） | -7473.3600 | **-470.8861** | 5.5728 | 31.808 | 457/458 |
| `indexer_off`（indexer top-k 清空） | -7308.1661 | **-305.6922** | 0.9813 | 7.405 | **329/458** |

## 判读

- **五个控制全部显著改变指纹**，说明 sink、DSA 层、VHA、门控、indexer 五条通路都真的接在路径里，
  没有静默旁路；
- `indexer_off` 只改变 **329/458** 个 token —— 恰好是"前 128 个 token 仍在滑窗内、不受 indexer 影响"
  的预期形态，这个数字本身就是对 `merge_swa_topk` 语义的一次独立验证；
- `sink_off` 的 Δ 最小（+31.5，mean|Δ|≈1.01），与"6 层 HCA + 1 层 DSA 各有 sink、且 sink 是
  有限值"的量级相符；`gate_off` 最大（mean|Δ| 5.57、max 31.8），符合门控是在 16384 维上逐元素相乘。

## 曾经踩到的三个坑（都已在脚本/代码里修掉）

1. `_verify_sinks` 严格拒绝 `-inf`，把 `sink_off` 自己挡住了 → 故障模式放行有限性检查；
2. 容器用 `--host <节点IP>` 绑定，用 `127.0.0.1` 探 `/health` 永远失败 → 改用节点 IP；
3. `gate_off` 替换 `o_gate` 时返回类型不匹配（该模块可能返回 tensor 或 (tensor, bias)）→ 首次调用探测原返回类型再决定。

## 结论

**M3-e 通过，M3 全部完成。**
