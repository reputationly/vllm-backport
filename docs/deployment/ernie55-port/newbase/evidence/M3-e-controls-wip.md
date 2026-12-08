# M3-e（进行中）：负对照 N1–N5 的做法、首个有效数据点、以及一个 harness 缺陷（2026-12-08）

## 做法

8 层切片模型（TP4/PP1、`--enforce-eager`、真实 prompt 30 token），用
`/v1/completions` 的 `echo=true, logprobs=5, temperature=0` 取**每个 prompt token 的 logprob**，
把它当作端到端数值指纹，然后逐个注入故障，比较指纹变化：

| 控制 | 注入方式（compat 里 env `ERNIE_FAULT`）|
|---|---|
| N1 `sink_off` | DSA 的 `impl.sinks` 与 HCA 的 `attn_sink` 全部填 `-inf` |
| N2 `dsa_skip` | 第 7 层 `forward` 直接返回 0 |
| N3 `vha_off` | `vha.forward` 退化为恒等（DSA + HCA）|
| N4 `gate_off` | `o_gate` 返回 +20（sigmoid≈1，等于去掉门控）|
| N5 `indexer_off` | indexer 选出的 top-k 全部置 −1，只留 128 token 滑窗 |

判据：每个控制都必须让指纹明显变化；**某一个控制不变化，说明对应特性其实没接上**
（这正是 bring-up 时 sink 静默失效那类缺陷的探测手段）。

## 已有数据

```
baseline   n=30  sum(logprob) = -441.9770
vha_off    n=30  sum(logprob) = -456.0473     ← Δ = 14.07（约 3.2%）
```

`vha_off` 是**有效**数据点：去掉 VHA 后指纹明显变化，说明 VHA 真的在路径里、且影响不可忽略。

## harness 缺陷（已定位，重跑脚本已改）

第一次批量运行时：

- `sink_off` 的 curl 返回空（上一轮的引擎还没释放显存，新引擎 OOM）；
- `dsa_skip` 的指纹与 baseline **逐位相同** —— 不是"DSD 层没用"，而是**新引擎没绑上端口**
  （旧引擎仍占着 19850），curl 实际打到了旧实例。

修正版 `m3e_loop3.sh`：

1. 每个用例用**独立端口**（19901…）；
2. curl 前必须在该用例**自己的日志**里看到 `Application startup complete`；
3. 非 baseline 用例还必须看到 `fault injected: <name>`，否则判 `FAULT_NOT_APPLIED` 并跳过；
4. 每次启动前等 `nvidia-smi --query-compute-apps` 归零，避免 OOM；
5. 记录 HTTP 状态码。

## 下一步

用修正版跑 baseline + 5 个控制，产出 N1–N5 表（每项 Δsum、Δmax|logprob|、top-1 是否变）；
其中任何一项不变化都要单独排查"该特性是否真的在路径里"。
