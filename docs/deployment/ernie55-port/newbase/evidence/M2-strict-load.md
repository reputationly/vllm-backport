# M2 严格加载：通过（2026-12-08）

## 做法：NaN 毒化 + 载后检查（不比较名字）

名字集合无法用于守恒等式：插件 loader 返回的是**模型侧**名字，其中还含派生名
（`lm_head.multimax_ranges`），而 checkpoint 侧用的是 HF 名字。改为：

1. 加载前把**每个浮点参数**填成 NaN；
2. 调用插件自己的 `Ernie5_5ForCausalLM.load_weights`（只包装，不替换逻辑，符合 §11 G2）；
3. 载后统计每个参数的 NaN 个数：
   - **全 NaN** → 该参数在 checkpoint 里**没有来源**（老审计里 DSA 权重被丢弃那一类）；
   - **部分 NaN** → 发生了**截断**（写入元素少于参数容量，老审计里 `wo_b`/`o_gate` 那一类）。
4. 已知的"故意只写一部分"（HCA `attn_sink` 的 padding 尾、`hc_*_scale` 的分片切片）白名单放行，
   但仍在日志里列出。

## 结果（8 层切片，TP4，单节点）

```
[ernie-compat] load: params=247 missing=0 truncated=0      ← ×4 个 TP rank
[ernie-compat] load -> strict (NaN-poison check: missing/truncated params are fatal)
GPU KV cache size: 37,308 tokens / Application startup complete.
```

**对照审计结论**：老镜像里 `fused_wqa_wkv`、`wq_b`、`wo_a` 无来源、`wo_b`/`o_gate` 被截断；
换成插件原生 DSA 类之后，**missing=0、truncated=0**，即每个参数都真正由 checkpoint 写入。

## 门槛不是空转：负对照 3/3

`ernie_ref/test_strict_load.py`（纯 CPU，torch 即可跑）驱动同一段检查逻辑：

| 用例 | 期望 | 结果 |
|---|---|---|
| 全部参数被写入 | `[]` | ✅ |
| 一个参数没有来源（模拟 DSA 被丢弃） | `["missing:a"]` | ✅ |
| 一个参数只写了一半（模拟 `wo_b` 截断） | `["truncated:a"]` | ✅ |

```
strict-load negative controls: 3/3 passed
```
