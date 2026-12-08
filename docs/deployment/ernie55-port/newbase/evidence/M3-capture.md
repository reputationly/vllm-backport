# M3 第一步：第 7 层 DSA 模块的输入/输出捕获（2026-12-08）

## 目的

对拍第 7 层完整的 DSA 模块（MLA + indexer + sink + VHA + 门控），先拿到**成对的
输入/输出**，再用 fp32 参考实现在同一输入上重算并比较。

## 怎么抓的

`ernie_compat/rc5_native.py` 里新增（仅当 `ERNIE_DUMP_LAYER7=1` 生效）一个 forward hook，
挂在 DSA 层上，第一次拿到 `hidden_states.shape[0] >= 8` 的调用时把下面几项存盘：

| key | 含义 |
|---|---|
| `hidden_states` | 该层 attention 的输入（fp32，CPU）|
| `positions` | 位置输入 |
| `out` | 该层 attention 的输出（fp32，CPU）|
| `attn_sink` | 本层 sink 参数的实际值 |
| `topk` | indexer 选出的 top-k 索引缓冲 |

## 本次捕获

| 项 | 值 |
|---|---|
| 节点/容器 | llmc01（gpucheck-1-0001，10.0.0.153）`m3`，4×A100-40G，`--network host` |
| 镜像 | `arm64-sm80-dsv41-rc5-20261207-0ba926a0` |
| compat sha256(前16) | `9ea70cac535ec2bd` |
| kernel / impl sha256(前16) | `ae34fb617a94` / `e3b5367499b2`（安装脚本逐个校验通过）|
| 启动 | TP4 PP1，8 层切片，`--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 7`，warmup 默认开启 |
| 结果 | `Application startup complete`，KV 37,235 tokens，`/v1/completions` 正常返回 |
| dump | `/tmp/dump7/layer7.pt`，84,953,422 B，sha256 = `c2b17f7e3fed1ab885943be5f6bc2305d9f3bb860e9558983ed926c7f4ff4ba2`（本地副本 `/tmp/layer7_dump.pt`）|

注：该次 dump 发生在引擎的 profile/warmup 前向（真实权重 + 随机 hidden states），输入与输出是
**同一次调用的成对数据**，对拍有效；若要真实语料的 dump，把 hook 的触发条件改成
"positions 连续且长度 ≥ 16"再发一次 prefill 即可。

## 第 7 层 checkpoint 张量清单（写参考实现用）

非专家张量 31 个：

```
self_attn.q_a_proj.weight / q_a_layernorm.weight / q_b_proj.weight
self_attn.kv_a_proj_with_mqa.weight / kv_a_layernorm.weight / kv_b_proj.weight
self_attn.o_proj.weight            -> wo_b
self_attn.gate_proj.weight         -> o_gate
self_attn.vha_postmix_U / vha_postmix_V
self_attn.core_attention.softmax_offset                   -> attn_sink
self_attn.core_attention.indexer.{k_norm.weight,k_norm.bias,wk.weight,wq_b.weight,weights_proj.weight}
input_layernorm.weight / post_attention_layernorm.weight
self_attention_hyper_connection.{alpha_pre,alpha_post,alpha_res,bias,mapping_proj.weight}
mlp_hyper_connection.{alpha_pre,alpha_post,alpha_res,bias,mapping_proj.weight}
block_sparse_moe.latent_norm.weight / shared_experts.w{1,2,3}.weight
```

形状（来自审计与 config）：`q_b_proj [16384,1024]` = 64 head × 256（192 nope + 64 rope），
`kv_b_proj [28672,512]` = 64 × 448（192 k_nope + 256 v），`o_proj [4096,16384]`，`gate_proj [16384,1024]`。

## 下一步

1. 按插件 forward 写 fp32 参考（MLA → sink → VHA → o_gate → wo_b），喂这对输入，比较 `out`
2. indexer 的 top-k 用同一输入重算，与 `topk` 比较（FP8 + Hadamard 模拟）
3. 通过后依次做 mHC、HCA 层、8 层端到端 + N1–N5
