# M3-a-2 记录：逐子模块对拍的现状与一个观测死胡同（2026-12-08）

## 已成立

| 检查 | 结果 |
|---|---|
| 稀疏 MLA 内核 + sink（kernel 级） | ✅ 有量纲元素 ≤2 bf16 ULP，sink 生效（见 `M3-a-kernel.md`）|
| `fused_qkv_a_proj` | ✅ rel 3.0e-3（T=2048 profile 样本，输入有限）|
| `q_a_layernorm` | ✅ rel 3.1e-3 |
| `q_b_proj` | ✅ rel 1.3e-3（chunk 命中 rank=1）|
| `kv_a_layernorm` | ✅ rel 4.4e-3 |
| `o_gate` | ✅ rel 2.6e-3（rank=2）|
| `vha` / `wo_b` | ⚠️ 该样本里 attention 输出全为 0（profile 用的 topk 全 -1），两侧同为 0，**属于空转，不能算通过** |

## 死胡同（记录下来，避免重复踩）

想在**服务路径**上抓一次真实 prefill（T = prompt 长度）的逐子模块 I/O，试了四种办法都没拿到：

1. env 门控 + `hidden_states.shape[0] >= 8`：抓到的是引擎 profile 批次（T=2048、positions 全 0）；
2. 用 `positions` 是否等于 `0..T-1` 判定真实 prefill：CUDA graph 捕获期间 `.item()` 非法，
   报 `operation not permitted when stream is capturing`；加了捕获期跳过之后，真实请求仍未触发；
3. `--enforce-eager`（确认进程命令行里确实有）+ 捕获期保护：仍然只有 profile 批次（T=16/32/64/256）；
4. 按 token 数命名并覆盖式落盘：日志里出现的 T 只有 16/32/64/256，**始终没有 25（本次 prompt 的长度）**，
   而同一时刻 `/v1/completions` 返回 200、`prompt_tokens=25`。

结论：在这个 fork 的 serving 路径上，Python 层的 forward hook 没有被真实请求命中（profile 批次会命中）。
继续在引擎里做插桩性价比太低。

## 改用的办法（下一轮执行）

**离线直调**：在容器里构建第 7 层 DSA 模块（TP1，64 head，不涉及分片），把 checkpoint 权重灌进参数，
然后直接调用各子模块，与"从 checkpoint 独立算出的 fp32"比较：

- `fused_qkv_a_proj` / `q_a_layernorm` / `q_b_proj` / `kv_a_layernorm` / `o_gate`：用随机输入，与上面
  profile 样本的结论互相印证；
- `vha`：`o + V·(Uᵀ·o)`，用**非零随机**输入（这次不再是 0）；
- `wo_b`：`z @ W_o_projᵀ`；
- `rotary_emb`：与自写的 YaRN（`rope_theta=8e6, factor=16, beta_fast=32, beta_slow=1`）比较，
  同时拿到 positions≠0 的样本，补上 RoPE 这一项。

这样完全不依赖引擎的调度/图捕获，结论也更直接。
