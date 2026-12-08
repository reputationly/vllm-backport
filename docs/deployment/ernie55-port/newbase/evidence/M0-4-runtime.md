# M0-4 真机结果（8 层切片，A100，2026-12-08）

## 8 层切片模型**已在 A100 上启动并服务**

```
镜像 : arm64-sm80-dsv41-rc5-20261207-0ba926a0（现网基座）
模型 : /root/Models/ERNIE-5.5-Slice8（前 8 层，11,050 张量，89.9 GiB，第 7 层是 DSA）
参数 : TP4 PP1 | vllm serve | mp | block 256 | kv fp8 + skip-layers 7 | util 0.85 | max_model_len 4096
--- 启动结果 ---
[ernie-compat] config -> layer_types / compress_rates shim
[ernie-compat] hca -> Ernie5_5HCA_Ampere
[ernie-compat] mhc -> rebound N entry points to the fork implementations
[ernie-compat] dsa -> Ernie5_5TritonMLASparseBackend(supports_sink=True)
[ernie-compat] kv spec -> _dsa_page_spec re-applied via get_kv_cache_config
[ernie-compat] dsa layer ok: heads=16 head=576 latent=auto sinks=16     ← ×4 个 rank
Using DeepSeek's fp8_ds_mla KV cache format.                            ← HCA 用 fp8
Using BLNHC KV cache layout.
Available KV cache memory: 8.6 GiB
GPU KV cache size: 37,308 tokens   (max_model_len 4096 → 并发 9.11×)
Application startup complete.  http=200
chat 冒烟：200，返回内容（8 层切片，输出本身无意义，只验证链路）
```

**关键点：HCA(fp8_ds_mla) 与 DSA(bf16=auto) 在同一个 KV 池里共存并成功规划** —— 这正是 M0-4 要回答的问题。

## 五条断言

| # | 断言 | 结果 |
|---|---|---|
| a | Phase 3 是否触发 | 触发（设了 skip-layers）；`skip_page_size_padded` 被写入，但 **日志里没有 `Setting attention block size to`** → 未抬高 block |
| b | `cache_config.block_size` before → after | **256 → 256** ✅ |
| c | `_check_aligned_block_size` | 未抛错（引擎完整启动）✅ |
| d | 6 个 DSA 层的 spec | 运行时逐层 spec 日志未落到主日志（疑在 worker 子进程 stdout）；**spec 级已实测**：DSA `block=64, page=73,728, align=9216` → unify 后 `block=128, page=147,456`，与 HCA `block=256, page=147,456` 相等（见 M0-4-spec-level.md）|
| e | KV 容量 | 切片（8 层、max_model_len 4096）：**37,308 tokens**；1M 全模型的容量需 M4 实测 |

## bring-up 期间修掉的 4 个真问题

1. `layer_types`/`compress_rates` 缺失（config shim）
2. 容器残留旧 `ernie_compat` 把 DSA 换回 HCA 结构（删包）
3. `_hc_prenorm_gemm_outputs(use_tilelang_fallback=)` 签名变更 → **改为直接 rebind 到 fork 的同名实现**（插件自带的是 20261202 之前的副本：多传了一个 kwarg，且 broadcast 变体把 `hc_mult` 传成 4，而 fork 传 `hc_mult=1`，触发 `assert x.shape[1]==hc_mult*hidden_size`）
4. 我的断言写错（`attn_backend` 是类对象）

## 尚未做

- M0-6（2 节点 mp 冒烟，`vllm serve --headless`，判据 `headless multiproc executor`）
- M2 后半：严格加载（按层计数 + 切片哈希）
- 逐层对拍（M3）
