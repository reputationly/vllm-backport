# 切片模型 bring-up 迭代记录（2026-12-08，A100 / rc5 镜像 / TP4 PP1）

切片：`/root/Models/ERNIE-5.5-Slice8`（前 8 层 + 顶层，11,050 张量，89.9 GiB，config 8 层，
compress_ratios 前 8 个 → 第 7 层是 DSA；vocab 201216 与 tokenizer 原样）。
启动参数：`--tensor-parallel-size 4 --pipeline-parallel-size 1 --block-size 256
--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 7 --distributed-executor-backend mp`，
入口 `vllm serve`。

| 迭代 | 现象 | 处置 |
|---|---|---|
| 1 | `AttributeError: 'Ernie5_5Config' object has no attribute 'layer_types'` | compat 加 config shim（HCA→`heavily_compressed_attention` 128，DSA→`indexed_attention` 0），并覆盖 `to_bundled_dspark_draft` 重算 |
| 2 | `KeyError: 'layers.7.attn.indexer.k_norm.base_layer.bias'` | **不是名字映射问题**：容器里残留旧 `ernie_compat` 包，它把 `M.Ernie5_5DSAAttention` 改回 `Ernie5_5DSA_Ampere`（HCA 结构），于是 checkpoint 的 `indexer.*` 无家可归。删除旧 `ernie_compat`（dist-info 一起）后消失 |
| 3 | `RuntimeError: ERNIE DSA binding check failed: ['backend class']` | 我自己的断言写错：`attn_backend` 是**类对象**，`type(x).__name__` 恒为 `type`。改为 `getattr(backend,"__name__","")` |
| 4 | 断言通过，进入 HCA 前向：`TypeError: _hc_prenorm_gemm_outputs() got an unexpected keyword argument 'use_tilelang_fallback'` | **待办**：插件 mHC 调用与新基座 kernel 签名不一致（newbase-port 设计 D 组项），属 M2 的 HCA 适配范围 |

## 已确认生效的绑定（迭代 4 之前）

```
[ernie-compat] config -> layer_types / compress_rates shim
[ernie-compat] hca -> Ernie5_5HCA_Ampere
[ernie-compat] dsa -> Ernie5_5TritonMLASparseBackend(supports_sink=True)
hca_sel: Ernie5_5HCA_Ampere
dsa_backend: Ernie5_5TritonMLASparseBackend supports_sink: True
check(576,auto): ok      check(576,fp8): 正确拦截
indexer: "DeepGEMM is not supported on this platform; using the Triton MQA logits kernels" ✅
```

## 结论

- 新基座上 **DSA 侧的接缝是对的**：原生 DSA 类 + sink-capable Triton 稀疏后端 + KV spec 重挂
  （`get_kv_cache_spec` → `get_kv_cache_config`）都能起来，indexer 自动走 Triton MQA logits 回退。
- 当前阻塞在 **HCA 前向的 kernel 签名差异**（`_hc_prenorm_gemm_outputs(..., use_tilelang_fallback=)`），
  属 newbase-port-design 的 D 组适配项，需要按该文档逐项跟进。


## 迭代 5–7（同日）

| 迭代 | 现象 | 处置 |
|---|---|---|
| 5 | `TypeError: _hc_prenorm_gemm_outputs() got an unexpected keyword argument 'use_tilelang_fallback'` | compat 加 `_patch_mhc`：包一层吞掉该 kwarg（新基座 kernel 自己按 `is_deep_gemm_supported()` 选回退）。**之后模型构建 + 权重加载全部成功**，进入 `JIT kernel warmup (43 compile keys)` |
| 6 | warmup 中 `AssertionError: x.shape[1] == hc_mult * hidden_size`（`tilelang_kernels.py:1288`，经 `jit_warmup_tilelang_helper.py:155`） | 试 `--kernel-config '{"enable_jit_warmup": false}'`，无效：这条路径是 tilelang JIT 的**首次调用**装饰器，不是可选的 warmup 阶段 |
| 7 | 同上 | **当前阻塞**。根因：fork 的 tilelang warmup 助手用 `model_config.hidden_size`（4096）造 dummy 输入，而 ERNIE 的 mHC 需要 `hc_mult × hidden_size`（16384）。属 fork 侧 warmup 助手不认识 hc_mult，需按 newbase-port 设计修 warmup 输入或跳过该 kernel |

## 状态

- DSA 侧接缝：✅ 全部生效（绑定、sink、KV spec、indexer Triton 回退）
- HCA 侧：✅ 构建与权重加载通过；❌ 卡在 mHC tilelang warmup 的 dummy 形状
- 下一步（M2 收尾）：修 warmup 输入形状（fork 侧，或 compat 里 patch `jit_warmup_tilelang_helper` 跳过 mHC prenorm 的 warmup）
