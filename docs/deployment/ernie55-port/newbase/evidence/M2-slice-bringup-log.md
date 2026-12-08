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
