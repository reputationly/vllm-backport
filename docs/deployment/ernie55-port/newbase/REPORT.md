# ERNIE-5.5 新基座 DSA/SM80 落地报告

设计：[`ernie55-dsa-sm80-design.md`](../../ernie55-dsa-sm80-design.md)
证据目录：[`evidence/`](evidence/)

## 1. 结论

**8 层切片模型（真实权重）已经在 A100 + 现网基座（`arm64-sm80-dsv41-rc5-20261207-0ba926a0`）上
用真实权重起来、能服务，HCA(fp8) 与 DSA(bf16) 混合 KV 共存。** 单节点 TP4 与 2 节点 TP4×PP2 都验证过。

| 里程碑 | 状态 | 证据 |
|---|---|---|
| M0-4 混合 KV（两条路线） | ✅ 通过 | `evidence/M0-4-spec-level.md`、`evidence/M0-4-runtime.md` |
| M0-6 2 节点 mp 冒烟 | ✅ 通过 | `evidence/M0-6-mp2node.md` |
| M1 内核 sink（fork 分支） | ✅ 通过，69 测试 | fork 分支 `ernie55-dsa-sm80`，提交 `ce3bc9937f` |
| M2 compat（DSA 绑定 + sink + 5 项断言） | ✅ 通过 | `evidence/M2-slice-bringup-log.md` |
| M2 严格加载 | ✅ 通过（missing=0/truncated=0） | `evidence/M2-strict-load.md` + `ernie_ref/test_strict_load.py`（3 负对照） |
| M3 参考实现与逐层对拍 | ⏳ 未开始 | — |
| M4 全模型 4 节点 | ⏳ 未开始 | — |
| M5 GPUStack 原生部署 | ⏳ 未开始 | — |

## 2. 关键数字

| 项 | 值 |
|---|---|
| 切片 | 前 8 层 + 顶层，11,050 张量，89.9 GiB，第 7 层是 DSA |
| 单节点 TP4 PP1 | KV **37,308** tokens（4096 上下文，util 0.85）|
| 2 节点 TP4 **PP2** | KV **162,629** tokens |
| Phase 3 | 触发（skip-layers 路线），但 `block_size` **256 → 256**，未抬高 |
| 混合 KV 对齐 | `fp8×256 = bf16×128 = 147,456 B/page`，`unify` 成功，无需 full-allocation 兜底 |
| 严格加载 | `params=247 missing=0 truncated=0`（对照老镜像：DSA 权重被丢弃、`wo_b`/`o_gate` 截断）|

## 3. 实现清单（`ernie_compat/rc5_native.py`，全部运行时打补丁，不改插件源码）

| # | 补丁 | 作用 |
|---|---|---|
| 1 | `_patch_config_layer_types` | 补 `layer_types`/`compress_rates`（HCA `heavily_compressed_attention` 128、DSA `indexed_attention` 0），并覆盖 `to_bundled_dspark_draft` 重算 |
| 2 | `_patch_hca` | 插件 mixin + fork SM8x DSV4 attention：复用基类 forward、`_split_qkv_and_norm` 捕获门控、`wo_b` 前向 hook 施加 sigmoid |
| 3 | `_patch_mhc` | mHC 三个入口 **rebind 到 fork 实现**（插件副本多传 `use_tilelang_fallback`，且 broadcast 变体 `hc_mult` 传错）|
| 4 | `_patch_dsa` | DSA 绑 `Ernie5_5TritonMLASparseBackend(supports_sink=True)` + 严格 sink 检查 |
| 5 | `_patch_dtype_route` | 路线 A（default）：`--kv-cache-dtype-skip-layers`；路线 B（`ERNIE_DSA_DTYPE_ROUTE=wrapper`）：改写 `cache_config` 副本 |
| 6 | `_patch_kv_spec` | `get_kv_cache_spec`→`get_kv_cache_config` 改名后重挂 `_dsa_page_spec`（MLA + indexer cache）|
| 7 | `_patch_strict_load` | NaN 毒化 + 载后检查：全 NaN=无来源、部分 NaN=截断，均为致命 |
| 8 | `_assert_bindings` | 每层 DSA 构造后断言：后端类、impl 类、latent=auto、sinks 非空；**并在 impl 被重建后重新注入 sinks** |

## 4. 必须记住的五个坑（都已在真机上踩过）

1. **`MLAAttention.__init__` 会重建 impl**，重建实例拿不到 `sinks` → attention sink **静默失效**。
   必须构造后重新注入 + 断言。
2. **per-layer KV hook 改名**：`get_kv_cache_spec` 在新基座不存在，插件原有覆盖是死代码。
3. **`skip_page_size_padded` 只对普通 `Attention` 生效**，MLA 层不吃；`unify` 也不允许给 MLA 任意补 page。
4. **mHC 入口要用 fork 实现**：插件副本的 broadcast 变体把 `hc_mult` 传成 4，fork 传 `hc_mult=1`。
5. **`api_server` 入口不处理 `--headless`**（两基座 `grep -c` 都是 0），mp 必须用 `vllm serve`；
   容器要 `--network host`。

## 5. 复现步骤

```bash
# 1) 切片产物（90 GiB）
python3 evidence/mk_slice8.py 8            # 在挂了 /root/Models 的容器里跑

# 2) 装插件 + compat + 打补丁的 kernel
bash evidence/install_slice.sh <container>

# 3) 起服务（路线 A）
vllm serve /root/Models/ERNIE-5.5-Slice8 --trust-remote-code --dtype bfloat16 \
  --tensor-parallel-size 4 --pipeline-parallel-size 1 \
  --distributed-executor-backend mp --max-model-len 4096 --block-size 256 \
  --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 7 \
  --kernel-config '{"enable_jit_warmup": false}' --gpu-memory-utilization 0.85
```

## 6. 下一步

1. **M3**：`ernie_ref/` 写 fp32 参考实现（MLA + indexer + sink + VHA + gate），与 vLLM 输出逐层对拍
2. **M4**：全模型 4 节点（16 卡，TP4×PP4，`experts_int8`），E8 性能门槛（含 32K TTFT ≤ 老镜像×1.25）
3. **M5**：GPUStack 原生部署（路线 B）+ 浸泡
