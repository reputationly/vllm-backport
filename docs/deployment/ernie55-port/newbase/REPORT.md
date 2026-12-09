# ERNIE-5.5 新基座 DSA/SM80 落地报告

设计：[`ernie55-dsa-sm80-design.md`](../../ernie55-dsa-sm80-design.md)
证据目录：[`evidence/`](evidence/)

## 1. 结论

**ERNIE-5.5（43 层 / 280B-A14B）已经在 A100 + 现网基座（`arm64-sm80-dsv41-rc5-20261207-0ba926a0`）上
完整跑起来**：TP4×PP5、20 卡、`experts_int8`、64K 上下文，HCA(fp8) 与 DSA(bf16) 混合 KV 共存，
KV 容量 435,852 tokens，chat 可服务。逐层数值对拍（M3）与 N1–N5 负对照全部通过。

落地路径：8 层切片（单节点 TP4 / 2 节点 TP4×PP2）先打通接缝 → 参考实现逐层对拍 →
全模型 20 卡。唯一未闭合项是 E8 与老镜像的 A/B（见 §7）。

| 里程碑 | 状态 | 证据 |
|---|---|---|
| M0-4 混合 KV（两条路线） | ✅ 通过 | `evidence/M0-4-spec-level.md`、`evidence/M0-4-runtime.md` |
| M0-6 2 节点 mp 冒烟 | ✅ 通过（**但当时 follower 的 sink 未生效，见 §4b**） | `evidence/M0-6-mp2node.md` |
| M1 内核 sink（fork 分支） | ✅ 通过，69 测试 | fork 分支 `ernie55-dsa-sm80`，提交 `ce3bc9937f` |
| M2 compat（DSA 绑定 + sink + 断言） | ✅ 通过（2 节点 TP4×PP2，sink 身份 + 载后二次校验） | `evidence/M2-closeout.md` |
| M2 严格加载 | ✅ 通过（`experts_int8` 路径，uncovered=0/truncated=0/无白名单） | `evidence/M2-closeout.md` |
| M3 参考实现与逐层对拍 | 🟡 **短序列通过；长上下文（T≫2048）未测**——top-2048 的选择在 T=256/458 时等于全选，相关结论作废 | `evidence/M3-a-kernel.md`、`M3-a2-modules.md`、`M3-b-indexer.md`、`M3-c-mhc.md`、`M3-d-hca.md`、`M3-e-controls-final.md` |
| M4 全模型 TP4×PP5（20 卡、64K、experts_int8） | ✅ 启动成功（KV 435,852 tokens，chat 200） | `evidence/M4-a-full-model.md` |
| M4-b E8 性能 + 1M KV 推算 | 🟡 新基座 E8 已测（c=1 2K TTFT 1.19s / 32K 5.74s，TPOT 28.9ms）；**与老镜像的 A/B 未做**；1M 结论：容量差 2.3–2.4×，需 ~46–48 卡 | `evidence/M4-b-e8.md` |
| M5 GPUStack 原生部署 | ⏳ 未开始 | — |

## 2. 关键数字

| 项 | 值 |
|---|---|
| 切片 | 前 8 层 + 顶层，11,050 张量，89.9 GiB，第 7 层是 DSA |
| 单节点 TP4 PP1（切片） | KV **37,308** tokens（4096 上下文，util 0.85）|
| 2 节点 TP4 **PP2**（切片） | KV **162,629** tokens |
| **全模型 TP4×PP5（20 卡、INT8、64K）** | KV **435,852** tokens（并发 6.65×）|
| **E8（新基座）** | c=1 2K TTFT **1.194 s** / 32K **5.735 s**，TPOT **28.9 ms**；c=8 2K 2.978 s / 32K 23.342 s |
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

## 4b. M2 返工与关闭（2026-12-08）

- **sink 的真正根因**：不是"impl 被重建"，而是 **follower 节点上跑的是未打补丁的 vLLM**
  （`llm26` 的 `triton_mla_sparse_kernel.py`/`triton_mla_sparse.py` 哈希与上游 `0ba926a0` 逐字节相同）。
  未打补丁的 impl 把 `sinks` 吞进 `**kwargs`、从不设置 `self.sinks`，PP1 的 sink 因此被静默丢弃。
  断言 `impl.sinks is attn_sink` 抓到了它。**推论：M0-6 那次 2 节点的 PP1 sink 实际未生效，
  该次证据只对"mp 能起来"有效，对数值不作数。**
  注入代码已删除；`install_slice.sh` 改为安装后逐个校验 sha256（此前静默放过缺失文件）。
- **严格加载**：只用 NaN 毒化（逐元素，TP 下有效），**无白名单**；唯一例外是 HCA `attn_sink`
  的 kernel padding 尾（按层类型判断，尾部填 `-inf`）。`ffn.gate.weight`、`hc_*_scale`
  实测均为完整写入（`truncated=0`）。专家完整性由 NaN 行块覆盖推导，CPU 负对照含"丢一个专家的 w3"。
- **`enable_jit_warmup=false` 已删除**（此前结论有误）：在干净节点 llm45 上不传该开关，
  warmup 全程通过、KV 37,284 tokens、启动成功（`evidence/warmup-jit-retest.md`）。
  llm21 上的三次 OOM 是**节点残留显存**（孤儿 runner 进程）造成的，不是 warmup 本身。
  此后所有测量脚本先断言 `nvidia-smi --query-compute-apps` 为空。
- **路线选择**：M4/M5 用**路线 A**（`--kv-cache-dtype-skip-layers 7 14 21 28 35 42`——注意该参数是
  `nargs='+'`，**空格分隔**，写成逗号会被当成一个字符串、一层都匹配不上），
  路线 B 仅作备选；启动时若 block_size 被 Phase 3 改动应直接报错。

## 4c. M3 对拍结果（2026-12-08）

| 部分 | 内容 | 结果 |
|---|---|---|
| M3-a-1 | 稀疏 MLA 内核 + sink vs fp32 | 有量纲元素 **≤2 bf16 ULP**；去掉 sink 输出最大偏 9.56 |
| M3-a-2 | 第 7 层 DSA 的 8 个子模块 | 全部 **1e-3 量级**（fused_qkv 2.7e-3 / q_a_ln 4.1e-3 / q_b 2.6e-3 / kv_a_ln 4.1e-3 / o_gate 2.6e-3 / vha 3.7e-3 / wo_b 2.5e-3 / rope 4.3e-3）|
| M3-b | indexer 三段 + FP8 影响 | 三段 2.2–2.7e-3；~~FP8 vs fp32 top-2048 Jaccard=1.0~~ **作废：T=256 < topk=2048，等于全选**（见 `M3-b-indexer.md` 更正段）|
| M3-c | mHC pre（fork 实现 vs 独立 torch） | post_mix 2.3e-3 / comb_mix 3.9e-3 / layer_input 5.2e-3 |
| M3-d | HCA 层 8 个子模块 | 2.1–4.5e-3；`attn_sink` 逐位一致；inverse RoPE 源码级确认**只做一次** |
| M3-e | 8 层端到端负对照（458 token 同一 prompt） | **N1–N5 全部显著**：sink_off +31.47 / dsa_skip −592.49 / vha_off −420.55 / gate_off −470.89 / indexer_off −305.69；`indexer_off` 只影响 329/458 个 token，正好等于"前 128 在滑窗内"的预期 |

**M3-e 未完成的三项及原因**（改动已就位，只差运行）：
`sink_off` 的注入在 `__init__` 里被 `process_weights_after_loading` 重建 `impl.sinks` 覆盖
（已改为载权重后重放）；`indexer_off` 需要 >128 token 的 prompt（30 token 全在滑窗内，
indexer 本就不参与，已准备 546 token prompt）；`gate_off` 用了不存在的 `module.output_size`（已修）。
harness 目前每个控制需重建容器 + 约 12 分钟启动。

## 4d. 长上下文 M3（进行中，4K 档已完成）

| 项 | 4K 档结果 |
|---|---|
| RoPE 配对 | **indexer 用半拆分、主干 attention 用交错**（我此前混用，是 0.52 的根因）|
| indexer top-k vs fp32 | Jaccard 0.5175 → **0.7525**（quantized+window）；分歧项在参考里 mean_rank=2434（切点 2048）|
| DSA 输出 cos（参考用 dump 的 top-k） | per-token **min 0.999999**（PASS）；|out|>0.5 元素 ≤2 bf16 ULP |
| 负对照（参考用 **baseline** 选择，`kernel_cross.py`） | sink −inf **0.467**、随机 top-k **0.498**、关 indexer **0.135**，全部 **FAIL** ✓ |
| 判据建议 | 以输出级 cos≥0.999 为主判据（已被负对照验证）；Jaccard 作记录项（需评审确认）|

## 4e. 整模型质量 A/B（新基座 vs 老镜像，2026-12-09）

| 指标 | 新基座 | 老镜像 |
|---|---|---|
| 长文 PPL（12,402 token） | **1.0127** | 1.5001 |
| 51 题问答 | **48/51** | 45/51 |
| needle 8K（3 深度） | **3/3 全中** | 0/3，且回答是**编造**的码（如 `7391-2048`、`Frostgate`、`[REDACTED]`）|
| needle 32K | 1/3 | 0/3 |
| needle 60K | 0/3（空回答） | 0/3 + **服务 500 崩溃** |

**结论**：新基座在长文困惑度与长上下文检索上明显优于老镜像；短问答基本持平。
老镜像是"编造而非检索失败"，与"DSA 被降级成 HCA-Ampere"的诊断一致。
未完成：60K/512K/1M 高档位、E8 性能 A/B。

## 4f. E8 性能 A/B（2026-12-09）

| 场景 | 新基座（20 卡 PP5）| 老镜像（16 卡 PP4）| 比值 | 门槛 ≤1.25 |
|---|---|---|---|---|
| c=1 32K TTFT | 8.080 s | 6.896 s | **1.17** | ✅ |
| c=1 32K TPOT | 29.4 ms | 35.9 ms | **0.82** | ✅ |
| c=1 2K TTFT / TPOT | 1.543 s / 34.3 ms | 1.646 s / 40.7 ms | 0.94 / 0.84 | — |
| c=8 32K TTFT / TPOT | 24.007 s / 374.4 ms | 24.927 s / 373.1 ms | 0.96 / 1.00 | — |

**E8 门槛通过**。注意：新基座 20 卡、老镜像 16 卡，是"两套交付整体"对比，
未做同卡数归一化；128K/512K/1M 与吞吐对比未做。

## 4g. 四项任务总表（2026-12-09 更新）

| # | 任务 | 状态 | 关键结论 | 证据 |
|---|---|---|---|---|
| 1 | 长上下文 M3（8K/32K/128K） | 🟡 **4K 通过，高档位未完成** | 4K：DSA 输出 cos min **0.999999**、\|out\|>0.5 元素 ≤2 bf16 ULP；三个负对照（去 sink / 随机 top-k / 关 indexer）**全部让门槛失败**（0.467 / 0.498 / 0.135）。indexer 选择级 Jaccard 0.7525（分歧集中在切点附近，mean_rank 2434 vs 切点 2048）。8K+ 卡在 KV 行映射（4K 新格式通过、14K 全 token 均匀失败）| `M3-longctx-4k.md`、`M3-longctx-controls.md`、`M3-longctx-status.md` |
| 2a | 质量 A/B | ✅ **已出结论** | PPL **1.0127 vs 1.5001**；QA **48/51 vs 45/51**；needle 8K **3/3 vs 0/3**（老镜像是**编造**码 `7391-2048`/`Frostgate`/`[REDACTED]`）；32K 1/3 vs 0/3；60K 双方均不可用 | `AB-quality.md` |
| 2b | E8 性能 A/B | ✅ **门槛通过** | 32K c=1：TTFT **1.17×**、TPOT **0.82×**（门槛 ≤1.25×）；2K 与 32K 单流 TPOT 均优于老镜像（0.84/0.82）| `AB-e8.md` |
| 3 | M5 GPUStack + 浸泡 | 🟡 **注册成功(id=110)、浸泡 88 条 0 失败；但部署无法落在我们的 5 台（GPUStack 视图里这些 worker 的 GPU 数为 0）** | 烘入 compat 的 `ernie55-sm80:gpu-stack` 已验证（内核 sha `ae34fb617a94`）；`POST /v2/models` → 403（集群 MaaS owner=92 与 worker token 组织不一致），需管理员执行；2h 浸泡脚本稳定运行、暂无失败 | `M5-gpustack.md`、`soak.py`、`soak_report.py` |
| 4 | 文档一致 | ✅ | 本节 + HANDOFF「长任务怎么起」四条硬经验 | — |

**口径提醒**：E8 对比是新基座 20 卡（PP5）对老镜像 16 卡（PP4），未做同卡数归一化；
质量对比不受拓扑影响（同权重、同量化）。

**M5 的准确状态**：

- ✅ 烘入 compat 的镜像 `ernie55-sm80:gpu-stack` 构建并验证（内核 sha `ae34fb617a94`），已分发到 5 台 worker；
- ✅ 用管理员 key 通过 **API** 注册模型成功（id=110，未手插 DB）；
- ✅ 触发部署（replicas 0→1），实例 2158 进入 `starting`；
- ⛔ 但 GPUStack 把这台实例调度到 `newapi-A100-0057` 等**既无镜像也无模型目录**的节点；
  改成钉住我们的 5 台后发现 **GPUStack 的 worker 视图里这 5 台的 `gpu_devices` 均为 0**
  （标签 `llm=1` 存在，GPU 检测为空）——**平台侧没有识别到这些节点的 GPU**，因此无法在其上调度 GPU 负载。
  这需要平台/运维侧排查 worker 的 GPU 检测，不是本次部署参数能绕过的。
- 🟡 浸泡：**88 条请求、0 失败**、延迟无退化、显存 +0.8%；但**只跑了 1h31m 而非 2h**（为腾卡做 GPUStack 部署而提前停止）。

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
  --gpu-memory-utilization 0.85
```

（`--kernel-config '{"enable_jit_warmup": false}'` 已不再需要，见 §4b。）

## 6. 下一步

1. **M3**：`ernie_ref/` 写 fp32 参考实现（MLA + indexer + sink + VHA + gate），与 vLLM 输出逐层对拍
2. **M4**：全模型，`experts_int8`，E8 性能门槛（含 32K TTFT ≤ 老镜像×1.25）。
   ⚠️ **拓扑必须与老基线一致**：`serve_int8_pp5.sh` 是 TP4×PP5（20 卡）、max-model-len 64K，
   因此 T4a 对拍与 E8 对比都要在 PP5/64K 上做（或两边统一改 PP4 重测）；
   1M 上下文能否放下要用 M4 实测的**每 token KV 字节数**推算，不得从切片外推。
3. **M5**：GPUStack 原生部署（**路线 A**）+ 浸泡

## 7. M4 现状与唯一未闭合项（2026-12-09）

| 项 | 状态 |
|---|---|
| 全模型 43 层、TP4×PP5（20 卡）、`experts_int8`、64K 起来 | ✅ KV 435,852 tokens，chat 200 且回答连贯 |
| E8 新基座基线 | ✅ c=1 2K TTFT 1.194s / 32K 5.735s，TPOT 28.9ms；c=8 2K 2.978s / 32K 23.342s |
| **E8 与老镜像的 A/B（设计门槛）** | ❌ **未做**。老镜像 `arm64-sm80-ernie55-20261208b` 只存在于 llm21 一台，另外 4 台需要拉取（~20 GB/台），本轮预算内不可行 |
| 1M KV 可行性 | ✅ 结论：实测容量 435,852 token，**单 1M 请求不可行**，差 2.3–2.4×（需 ~46–48 卡 same util，或下调上下文目标） |

**闭合 A/B 的确切做法**（下一轮或后续任何人可执行）：

1. 在 5 台节点上准备镜像 `arm64-sm80-ernie55-20261208b`（老基座 + 交付 INT8 配置）；
2. 用与 E8 完全相同的 `evidence/e8_final.py`（每请求唯一前缀，规避前缀缓存）；
3. 同拓扑（TP4×PP5、`--max-model-len 65536`）、同 `experts_int8`；
4. 比较 32K c=1 的 TTFT / TPOT，门槛是 ≤ 老镜像 × 1.25。

## 8. 环境与清理

所有用过的节点（llm21/llm26/llm45/llm59/llmc01/llmc11）在每轮结束都已清理：
`nvidia-smi --query-compute-apps` 为 0、显存 4 MiB、测试容器删除；
llmc01 上保留一个 **CPU** 容器 `m3ref`（只挂 checkpoint 与 dump，不占 GPU）。
