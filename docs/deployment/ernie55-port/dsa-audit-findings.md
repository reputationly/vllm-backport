# A100 上 ERNIE 的 DSA 层审计结论（2026-12-08）

> 结论先行：**A100 部署下，6 个 DSA 层（第 7/14/21/28/35/42 层）的注意力核心投影从未被正确加载**。
> 不是"少了个 indexer"，而是这三块权重**根本没有来源**（保持未初始化），另两块被**静默截断**。
> 现网 INT8 那套配置属于"能跑但注意力结构性损坏"，短问答可用，长距离检索不可信。

## 1. 事实链

### 1.1 checkpoint 里两类层的结构本来就不同

用 `audit_dsa_weights.py` 只读 safetensors 文件头（真实权重，无 GPU）：

| | HCA 层（第 6 层，ratio=128）| DSA 层（第 7 层，ratio=-2）|
|---|---|---|
| q 下投影 | `linear_q_down_proj [1024,4096]` | `q_a_proj [1024,4096]` |
| kv 投影 | `linear_kv_proj [512,4096]` | `kv_a_proj_with_mqa [576,4096]` + `kv_b_proj [28672,512]` |
| q 上投影 | `linear_q_up_proj [32768,1024]` | `q_b_proj [16384,1024]` |
| o 分组 | `linear_o_group_proj [8192,4096]` | （无）|
| o_proj | `o_proj [4096,8192]` | `o_proj [4096,16384]` |
| gate | `gate_proj [8192,1024]` | `gate_proj [16384,1024]` |
| indexer | （无）| `indexer.{k_norm,wq_b,wk,weights_proj}` + `softmax_offset` |

⇒ DSA 层是**插件原生 MLA 结构**（head 256/256），HCA 层才是 DSV4 结构。

### 1.2 我们的 A100 适配把 DSA 层也换成了 HCA 那一套类

`rc5_compat.py`：

```python
M.Ernie5_5DSAAttention = Ernie5_5DSA_Ampere      # 用 HCA-Ampere 类顶替插件原生 DSA 类
```

运行时确认（`verify_dsa.py`，实机）：

```
M.Ernie5_5DSAAttention = <Ernie5_5DSA_Ampere>
第 7 层实际参数：attn_sink(64) fused_wqa_wkv(1536,4096) q_norm(1024) wq_b(32768,1024)
                kv_norm(512) wo_a(8192,4096) wo_b(4096,8192) o_gate(8192,1024) vha.U/V(64,16)
```

### 1.3 逐张量判定（第 7 层，对照插件 mapper 表）

| 结局 | checkpoint 张量 | 去向 |
|---|---|---|
| **未初始化（无来源）** | — | `fused_wqa_wkv (1536,4096)`、`wq_b (32768,1024)`、`wo_a (8192,4096)` |
| **静默截断** | `o_proj [4096,16384]` → `wo_b (4096,8192)`；`gate_proj [16384,1024]` → `o_gate (8192,1024)` | 只吃了前面一段（TP weight_loader 只按目标分片切片）|
| **正常加载** | `q_a_layernorm`→`q_norm`、`kv_a_layernorm`→`kv_norm`、`softmax_offset`→`attn_sink`、`vha_postmix_U/V` | ✅ |
| **整块丢弃** | `q_a_proj`、`q_b_proj`、`kv_a_proj_with_mqa`、`kv_b_proj`、**全部 `indexer.*`（5 个）** | patch_loader 跳过 |

复现：

```bash
# 结结构对照（读文件头，秒级）
python3 audit_dsa_weights.py /root/Models/ERNIE-5.5-Flash-Preview-BF16 6 7
# 运行时逐张量判定（需 1 张卡建模块，不需要权重）
python3 verify_dsa.py
```

## 2. 为什么一直没被发现

| 机制 | 说明 |
|---|---|
| `--quantization experts_int8` | 加载器只在不量化时才做"参数是否都加载"的严格检查；INT8 下关掉了 |
| `patch_loader` | 名字对不上的 checkpoint 张量被**跳过**而不是报错 |
| `o_proj→wo_b`、`gate_proj→o_gate` 名字命中 | 这两个名字能对上，于是"看起来加载了"，但**形状差一倍**，被静默截断 |
| 残差 + 37 个正常层 | 6 层注意力输出噪声，模型仍能答 `13*17=221`、仍能把 22 题做到 16–19 分 |
| 测试全是 A100 对 A100 | 结构性错误两边都有，量化对拍比不出来 |
| 22 题太短 | 短题不触发 DSA 的长距离检索 |

## 3. 影响评估

| 能力 | 影响 |
|---|---|
| 短问答 / 常识 / 代码片段 | 影响小（残差 + HCA 层兜底）|
| **长文档问答、跨段落引用、长代码理解** | **显著受损**：6 层里没有 indexer，只能看最近 128 token + sink |
| 1M 上下文的"全局检索" | 名义上还在（37 个 HCA 层有 128× 压缩通道），但那 6 层本该提供的精细检索完全缺失 |

## 4. 修复路径与成本

| 方案 | 内容 | 成本 | 备注 |
|---|---|---|---|
| **A. 在 A100 上实现 DSA** | 恢复插件原生 DSA 类（结构匹配 checkpoint）+ 在 sm80 实现 indexer top-k 选择（2048）与 **sink-capable sparse MLA** 内核 | **大**（当初正是因为 sm80 没这些内核才绕开）；需要 Triton/CUDA 级实现 + 数值对拍 | 这是唯一"恢复原能力"的路 |
| **B. 换硬件** | 在 H100/H800（或官方支持卡）上用**官方插件 + 官方权重** | 中（部署成本）| 立刻可用且是原设计 |
| **C. 明确阉割版** | A100 上继续跑，但**定义为短上下文模型**，长文任务走官方 API 或 H100 集群 | 小 | 需要产品侧知情并同意 |
| **D. FP8** | ❌ **不解决问题** | — | DSA 是结构缺失，与权重精度无关；且官方 FP8 在 A100 上直接 NaN（ue8m0 + 无 DeepGEMM）|

## 5. 对既有结论的更正

- ✅ 仍然成立：INT8(W8A8) 相对 BF16 **没有量化损失**（PPL −0.97%），这是同结构内对比。
- ❌ 需要更正：**"18–19/22、能正常对话"不代表模型完好**。它只说明 6 层损坏被残差掩盖。
- ❌ 需要更正：之前认为"DSA 只是少了 indexer，退化成滑窗"——实际是**注意力核心投影未初始化**，比退化严重。
- 因此：**现网 A100 版 ERNIE 只应作为"短上下文可用"的降级方案**，不能宣称等价于官方实现。
