# M2 关闭验证：2 节点 TP4×PP2 + experts_int8（2026-12-08）

## 环境

| 项 | 值 |
|---|---|
| 镜像 | `arm64-sm80-dsv41-rc5-20261207-0ba926a0` |
| 节点/容器 | llm21(head, 10.0.0.229) + llm26(follower, 10.0.0.218)，各 4×A100-40G，`--network host` |
| 拓扑 | TP4 × PP2，8 层切片，`--quantization experts_int8`，block 256，`--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 7`，max-model-len 4096 |
| compat sha256(前16) | `62bc76415d3d5173` |
| kernel sha256(前16) | `ae34fb617a94a874` |
| impl sha256(前16) | `e3b5367499b2d5a3` |
| 原始日志 | llm21:`m2x:/tmp/mp2int8_0.log`、llm26:`m2x:/tmp/mp2int8_1.log` |

## 结果

```
[head PP0]   load: ckpt_tensors=11050 expert_entries=1536 uncovered=0 truncated=0
             padded_sinks=0 expert_missing=0 expert_conflict=0
[follower PP1] 同上
[follower PP1] dsa layer ok: ... sinks_is_attn_sink=True sink_id=281465668996224
               attn_sink_id=281465668996224 equal=True
[follower PP1] dsa sink ok: numel=16 fp32 finite ptr=281462698808320 == attn_sink 281462698808320
               （这条来自 process_weights_after_loading 之后的二次校验）
[head] Application startup complete / GPU KV cache size: 173,863 tokens
```

四项一次过：PP2 的 sink 身份、严格加载（`experts_int8` 路径）、block_size 守卫（已安装且未触发）、
载权重后的 sink 二次校验。

## 根因（修正此前的说法）

**此前观测到的 `impl.sinks is None` 不是"impl 被重建"，而是 llm26 上跑的是未打补丁的 vLLM。**
证据：同一时刻两台节点上被导入的文件哈希不同——

```
llm21 kernel=ae34fb617a94… impl=e3b5367499b2…   ← 打补丁版
llm26 kernel=bdbbef826fee… impl=eaddd0a24587…   ← 与上游提交 0ba926a0 逐字节相同（未打补丁）
```

未打补丁的 `TritonMLASparseImpl.__init__` 只是把 `sinks` 吞进 `**kwargs`，从不设置 `self.sinks`，
于是 PP1 上的 DSA 层 sink 被静默丢弃。断言 `impl.sinks is attn_sink` 正是抓到了它 ——
**这也意味着 M0-6 那次 2 节点"通过"实际上 PP1 的 sink 没有生效**，那份证据已作废（REPORT 已标注）。

教训：`install_slice.sh` 之前对缺失的 payload 静默放过（`docker cp … 2>/dev/null`），
现已改为**安装后逐个比对 sha256**，不一致即失败。

## 严格加载的最终形态

- **不再有任何"白名单"**：`ffn.gate.weight`、`hc_*_scale` 已从白名单删除，实测均为完整写入
  （`truncated=0`），与评审判断一致；
- 唯一例外是 HCA `attn_sink` 的 kernel padding 尾：按层类型（`compress_ratios[i] > 0`）判断，
  尾部填 `-inf`（插件 `_padded_sinks` 在同语义下使用的无操作 sink），本次 `padded_sinks=0`
  说明该 TP 配置下 HCA sink 也被完整写入；
- DSA 的 sink 不享受任何例外：NaN 残留即判 truncated；
- 专家完整性由 NaN 行块覆盖推导（丢一个 `(expert_id, shard_id)` 会让该行块保持 NaN），
  因此不需要按元素计数（TP 下本来也测不出来）；CPU 负对照 `ernie_ref/test_strict_load.py` 4/4，
  其中一条正是"丢掉一个专家的 w3"。

## 尚未完成

- `enable_jit_warmup=false` 的必要性分析（OOM 时的 `torch.cuda.memory_summary()`）——
  不卡 M3，卡 M4。
