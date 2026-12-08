# M2 返工：sink 注入与严格加载（2026-12-08）

## 环境（可复现的最小记录）

| 项 | 值 |
|---|---|
| 镜像 | `swr.cn-central-221.ovaijisuan.org/reputationly/vllm-backport:arm64-sm80-dsv41-rc5-20261207-0ba926a0` |
| 容器 | llm21 `m2dbg`，`--network host`，4×A100-40G |
| compat | `ernie_compat/rc5_native.py`，sha256 = `bc5fa65533e7d60dc2d9a6e5882b74eee619ded5e599a69f5ad8fcb14684d4c2` |
| 原始日志 | llm21:`m2dbg:/tmp/final_check.log`（本次），`/tmp/dbg_serve.log`、`/tmp/dbg2_serve.log`（诊断期）|
| 启动参数 | TP4 PP1，`--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 7`，block 256，util 0.85，`enable_jit_warmup=false` |

## 1. sink：没有"被替换"，注入代码已删除

诊断办法：在 impl 的 `__init__` 与层构造结束时各打印一次 `id(impl)`，并打印
`'sinks' in impl.__dict__`、`getattr(impl,'sinks') is self.attn_sink`。

结果（同一进程内两次采样，均为 TP rank 各自一份）：

```
[ernie-compat] impl id=281463166334832 created sinks=16 dtype=torch.float32 in_dict=True
[ernie-compat] impl at layer end id=281463166334832 type=Ernie5_5TritonMLASparseImpl sinks=tensor
[ernie-compat] dsa layer ok: ... sinks=16 sinks_is_attn_sink=True
```

- `id` 完全一致 → **没有第二个 impl**， 只构造一次这一点成立。
- `sinks_is_attn_sink=True` → impl 收到的就是本层的 `attn_sink`。
- 因此 **"构造后再注入" 的代码已整体删除**，断言改为 `impl.sinks is self.attn_sink`（不进则 fail）。
- 之前那次 `sinks=None / attrs=False` 的观测无法用当前代码复现；当时部署的是较早一版 compat
  （那一版同时含注入逻辑），**这一条仍待用 2 节点 PP2 复核**，未复核前不算关闭。

## 2. 严格加载：双向覆盖

```
[ernie-compat] load: ckpt_tensors=11050 params=125 uncovered=0 truncated=0
[ernie-compat] load per-layer ckpt tensors: layer0=30 layer1=1573 ... layer7=1574 top=8
[ernie-compat] dsa sink ok: numel=16 fp32 finite ptr=...504 == attn_sink ...504
GPU KV cache size: 37,259 tokens / Application startup complete.
```

覆盖方式（两个方向都查）：

| 方向 | 手段 | 能抓到的失败 |
|---|---|---|
| checkpoint → 参数 | 统计迭代器给出的张量数（11050，与 index 一致）+ 逐层计数 | checkpoint 张量被静默丢弃（老审计的 `indexer.*`）|
| 参数 → checkpoint | 浮点参数 NaN 毒化；整型（int8 专家）用 `weight_loader` 元素计数 | 无来源、截断（`wo_b`/`o_gate`），M4 的 `experts_int8` 也能覆盖 |

白名单（只允许部分写入，且**限 HCA 层**）：`attn_sink`（HCA 的 padding 尾）、`hc_*_scale`（分片）、
`ffn.gate.weight`（插件用直接 `copy_` 按 EP 行写，绕过 `weight_loader`）。
白名单参数的 NaN 在检查后**用载前备份恢复**，不留 NaN 在线。

修复过程中自己踩的坑（记录在此以免复发）：
1. 一开始给**所有**浮点参数做 `clone()` 备份 → 每卡多一份模型，直接 OOM；
   改为只备份白名单参数。
2. 判定按"是否在 backups 里"分 float/int 分支 → 非白名单的 float 参数掉进 int 分支，
   把 7 个 HCA `attn_sink` 误报成 uncovered；改为按 `param.is_floating_point()` 分支。

## 3. `enable_jit_warmup=false` 还不能去掉

按要求去掉该开关重测：util 0.85 / 0.80 / 0.70 三次都在**载权重阶段**报
`torch.OutOfMemoryError: Tried to allocate 1024.00 MiB`（此时 GPU 仅剩 ~202 MiB），
而带上开关即正常。结论：**在这台机器的 BF16 8 层切片上，JIT warmup 需要超出 40G 卡的余量**；
E8 之前必须在 M4 的生产拓扑上重测"去掉开关"的可行性，不能直接把切片结论外推。

## 4. mHC 根因说明（M3 负责证数值）

bring-up 日志里对同一个断言给过两种解释（warmup 造输入形状 / 插件传错 `hc_mult`），
实测结论是**同一件事**：插件自带的 mHC 副本在 broadcast 变体里把 `hc_mult` 传成 4，
而 fork 传 `hc_mult=1`（broadcast GEMM 的 K 就是 hidden_size）；warmup 用 compile_key 生成
dummy 输入时也会撞到同一条断言。换成 fork 实现后该断言消失、warmup 能跑通（见 §3 的 OOM 是内存问题，
不是断言）。**数值等价性未验证，归 M3。**
