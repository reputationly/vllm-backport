# M2 严格加载：进展与结论（2026-12-08，未完成）

## 已做

`rc5_native._patch_strict_load()` 用**包装**（不替换）插件自己的 `Ernie5_5ForCausalLM.load_weights`
的方式，记录 checkpoint 端被拉取的张量名，并与插件返回的 `loaded` 集合比较，
按层打印计数，当前为**诊断**而非门槛：

```
[ernie-compat] load: pulled=11050 loaded=249 unconsumed=11047
[ernie-compat] load: namespaces differ (checkpoint vs model),
               e.g. pulled='lm_head.weight' loaded_sample='lm_head.multimax_ranges'
[ernie-compat] load per-layer: top=11050
```

## 发现（下一轮要修）

1. **两个命名空间不可直接比较**：`pulled` 是 checkpoint 名（`model.layers.7.self_attn.core_attention.*`），
   `loaded` 是模型名且**包含派生/缓冲名**（`lm_head.multimax_ranges`），并非 1:1。
   要得到真正的守恒等式，需要把 `ernie5_5_mapper` + expert_mapping 都折进去，生成
   "checkpoint 名 → 期望模型名（可能 1:N）"的映射表，再与 `named_parameters()` 求差集。
2. 插件的 loader 本身对"找不到 param"已经是**硬失败**（之前的 `indexer.k_norm` KeyError 就是它抛的），
   真正的静默失效模式是**形状截断**（`param.data[:n].copy_()`）：老审计里 `wo_b`/`o_gate`
   被截断就是这么来的。所以严格加载的核心断言应该是**形状守恒**，而不只是名字守恒。
3. 目前诊断不阻塞启动：同一次启动 `Application startup complete` 正常（KV 37,308 tokens）。

## 下一轮计划

- 生成 `checkpoint → 模型名（含 1:N 展开）` 期望表（脚本，放在 `ernie55-port/newbase/ernie_ref/`），
  与 `named_parameters()` 求差集：`missing`（权重没加载）与 `extra`（参数没来源）
- 形状守恒断言：对每个 (ckpt, tensor) 记录 `numel`，与目标 param 的 `numel` 比较，
  允许 TP 分片，其他不一致即 fail
- 门槛：`missing = extra = shape_mismatch = 0`，且逐层计数与期望表完全一致
