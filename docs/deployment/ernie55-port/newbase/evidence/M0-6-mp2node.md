# M0-6 通过：2 节点 mp 冒烟（2026-12-08）

拓扑：llm21（head，10.0.0.229）+ llm26（follower，10.0.0.218），各 4×A100-40G，
TP4 × PP2，8 层切片，`--distributed-executor-backend mp --nnodes 2`，入口 **`vllm serve`**，
follower 带 `--headless`，容器使用 `--network host`。

## 结果

```
[follower] Launching vLLM (v0.1.dev2+gef11f93f6.d20261202) headless multiproc executor,
           with head node address 10.0.0.229:40200 for torch.distributed process group.   ← 判据命中
[head]     PP transport: NCCL (PP copy engines are not usable: no IMEX channel for FABRIC handles)
[head]     GPU KV cache size: 162,629 tokens  (max_model_len 4096 → 并发 39.70×)
[head]     Application startup complete.
[head]     chat 200 + 正常返回
[follower] [ernie-compat] dsa layer ok: impl=Ernie5_5TritonMLASparseImpl heads=16 head=576
           latent=auto sinks=16 attrs=True      ← DSA 层在 PP1，sink 已注入
```

## 三个被这条路径暴露出来的真问题

1. **容器必须 `--network host`**：bridge 网络下 `--host <节点IP>` 绑不住，
   报 `OSError: [Errno 99] Cannot assign requested address`（API server socket）。
2. **`MLAAttention` 会在 `__init__` 里重建 impl**，重建的实例拿不到我们传的 `sinks`
   → 层构造结束后 `impl.sinks is None`。**这会让 ERNIE 的 attention sink 在所有 DSA 层上
   静默失效**（输出依然"能跑"，只是数值错）。compat 现在在层构造末尾重新注入
   `impl.sinks = self.attn_sink`，并把"sinks 非空"加回断言。
   这条正是设计里"构造后断言实际对象"的价值所在。
3. `MP` 入口：`openai/api_server.py` 在两个基座上都不处理 `--headless`（`grep -c` = 0），
   `run_headless` 只在 `cli/serve.py`。之前那次 `collective_rpc should not be called on
   follower node` 就是用错入口导致的，与基座无关 —— **评审意见正确**。

## KV 容量对照

| 拓扑 | KV token |
|---|---|
| 单节点 TP4 PP1 | 37,308 |
| 2 节点 TP4 **PP2** | 162,629（PP 让每卡只需放一半层，KV 池变大）|

（两者都是 8 层切片、4096 上下文、util 0.85；全模型 1M 容量留给 M4）
