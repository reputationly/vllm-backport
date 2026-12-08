# M4-a：全模型 20 卡起来（2026-12-09）

## 配置

| 项 | 值 |
|---|---|
| 模型 | `/root/Models/ERNIE-5.5-Flash-Preview-BF16`（全部 43 层，558 GiB）|
| 量化 | **`--quantization experts_int8`**（BF16 checkpoint 在线量化）|
| 拓扑 | **TP4 × PP5 = 20 卡**，5 台节点：llm21/llm26/llm45/llm59/llmc01，`mp` 后端，`vllm serve` + follower `--headless` |
| KV | `--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 7 14 21 28 35 42`（DSA 层 latent 走 bf16）|
| 其它 | `--max-model-len 65536 --block-size 256 --gpu-memory-utilization 0.85` |
| 镜像 | `arm64-sm80-dsv41-rc5-20261207-0ba926a0` |
| compat | `rc5_native.py`（与本仓库一致，安装脚本逐个 sha256 校验）|

## 结果

```
PP transport: NCCL
Available KV cache memory: 19.46 GiB (PP0 worker)
GPU KV cache size: 435,852 tokens   (max_model_len 65536 → 并发 6.65×)
Application startup complete.
chat 冒烟：200 OK，中文回答连贯（全模型，输出本身有意义）
```

**全模型 43 层、20 卡、INT8 专家、64K 上下文已经跑起来了** —— 这是 M4 的主要门槛。

## 三个卡了机时的问题（都已定位/修复）

1. **`--kv-cache-dtype-skip-layers` 是 `nargs='+'`（空格分隔），不是逗号**：
   写成 `7,14,21,28,35,42` 会被当成**一个字符串**，一个层都匹配不上，于是 DSA 层 latent 仍是 fp8，
   被我们自己的断言抓住：`ERNIE DSA binding check failed: ['latent dtype bf16']`。
   这条断言的价值在这里又体现了一次（配错就等于 sink/bf16 latent 全失效）。
2. **mp 多机的启动顺序**：必须先起 head 并让它在 601 s 内等到所有 client。
   先起 head 再隔 10 分钟起 follower → gloo 失败；先起 follower 再起 head → follower 先超时退出
   （`DistStoreError: 4/20 clients joined`）。**正确做法是 5 个 rank 在几秒内一起起**。
3. **JIT warmup 期很长**（本配置约 10 分钟）——不影响正确性，但 E8 测量要等它结束。

## 下一步（M4-b）

- E8 性能门槛：2K/32K/128K 输入，c=1/c=8，与老基线 `serve_int8_pp5.sh`（TP4×PP5、64K）同拓扑对比，
  门槛含「32K TTFT ≤ 老镜像 × 1.25」；
- **1M KV 可行性**：用本配置实测的每 token KV 字节数推算，不能从切片外推。
  当前 64K 下 435,852 token 是实测值，1M 需要 ~2.3× 的 KV 预算。
