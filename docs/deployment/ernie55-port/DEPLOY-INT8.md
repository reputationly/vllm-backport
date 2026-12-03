# ERNIE-5.5-Flash-Preview 在 A100(40G) 上的部署手册（INT8 方案）

> 这是**已验证可用**的唯一 A100 部署方案。所有数字来自 2026-12-01 实测。
> 完整踩坑过程见 [`../../ernie55-a100-port-retrospective.md`](../../ernie55-a100-port-retrospective.md)。

## 1. 结论速览

| 项 | 值 |
|---|---|
| 权重 | `ERNIE-5.5-Flash-Preview-BF16`（ModelScope，558 GiB）|
| 量化 | `--quantization experts_int8`（**在线**量化 routed experts，其余 BF16）|
| 节点 | **4 台 × 4×A100-PCIE-40G = 16 卡**，TP4 × PP4 |
| 投机解码 | **DSpark（3 drafts）已跑通** |
| KV | `--kv-cache-dtype fp8` → **2,389,241 tokens**（1M 上下文并发 2.28×）|
| 正确率 | 22 题客观集 **18/22** |
| 性能 | 512K 冷 prefill 7.5K tok/s / decode 51.6；1M 冷 prefill 7.3K / decode 48.9 |

**不建议**：官方 FP8（A100 上 NaN）、官方 MXFP4（A100 输出垃圾）、自研 W4（端到端退化）。

## 2. 必需的前置补丁

插件与 fork 的版本存在错配，以下补丁**缺一不可**（脚本都在本目录）：

| 补丁 | 作用 | 目标文件 |
|---|---|---|
| `patch_mapper.py` | 补 DSA 层 norm 改名（`q_a_layernorm→attn.q_norm`），否则 `weights were not initialized` | 插件 `nvidia/model.py` |
| `patch_loader.py` | 加载器遇到模型未定义的张量时跳过，而不是 `KeyError: ….base_layer.bias` | 插件 `nvidia/model.py` |
| `patch_renderer.py` | 补 `_render_with_timeout`（vllm 0.32 有、本 fork 无），否则 chat 端点 500 | 插件 `renderer.py` |
| `patch_parser.py` | 去掉 `ParserEngineConfig(wait_for_reasoning=…)` 未知参数 | 插件 `parser.py` |
| `patch_aux_pp.py` | `Ernie5_5Model.supports_aux_hidden_states_over_pp = True`，否则 DSpark 被 PP 守卫拒绝 | 插件 `nvidia/model.py` |
| `patch_dspark_npredict.py` | `n_predict=0`（DSpark-only checkpoint）时的除零 | fork `vllm/config/speculative.py` |
| `mend_dist.sh` | 手工补 `vllm_ernie` 的 dist-info（entry point 生效）| — |

> ⚠️ **不要用新版插件**（12-01 main）：其融合内核在 sm80 上触发 Triton IMA，连不带 DSpark 都起不来。
> 使用 11-16 前后的版本 + 上述补丁。

## 3. 部署步骤

```bash
# 1) 每台节点建容器（带 NCCL/RoCE env；不要设 PYTHONPATH）
ROLE=head   NODE_IP=<head_ip>   bash mknode3.sh
ROLE=worker NODE_IP=<worker_ip> bash mknode3.sh

# 2) 每台：装插件 + ernie_compat + dist-info + 架构注册
docker exec <c> bash -c 'cd /tmp && tar xzf vllm_ernie_pkg.tgz -C /usr/local/lib/python3.12/dist-packages'
docker exec <c> bash -c 'cd /tmp && uv pip install --system --no-deps ./ernie_compat_pkg'
docker exec <c> bash /tmp/mend_dist.sh
docker exec <c> python3 /tmp/regpatch.py
# 3) 每台：4 个插件补丁 + fork 补丁
for p in patch_mapper patch_loader patch_renderer patch_parser patch_aux_pp; do
  docker exec <c> python3 /tmp/$p.py
done
docker exec <c> python3 /tmp/patch_dspark_npredict.py

# 4) ray（必须 v2 执行器；端口避开 ray 占用的 10002–19999）
docker exec <head>   bash -c 'ray start --head --port=6720 --num-gpus 4'
docker exec <worker> bash -c 'ray start --address=<head_ip>:6720 --num-gpus 4 --node-ip-address=<worker_ip>'

# 5) 起服务
VLLM_KV_CACHE_LAYOUT=BLNHC VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1 RAY_ADDRESS=<head_ip>:6720 \
python3 -m vllm.entrypoints.openai.api_server \
  --model /models/Models/ERNIE-5.5-Flash-Preview-BF16 \
  --served-model-name ernie55 \
  --quantization experts_int8 \
  --trust-remote-code --reasoning-parser ernie5 --tool-call-parser ernie5 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":3,"draft_sample_method":"probabilistic"}' \
  --distributed-executor-backend ray \
  --tensor-parallel-size 4 --pipeline-parallel-size 4 \
  --max-model-len 1048576 --max-num-batched-tokens 4096 --max-num-seqs 16 \
  --max-num-queued-tokens 1000000 --max-num-queued-reqs 32 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":32}' \
  --block-size 256 --kv-cache-dtype fp8 --long-prefill-token-threshold 8192 \
  --gpu-memory-utilization 0.86 --port 19500
```

## 4. 关键参数说明（都踩过坑）

| 参数 | 为什么必须是这个值 |
|---|---|
| `--block-size 256` | 稀疏 MLA 只支持 256；写 128 会 `No common block size` |
| `--max-num-batched-tokens 4096` | 432 GiB 权重下 8192 会在 750K 请求的 prefill 阶段 OOM；4096 才能留出 2.39M KV |
| `--gpu-memory-utilization 0.86` | 0.88/0.90 会在 all-reduce 阶段 OOM |
| `VLLM_KV_CACHE_LAYOUT=BLNHC` | 否则 `page size is not divisible` |
| `VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1` | v1 执行器跨节点不通（`'0' is not in list`）|
| `--compilation-config FULL_DECODE_ONLY` | 并发吞吐 +39%（151→211 tok/s）|
| `--speculative-config dspark(3)` | 单流 decode 25→53 tok/s；需 `patch_aux_pp` |

## 5. 验收基线（回归用）

| 检查 | 期望 |
|---|---|
| `startup` | 1 |
| `GPU KV cache size` | ≈ 2,389,241 tokens |
| 后端日志 | `Using 'MARLIN' Wna16 MoE backend`（INT8 为 `TRITON Int8 MoE backend`）|
| `13*17` | `221` |
| 22 题客观集 | ≥18 |
| 512K 冷 TTFT | ≈ 70 s |

## 6. 已知限制

- **没有视觉能力**（纯文本 MoE，config 无 vision 字段）。
- 长上下文 **prefill 比同级模型慢约 10%**（权重是 m3.1 的近 2 倍 + INT8 反量化开销），decode 更快。
- 思考模式可能耗尽 `max_tokens` 导致空答 → 客户端设 `max_tokens ≥ 2048` 或 `enable_thinking=false`。

## 7. 交付验收记录（2026-12-01 实测）

节点：gpu49(head) + gpu48 + gpu55 + gpu46，16 卡，ray 端口 6760，服务端口 19600。

```
startup=1
GPU KV cache size: 2,389,241 tokens（1M 上下文并发 2.28×）
Using TRITON Int8 MoE backend
http=200
```

冒烟 4/4：

| 问题 | 输出 |
|---|---|
| `13 * 17` | `221` ✅ |
| `2+2` | `4` ✅ |
| 中国的首都 | `北京` ✅ |
| Capital of Japan | `Tokyo.` ✅ |

22 题客观集历史成绩：**18/22**（见复盘 §15）。
