# ERNIE-5.5 上 GPUStack 的配置解剖与落地计划（2026-12-07）

## 1. 镜像差异：现网 vs 我们验证用的

| | **现网（4 个模型全用它）** | **我们 dev 验证用的** |
|---|---|---|
| 名字 | `swr.cn-central-221.ovaijisuan.com/reputationly/vllm-backport:arm64-sm80-dsv41-rc5-20261207-0ba926a0` | `crpi-xzr81d0490mc3794...:arm64-sm80-20261021-1441-b5558c8f` |
| digest | `sha256:61c18c52…` | — |
| **vllm 版本** | **`0.1.dev2+gef11f93f6.d20261202`** | `0.1.dev21302+g4775a768e.d20260912` |
| fork base | `fork-tip-d23f1e12bd`（12-02 新基线） | 10-21 的老基线 |
| 大小 | 9.80 GB | 35.7 GB（未压缩） |
| 差距 | **约 7 周的 fork 演进**：sm80 修复（DSA 融合核 <SM89、sm8x fp8 KV、dsv41 SM80 fixes）、**DSpark+PP 官方支持**、spec decode 优先 FLASHINFER、新 vllm 基座（多 5000+ 提交） | 老 API，插件正好匹配 |

**结论：两者不是同一代代码。** 我们的插件补丁是针对老 API 调的；在新镜像上直接装插件会崩：

```
AttributeError: 'Ernie5_5Config' object has no attribute 'layer_types'
```

（新 vllm 的 hybrid-MLA 路径需要 HF config 提供 `layer_types`，插件没定义。）

## 2. GPUStack 现网模型配置解剖（4 个模型实测）

### 2.1 共性约定（所有模型都遵守）

| 类别 | 约定 |
|---|---|
| **执行器** | `--distributed-executor-backend mp` + `--nnodes N --node-rank i --master-addr <head_ip> --master-port <port> --headless`（**torch 多进程，不是 ray**）|
| **地址** | `--host <本节点内网IP> --port 400xx`（GPUStack 按副本分配端口）|
| **权重路径** | `/root/Models/<ModelName>`（GPUStack 下载目录）|
| **KV 复用** | `--kv-transfer-config {"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"save_decode_cache":true,"cache_prefix":<name>,"lookup_timeout_s":15},"kv_load_failure_policy":"recompute"}` |
| **图** | `--compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY", "max_cudagraph_capture_size":32}`（dsv41 用更细的 `decoder_replay_cudagraph_capture_sizes`）|
| **观感/运维** | `--disable-access-log-for-endpoints /metrics`、`--enable-prompt-tokens-details`、`--enable-log-requests` |
| **通信** | `--disable-custom-all-reduce`、`--distributed-timeout-seconds=3600`、`--cpu-distributed-timeout-seconds=3600` |
| **env** | `NCCL_ALGO=Ring`、`NCCL_CROSS_NIC=0`、`NCCL_IB_TIMEOUT=22`、`NCCL_IB_GID_INDEX=3`、`NCCL_SOCKET_IFNAME=GLOO_SOCKET_IFNAME=TP_SOCKET_IFNAME=enp131s0f0`、`TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600`、`VLLM_USE_BREAKABLE_CUDAGRAPH=0`、`OMP_NUM_THREADS=8`、`VLLM_HOST_IP=<本节点IP>`、`VLLM_CACHE_ROOT=/var/lib/gpustack/cache/vllm`、`SAFETENSORS_FAST_GPU=1`、`RUNAI_STREAMER_*`（权重流式加载）|
| **容器** | `--network container:<pause容器>`、`shm=32GB`、`ipc=container:`、挂载 `/root/Models`、`/var/lib/gpustack`、`/root/.cache/huggingface` |

### 2.2 四个模型的差异参数（逐项含义）

| 参数 | m3.1-flash | DSV4.1-flash | Qwen3.8-Flash(W4A16) | Qwen4-35B(FP8) | 作用 |
|---|---|---|---|---|---|
| TP × PP | 4×4 (16) | 8×3 (24) | 2×4 (8) | 4×1 (4) | 张量/流水并行切分 |
| `--max-model-len` | 1M | 1M | 1M | 1M | 上下文上限 |
| `--block-size` | 128 | 128 | 256 | 256 | KV 页大小 |
| `--kv-cache-dtype` | fp8 | **nvfp4_ds_mla** | （默认）| fp8 | KV 量化格式 |
| `--gpu-memory-utilization` | 0.90 | 0.90 | 0.88 | 0.92 | 显存占用比例 |
| `--max-num-seqs` | 16 | 16 | 16 | 8 | 并发序列上限 |
| `--max-num-batched-tokens` | 8192 | 4096 | 8192 | 8192 | 单步 token 上限（prefill 粒度）|
| `--max-num-queued-tokens/-reqs` | 1M / 32 | — | 1.75M / 48 | 1.1M / 12 | 排队上限（保护调度）|
| `--moe-backend` | marlin | — | — | marlin | MoE 内核选择 |
| `--enable-expert-parallel` | — | — | ✅ | ✅ | 专家并行（EP）|
| `--speculative-config` | — | **dspark(5)** | mtp | **mtp(3)** | 投机解码 |
| `--long-prefill-token-threshold` | — | 2048 | — | — | 长 prompt 切块阈值 |
| `--swa-bounded-replay` | — | ✅ | — | — | 滑窗注意力的重放边界（DSV4 专有）|
| `--prefix-match-unit` | — | — | 16 | 16 | 前缀缓存匹配粒度 |
| `--enable-prefix-caching` | ✅ | — | ✅ | ✅ | 前缀缓存 |

## 3. ERNIE 部署到 GPUStack 的配置映射

| GPUStack/现网写法 | ERNIE 取值 | 说明 |
|---|---|---|
| `--distributed-executor-backend mp --nnodes 4 --node-rank i --master-addr/port --headless` | 同左 | **替换掉我们验证时的 ray**，改用 GPUStack 的 mp 多节点 |
| `--tensor-parallel-size / --pipeline-parallel-size` | **4 / 4** | 4 节点 16 卡（我们已验证的组合）|
| `--max-model-len` | 1048576 | 已验证 |
| `--block-size` | **256** | 稀疏 MLA 只支持 256（128 会报 `No common block size`）|
| `--kv-cache-dtype` | fp8 | 已验证 |
| `--gpu-memory-utilization` | **0.86** | 432 GiB 权重下 0.88/0.90 会 OOM |
| `--max-num-batched-tokens` | **4096** | 8192 时 750K 请求 prefill OOM |
| `--quantization` | **experts_int8** | 关键：唯一可用的 A100 量化方案 |
| `--speculative-config` | dspark(3) | 需插件 `patch_aux_pp` 才能在 PP>1 下用 |
| `--reasoning-parser/--tool-call-parser` | ernie5 / ernie5 | 插件提供 |
| `--moe-backend` | 不设 | INT8 自动走 TRITON Int8 |
| `--enable-expert-parallel` | 不设 | 未验证，先不开 |
| `--kv-transfer-config`（Mooncake）| 第一版**不启用** | 需要 Mooncake 段存储与配置，先跑通再接 |
| `--disable-custom-all-reduce` | ✅ | 与现网一致 |
| `--compilation-config` | `{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":32}` | 已验证有效（并发吞吐 +39%）|
| `--trust-remote-code` | ✅ | 需要 |

## 4. 缺口清单（按阻塞程度）

| # | 缺口 | 影响 | 解决 |
|---|---|---|---|
| 1 | **新镜像缺 ERNIE 插件** | GPUStack 直接 `vllm serve` 会 `Unrecognized model type ernie5_5_moe` | 构建镜像时把插件烧进去（+dist-info 让 entry point 生效）|
| 2 | **`layer_types` 属性缺失** | 新镜像上插件加载即崩 | 给 `Ernie5_5Config` 加计算属性（按 `compress_ratios` 推导每层 `"full_attention"/"dsa"`），或定位到底层消费点再补 |
| 3 | 插件补丁（mapper/loader/parser/renderer/aux_pp/npredict）| 权重不匹配/chat 500/除零 | 打进镜像 |
| 4 | ray → mp 后端差异 | 我们只在 ray 下验证过 | 用 mp + nnodes 复测（m3.1 用的就是这条路，理论上通）|
| 5 | Mooncake KV 未接 | 无跨副本 KV 复用（性能项，非功能项）| 第一期不做 |

## 5. 落地步骤（建议）

1. **先解 `layer_types`**：在现网镜像里最小复现，定位是 vllm 哪一行读它，再决定 shim 语义（约 1 小时）。
2. **构建 `ernie55` 镜像**：基于现网 `arm64-sm80-dsv41-rc5-20261207` + 插件 + 6 个补丁 + layer_types shim + dist-info，产出 `arm64-sm80-ernie55-20261208`。
3. **4 节点 mp 模式起服务**（llm21/llm26/llm45/llm46 之类的空闲机），验证：启动、chat 冒烟、22 题、KV 容量。
4. **注册到 GPUStack**：模型名 `ernie-5.5-flash`，副本 1，4 节点跨机，参数按 §3。
5. **验收后再考虑**：Mooncake KV、`--enable-expert-parallel`、chunk 8192 的显存调优。

## 附录 A：现网 4 个模型的完整命令行（实测，2026-12-07）

### A.1 minimax-m3.1-flash（llm01，TP4×PP4）

```
vllm serve /root/Models/MiniMax-M3.1-Flash
  --distributed-executor-backend mp --nnodes 4 --node-rank 1
  --master-addr 10.0.0.198 --master-port 40022 --headless
  --tensor-parallel-size=4 --pipeline-parallel-size=4
  --max-model-len=1048576 --block-size=128 --kv-cache-dtype=fp8
  --gpu-memory-utilization=0.90 --max-num-seqs=16 --max-num-batched-tokens=8192
  --max-num-queued-tokens=1000000 --max-num-queued-reqs=32
  --moe-backend=marlin --disable-custom-all-reduce --enable-prefix-caching
  --enable-auto-tool-choice --tool-call-parser=minimax_m3 --reasoning-parser=minimax_m3
  --distributed-timeout-seconds=3600 --cpu-distributed-timeout-seconds=3600
  --compilation-config={"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":32}
  --kv-transfer-config={"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both",
     "kv_connector_extra_config":{"save_decode_cache":true,"cache_prefix":"minimax-m31-20261206","lookup_timeout_s":15},
     "kv_load_failure_policy":"recompute"}
  --enable-log-requests --host 10.0.0.114 --port 40037 --served-model-name minimax-m3.1-flash
```

### A.2 deepseek-v4-1-flash（llm02，TP8×PP3）

```
vllm serve /root/Models/DeepSeek-V4.1-Flash-1017
  --distributed-executor-backend mp --nnodes … --node-rank … --headless
  --tensor-parallel-size=8 --pipeline-parallel-size=3
  --max-model-len=1048576 --max-num-batched-tokens=4096 --max-num-seqs=16
  --block-size=128 --kv-cache-dtype=nvfp4_ds_mla
  --tokenizer-mode=deepseek_v41 --reasoning-parser=deepseek_v41 --tool-call-parser=deepseek_v41
  --enable-auto-tool-choice --chat-template-content-format=openai --trust-remote-code
  --disable-custom-all-reduce --gpu-memory-utilization=0.90
  --compilation-config={"cudagraph_mode":"FULL_DECODE_ONLY","decoder_replay_cudagraph_capture_sizes":[1,2,4,8,16,32,64,128,256,512,1024,2048]}
  --speculative-config={"method":"dspark","num_speculative_tokens":5}
  --long-prefill-token-threshold=2048 --swa-bounded-replay
  --kv-transfer-config={MooncakeStoreConnector …}
```

### A.3 qwen3.8-flash-fp8（llm07，TP2×PP4，W4A16 AutoRound 权重）

```
vllm serve /root/Models/Qwen3.8-Flash-Next-W4A16-AutoRound
  --tensor-parallel-size=2 --pipeline-parallel-size=4 --max-model-len=1048576
  --gpu-memory-utilization=0.88 --block-size=256 --max-num-seqs=16
  --enable-expert-parallel --enable-prefix-caching --disable-custom-all-reduce
  --no-enable-flashinfer-autotune --prefix-match-unit=16
  --max-num-queued-tokens=1750000 --max-num-queued-reqs=48
  --max-num-batched-tokens=8192 --speculative-config=… --chat-template=…
  --kv-transfer-config={MooncakeStoreConnector …}
```

### A.4 qwen4-35b-a3b-fp8（llm14，TP4）

```
vllm serve /root/Models/Qwen4-35B-A3B-FP8-exp
  --tensor-parallel-size=4 --max-model-len=1048576 --kv-cache-dtype=fp8
  --gpu-memory-utilization=0.92 --block-size=256 --max-num-seqs=8
  --max-num-batched-tokens=8192 --max-num-queued-reqs=12 --max-num-queued-tokens=1100000
  --compilation-config={"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":32}
  --speculative-config={"method":"mtp","num_speculative_tokens":3}
  --enable-expert-parallel --enable-prefix-caching --prefix-match-unit=16
  --disable-custom-all-reduce --moe-backend=marlin
  --reasoning-parser=qwen3 --tool-call-parser=qwen3_xml --trust-remote-code --chat-template=…
  --kv-transfer-config={MooncakeStoreConnector …}
```

## 附录 B：容器环境变量（现网 m3.1 实测）

```
NCCL_ALGO=Ring            NCCL_TIMEOUT=3600        NCCL_CROSS_NIC=0
NCCL_IB_TIMEOUT=22        NCCL_IB_GID_INDEX=3
NCCL_SOCKET_IFNAME=enp131s0f0   GLOO_SOCKET_IFNAME=enp131s0f0   TP_SOCKET_IFNAME=enp131s0f0
TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600
VLLM_USE_BREAKABLE_CUDAGRAPH=0   VLLM_MAX_STOP_STRINGS=64   OMP_NUM_THREADS=8
VLLM_HOST_IP=10.0.0.114          VLLM_CACHE_ROOT=/var/lib/gpustack/cache/vllm
SAFETENSORS_FAST_GPU=1           RUNAI_STREAMER_MEMORY_LIMIT=0
MOONCAKE_CONFIG_PATH=/root/Models/_gpustack/mooncake-<model>.json
VLLM_MOONCAKE_LOAD_RECV_THREADS=8
```

挂载：`/root/Models`、`/root/.cache/huggingface`、`/var/lib/gpustack`、`/etc/localtime`；
网络 `container:<pause容器>`；`shm=32GiB`；`ipc=container:<pause>`。

## 6. 实施记录（2026-12-07 晚）

### 6.1 `layer_types` 根因（已解）

新 fork 的 `vllm/models/deepseek_v4/attention.py:282`：

```python
layer_type = config.layer_types[layer_id]
self.compress_ratio = max(1, config.compress_rates.get(layer_type, 0))
```

插件（11-24）没定义这两个字段 → Worker 初始化即 `AttributeError`。
**映射必须用 HF 白名单名字**（`huggingface_hub` 会校验，自定义名一律被拒）：

| ERNIE 层 | `compress_ratios` | `layer_types` | `compress_rates` |
|---|---|---|---|
| HCA（37 层）| 128 | `heavily_compressed_attention` | 128 |
| DSA（6 层）| ≤0 | `indexed_attention` | 0 |

验证：`dsa_idx = [7, 14, 21, 28, 35, 42]`，与文档记录的 DSA 层位置一致。
（顺带印证：新 fork 的 `sparse_attn_compress_cutedsl.py` 就是用 `"heavily_compressed_attention" in hf_config.layer_types` 判断 HCA。）

补丁见 `docs/deployment/ernie55-port/patch_layer_types.py`（**条件生效**：只有当所在 vllm 真的读
`config.layer_types` 时才打，否则跳过——老基座打了反而会被 HF 白名单拒）。

### 6.2 插件跑在**新镜像**（rc5/20261202）上的全部缺口

| # | 问题 | 处置 |
|---|---|---|
| 1 | `layer_types` 缺失 | ✅ `patch_layer_types.py` |
| 2 | `vllm.model_executor.model_loader.mtp_validation` 模块被上游删除（89 个 vllm 依赖里只缺这 1 个）| ✅ `mtp_validation.py` shim |
| 3 | `KeyError: layers.14.attn.indexer.k_norm.base_layer.bias` | ✅ `patch_loader.py` |
| 4 | DSA 需要 sink-capable FLASHMLA_SPARSE | ✅ `rc5_compat.py` 重绑 Ampere 实现 |
| 5 | norm 改名 / parser / aux_pp | ✅ 对应补丁 |
| 6 | `_render_with_timeout` | ✅ 新镜像已有，无需补丁 |
| 7 | **`Ernie5_5HCA_Ampere` 缺 `_prepare_and_attn_fn`** | ❌ **阻塞**：新 fork 注意力内部 API 改名，`rc5_compat` 的 HCA/DSA Ampere 子类需要整体移植 |

⇒ **结论：把插件移植到新基座 = 重写注意力适配层**，工作量不可控；
**改为在已验证的老基座（`arm64-sm80-20261021-1441-b5558c8f`）上烤镜像**。

### 6.3 产物：ERNIE 专用镜像

```
swr.cn-central-221.ovaijisuan.com/reputationly/vllm-backport:arm64-sm80-ernie55-20261208b
```
内容 = 老基座 + `vllm_ernie`(11-24) + `ernie_compat` + dist-info + 6 个补丁 + `mtp_validation` shim + `rc5_compat`。
构建脚本：`docs/deployment/ernie55-port/install.sh`（payload 见同目录）。

### 6.4 4 节点 `mp` 模式（GPUStack 用的启动方式）当前不通

按 gpustack 完全同款参数启动：

```
--distributed-executor-backend mp --nnodes 4 --node-rank i --master-addr <head> --master-port 40022 [--headless]
```

- 各节点 **模型都加载成功**（`Model loading took 17.49 GiB`，即 INT8 分片）
- 但 follower（rank 1..3）随即报：
  `AssertionError: collective_rpc should not be called on follower node`
- head 卡在 KV profiling 阶段等待，最终 `Engine core initialization failed`

对照：同样的模型/镜像在 **ray 模式**下（`--distributed-executor-backend ray` +
`VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1`）可以正常服务（本次交付的 16 卡配置就是这么跑的）。

### 6.5 下一步两个选项

| 选项 | 做法 | 风险 |
|---|---|---|
| **A. GPUStack 上用 ray** | 模型容器启动脚本里先拉起 ray（head/worker），再用 `--distributed-executor-backend ray` | 偏离现网 mp 惯例；需要一个 entrypoint wrapper |
| **B. 打通 mp** | 对照 gpustack 生成的实际命令逐字 diff（容器网络 `container:pause`、`--host` 用本机 IP、端口同号等），或问 fork 作者 mp 下 PP 的正确姿势 | 需要 fork 内部知识 |

## 7. 实施：ERNIE 已在生产集群跑起来 + 路由注册（2026-12-08 凌晨）

### 7.1 服务已上线（ray 后端，绕开 mp 阻塞）

```
节点：llm21(head,10.0.0.229) + llm26 + llm45 + llm46  = 16 卡
镜像：arm64-sm80-ernie55-20261208b（老基座 + 插件 + 全部补丁）
后端：ray（VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1，RAY_ADDRESS=10.0.0.229:6800）
参数：TP4×PP4 / experts_int8 / DSpark(3) / kv fp8 / block 256 / chunk 4096 / util 0.86
      + FULL_DECODE_ONLY(capture 32) + long-prefill 8192 + disable-custom-all-reduce
端点：http://10.0.0.229:40140/v1
```

实测：
```
startup=1  http=200
GPU KV cache size: 2,389,241 tokens（1M 上下文并发 2.28×）
Using TRITON Int8 MoE backend
chat 冒烟：{"content":"4"}（reasoning 与 content 正确分离）
```

> 期间补上两个镜像里缺的补丁：`patch_dspark_npredict`（否则 DSpark 启动除零）、
> `patch_renderer2.py`（本插件版本没有 `_render_ids` 锚点，改为直接插到 `class Ernie5_5Renderer` 里）。

### 7.2 路由注册（GPUStack 侧）

GPUStack 2.2.3 的路由模型：`model_routes`（对外模型名）→ `model_route_targets`（指向
`model_id` 或 `provider_id`）→ `model_providers`（外部 OpenAI 兼容端点）。

已按 `hy4-flash-local` 的先例插入（脚本见本目录 `register_ernie.sql` / `reg2.sql`）：

| 表 | 行 |
|---|---|
| `model_providers` | id **9** `ernie55-a100-local`，`config={"type":"openai","openaiCustomUrl":"http://10.0.0.229:40140/v1"}` |
| `model_routes` | id **100** `ernie-5.5-flash`，access_policy AUTHED，`created_model_id=95` |
| `model_route_targets` | id **109** → provider 9，weight 100，state ACTIVE，`overridden_model_name='ernie55'` |
| `models` | id **95** `ernie-5.5-flash`，**replicas=0**（只是为了让名字进入 ACL，不会被 GPUStack 拉起） |
| `model_route_principals` | route 100 → principal 1（admin）|

验证：
- ✅ 网关 `GET http://10.0.0.203/v1/models` **已列出 `ernie-5.5-flash`**
- ❌ `POST /v1/chat/completions` 仍返回 `404 Model not found`

**原因**：GPUStack 服务端把"用户可访问的模型名集合"**缓存在内存**里，只在其内部变更事件时刷新；
直接写库不会触发事件。日志可见：`Access denied: model_name='ernie-5.5-flash' user_id=1 accessible=[…]`（列表里没有 ernie）。

**解决**：重启 `gpustack-2.2.3`（约 10–30s 网关中断，模型容器不受影响），或用控制台/API 正规改一次触发刷新。

回滚脚本：`rollback_ernie_route.sql`（删掉上述 4 张表的 5 行）。

## 8. 路由结论：手工入库不可行，必须走平台生命周期（2026-12-08 07:20）

### 8.1 试过什么

按 `model_providers` / `model_routes` / `model_route_targets` / `model_instances` 四张表手工插入
（脚本 `register_ernie.sql` / `reg2.sql` / `reg4.sql`），并重启了 `gpustack-2.2.3` 清缓存。

| 阶段 | 结果 |
|---|---|
| 插入 provider + route | 网关 `/v1/models` **能列出** `ernie-5.5-flash` |
| 调用 `/v1/chat/completions` | 404 `Model not found`（ACL 缓存；重启后消失）|
| 加 `models` 行 + route 联表 + `model_route_principals` | 变成 404 `no running instances available` |
| 加 `model_instances`（RUNNING, port 40140） | 变成 404 `No running model instance found for model name: 2072` |

### 8.2 根因（读源码确认）

1. `ModelRouteService.resolve_route_targets()` 是 `@locked_cached()`，且**只返回 `model_id is not None` 的 target**
   → 纯 provider 路由拿不到；
2. 实际转发走 `routes/worker/proxy.py:172`，它用
   `app.state.get_instance_port_by_model_instance_id(id)` —— 这张 **instance_id → port 的映射是 worker agent 上报时建的内存表**，
   手工插入的行不在表里 → 404；
3. 更关键：GPUStack 的 **controller 会清洗**非它管理的行——实测几分钟后
   target 变成 `UNAVAILABLE`、instance 变成 `ERROR`。

⇒ **手工写库这条路的结论：走不通**（已全部回滚，回滚脚本 `rollback2.sql`）。
回滚后网关目录恢复到原来的 6 个模型，全部正常（实测 m3.1 / dsv41 均可用）。

### 8.3 让它"有路由"的两条正路

| 方案 | 做法 | 障碍 |
|---|---|---|
| **A. 打通 mp 多节点** | GPUStack vLLM 后端只支持 `mp`（`--nnodes/--node-rank` 由它注入）| follower 报 `AssertionError: collective_rpc should not be called on follower node`，属 fork 内部实现问题 |
| **B. Custom 后端 + run_command** | `backend=Custom` + `image_name=arm64-sm80-ernie55-…` + `run_command`（支持 `{model_path}/{port}/{worker_ip}/{gpu_ids}` 占位符）；由 GPUStack 自己拉起容器 → 实例正常上报 → 路由自动生效 | custom 后端**不注入** nnodes/node-rank，需要 entrypoint 按节点 IP 自举 ray（head 提供服务端口，其余只作 ray worker）；且要确认 `distributed_inference_across_workers` 下每节点实例的上报行为 |

### 8.4 当前状态

- ✅ ERNIE 服务在 **http://10.0.0.229:40140/v1** 正常（16 卡，KV 2.39M，chat 冒烟通过）
- ✅ GPUStack 目录已回滚干净，6 个既有模型全部正常
- ⏳ 平台路由：待按 A 或 B 完成（推荐 B，不改 vLLM 内部）
