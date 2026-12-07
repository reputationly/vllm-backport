# 在 GPUStack 控制台手动配置 ERNIE（UI 操作手册）

> 前提：ERNIE 已经在 **http://10.0.0.229:40140/v1** 上跑着（vLLM 对外模型名 = `ernie55`，max_model_len = 1048576，16 卡，KV 2.39M）。
> 本文给两条路：**路线 A = 外部提供商 + 路由（UI 可配，最快）**；**路线 B = 让 GPUStack 自己部署（要解决 mp 限制）**。

---

## 路线 A：外部提供商 + 模型路由（推荐先试，5 分钟）

### A1. 新建「模型提供商」

控制台 → **模型提供商 / Model Providers** → **添加提供商**

| 字段 | 填什么 |
|---|---|
| 名称 | `ernie55-a100-local` |
| 类型 / Provider Type | **OpenAI**（OpenAI Compatible） |
| 自定义 URL / Base URL | `http://10.0.0.229:40140/v1` |
| API Token / 密钥 | 随便填，例如 `ernie55-local`（vLLM 不校验） |
| 模型列表 / Models | `ernie55` …「模型名」必须和 vLLM 的 `--served-model-name` 一致，**是 `ernie55` 不是 `ernie-5.5-flash`** |
| 超时 / Timeout | `600`（大上下文首字要几十秒） |
| 代理 | 不填 |

保存后点该提供商的「测试连接 / Test」，应显示可用（能拉到 `/v1/models`）。

### A2. 新建「模型路由」

控制台 → **模型路由 / Model Routes** → **添加路由**

| 字段 | 填什么 |
|---|---|
| 名称（对外模型名） | `ernie-5.5-flash` |
| 描述 | `ERNIE 5.5 Flash Preview (A100 INT8, 4 nodes)` |
| 类别 / Categories | `llm` |
| 访问策略 / Access Policy | **认证用户（AUTHED）**（与现网其它模型一致） |
| 目标 / Target | 选 **A1 建的提供商**，权重 100 |
| 覆盖模型名 / Override Model Name | **`ernie55`**（关键：网关收到的 `ernie-5.5-flash` 会改写成上游认识的 `ernie55`） |
| 元数据 meta | `max_model_len: 1048576`（可选，给目录展示用） |

### A3. 验证

```bash
# 1) 目录里应出现 ernie-5.5-flash
curl -s -H "Authorization: Bearer <你的APIKEY>" http://10.0.0.203/v1/models | grep ernie

# 2) 调一次
curl -s -H "Authorization: Bearer <你的APIKEY>" -H 'Content-Type: application/json' \
  -d '{"model":"ernie-5.5-flash","messages":[{"role":"user","content":"2+2=? number only"}],"max_tokens":64,"temperature":0}' \
  http://10.0.0.203/v1/chat/completions
```

### A4. 如果仍然 404（重要提醒）

我昨晚**直接写库**试过这条链，结果：
- 目录能列出模型 ✅
- 调用报 `404 no running instances available` ❌

原因（读源码）：`resolve_route_targets()` **只接受 `model_id != None` 的目标**，
纯 provider 目标会被过滤；实际转发走 `routes/worker/proxy.py`，用的是
「worker 上报的 instance_id → port」**内存映射**，外部提供商填不进去。

**所以如果 UI 里配完还是 404，说明这个版本（2.2.3）的对外路由必须由 GPUStack 自己拉起容器** → 走路线 B。

> 补充：如果报的是 `404 Model not found`（不带 instances 字样），那是 ACL —— 在路由/模型的「访问授权」里把对应组织或用户加进去即可。

---

## 路线 B：让 GPUStack 自己部署（= 原生路由）

### B1. 先建「后端版本」指向我们的镜像

设置 → **后端版本 / Backend Versions** → 添加（版本类型 vLLM，自定义）

| 字段 | 填什么 |
|---|---|
| 名称 | `ernie55-a100` |
| 镜像 / Image | `swr.cn-central-221.ovaijisuan.com/reputationly/vllm-backport:arm64-sm80-ernie55-20261208b` |
| 入口/命令 | 保持默认 `vllm serve`（镜像里已内置插件与全部补丁） |

> 该镜像已经包含：ERNIE 插件、`ernie_compat`、dist-info、`patch_mapper/loader/parser/aux_pp/npredict/renderer2`、`rc5_compat`。

### B2. 部署模型

模型 → **部署模型** → **本地路径**

| 字段 | 填什么 |
|---|---|
| 名称 | `ernie-5.5-flash` |
| 来源 | 本地路径 |
| 本地路径 | `/root/Models/ERNIE-5.5-Flash-Preview-BF16` |
| 后端 | vLLM，版本选 **`ernie55-a100`** |
| 副本数 | 1 |
| **跨节点分布式** | ✅ 勾选 |
| 工作节点 / 标签选择器 | 选 4 台：`newapi-A100-0021(llm21)`、`0026(llm26)`、`0045`、`0046`（这 4 台当前是空的）|
| GPU 数 | 每节点 4 |

### B3. 后端参数（逐条粘进去）

```
--tensor-parallel-size=4
--pipeline-parallel-size=4
--quantization=experts_int8
--max-model-len=1048576
--block-size=256
--kv-cache-dtype=fp8
--gpu-memory-utilization=0.86
--max-num-batched-tokens=4096
--max-num-seqs=16
--max-num-queued-tokens=1000000
--max-num-queued-reqs=32
--long-prefill-token-threshold=8192
--compilation-config={"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":32}
--speculative-config={"method":"dspark","num_speculative_tokens":3,"draft_sample_method":"probabilistic"}
--reasoning-parser=ernie5
--tool-call-parser=ernie5
--trust-remote-code
--disable-custom-all-reduce
--distributed-timeout-seconds=3600
--cpu-distributed-timeout-seconds=3600
```

### B4. 环境变量

```
NCCL_ALGO=Ring
NCCL_CROSS_NIC=0
NCCL_IB_TIMEOUT=22
NCCL_IB_GID_INDEX=3
NCCL_SOCKET_IFNAME=enp131s0f0
GLOO_SOCKET_IFNAME=enp131s0f0
TP_SOCKET_IFNAME=enp131s0f0
TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600
VLLM_USE_BREAKABLE_CUDAGRAPH=0
OMP_NUM_THREADS=8
```

> 不要设 `MOONCAKE_CONFIG_PATH`（我们没接 Mooncake KV）。

### B5. ⚠️ 已知阻塞

GPUStack 的 vLLM 后端分布式**只有 `mp` 这一种**（由它注入 `--nnodes/--node-rank/--master-addr/--headless`）。我们实测：

```
follower: AssertionError: collective_rpc should not be called on follower node
head    : 卡在 KV profiling → Engine core initialization failed
```

也就是说 **B 路线在 fork 修好 mp 之前起不来**。同样参数换成 ray 后端则一切正常（就是现在跑着的这个实例）。

---

## 现在这台直连实例（随时可用）

```
Endpoint : http://10.0.0.229:40140/v1
模型名   : ernie55        ← 调用时 model 字段用这个
上下文   : 1,048,576
量化     : experts_int8（19/22 客观题）
投机     : DSpark(3)
KV       : 2,389,241 tokens
节点     : llm21/llm26/llm45/llm46（16 卡）
起法     : ray 后端 + serve_ray.sh（见 docs/deployment/ernie55-port/serve_ray.sh）
```

如果只是想让业务先用起来，**最省事的是让客户端直接打这个地址**（或在你现有的反向代理里给 `ernie-5.5-flash` 加一条 upstream 指向它），不用等 GPUStack 侧打通。
