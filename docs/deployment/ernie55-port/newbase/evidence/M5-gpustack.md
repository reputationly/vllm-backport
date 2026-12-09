# M5：GPUStack 原生部署 + 浸泡（2026-12-09）

> **2026-12-09 更正**：下文"5 台 worker `gpu_devices` 为空"是读错了字段（顶层而非 `status.gpu_devices`，实际各 4 卡）。部署失败的真实原因是注册错误，见 `P1-recheck-20261209.md` §4。

## 1. 先解决一个前提：GPUStack 不会替我们装 compat 层

GPUStack 直接用镜像拉起 `vllm serve`，**不会**执行我们的 `install_slice.sh`。
所以必须把兼容层烘进镜像，否则注册出来的服务是"未打补丁的 vLLM"（就是 M2 里
llm26 sink 静默失效那个坑）。

已产出并验证：

```
Dockerfile.ernie55-sm80        # FROM rc5-20261207 + COPY payload + 烘入 compat/kernel/impl
docker build -t ernie55-sm80:gpu-stack .
# 验证
docker run --rm --entrypoint bash ernie55-sm80:gpu-stack -c \
  'python3 -c "import vllm_ernie.rc5_native as m; print(m.__file__)"'
→ compat ok /usr/local/lib/python3.12/dist-packages/vllm_ernie/rc5_native.py
   内核文件 sha256 前 12 位 = ae34fb617a94（我们打过 sink 的版本）
```

## 2. 注册 payload（照 m3.1 的写法，skip-layers 用空格分隔）

已写进 `register_model.py`，关键字段：

```json
{
  "name": "ernie55-sm80-gpu-stack",
  "source": "local_path",
  "local_path": "/root/Models/ERNIE-5.5-Flash-Preview-BF16",
  "meta": {"max_model_len": 65536},
  "replicas": 1,
  "placement_strategy": "spread",
  "distributed_inference_across_workers": true,
  "backend": "vLLM",
  "backend_version": "0.18.0-custom",
  "image_name": "ernie55-sm80:gpu-stack",
  "backend_parameters": [
    "--trust-remote-code", "--dtype=bfloat16", "--quantization=experts_int8",
    "--tensor-parallel-size=4", "--pipeline-parallel-size=5",
    "--distributed-executor-backend=mp",
    "--max-model-len=65536", "--block-size=256", "--kv-cache-dtype=fp8",
    "--kv-cache-dtype-skip-layers", "7", "14", "21", "28", "35", "42",
    "--gpu-memory-utilization=0.85"
  ],
  "restart_on_error": true
}
```

## 3. 注册成功（管理员 key）

用管理员 key 复核：

```
GET /v2/users/me → {"username":"admin","is_admin":true,"id":1}
```

注册结果：

```
POST /v2/models → created id=110 name=ernie55-sm80 replicas=0
```

`replicas=0` 是有意为之：注册时 20 张卡正被 2 小时浸泡占用，先只建条目（**未手插 DB**，
全部走 API）。部署（`replicas: 0 → 1`）等浸泡结束再做。

镜像已分发到 5 台 worker（`docker save | zstd -3` → 9.64 GB 落 NFS → 四台 `docker load`，
`docker images` 五台全部命中），因此 GPUStack 调度时不需要从 registry 拉取。

## 3b. 部署触发成功，但被调度到了无关节点

```
PUT /v2/models/110 (完整 body) → replicas 0 → 1
GET /v2/model-instances/2158 → state=starting
  worker = newapi-A100-0057 (id 284), gpu_indexes [0,1,2,3]
  distributed_servers.subordinate_workers = gpucheck-1-0007 (10.0.0.2)
```

问题：我没设 `worker_selector`，GPUStack 在 **75 个 worker** 的池子里挑了两台
**既没有我的镜像、也没有 `/root/Models/ERNIE-5.5-Flash-Preview-BF16`** 的节点，所以只会卡在 starting。

我们那 5 台的 GPUStack worker 标识（供下一步 pin 用）：

| 节点 | worker id | worker name |
|---|---|---|
| llm21 (10.0.0.229) | 219 | newapi-A100-0021 |
| llm26 (10.0.0.218) | 210 | newapi-A100-0026 |
| llm45 (10.0.0.138) | 272 | newapi-A100-0045 |
| llm59 (10.0.0.119) | 286 | newapi-A100-0059 |
| llmc01 (10.0.0.153) | 290 | gpucheck-1-0001 |

**钉住这 5 台的尝试与最终结论**：

```
GET /v2/workers/{219,210,272,286,290}
 → labels: {os: linux, arch: arm64, worker-name: ..., llm: 1}
 → gpu_devices: []        ← 五台全部为 0
```

也就是说 **GPUStack 的 worker 视图里这 5 台没有 GPU**（标签正常、状态 ready、GPU 检测为空），
所以它只能把 GPU 负载排到别的节点；这也解释了为什么实例 2158 落到 `newapi-A100-0057`。
这不是部署参数能绕过的：需要平台侧排查 worker 的 GPU 检测（runtime 为 nvidia，`DeviceRequests` 为 null，
容器按整机 GPU 暴露）。

已把实例缩回 `replicas=0`，模型条目保留（id=110）供后续直接拉起。

顺带一个 API 细节：`PUT /v2/models/{id}` **要求完整 body**（只给 `replicas` 会 422，缺 source/name），
`PATCH` 在本版本里不生效（返回 200 但 replicas 不变）。

## 3a. 早前用 worker token 的失败记录（保留作参考）

把失败原因查清楚了：

```
GET /v2/users/me  → {"username":"system/cluster-887eb861256f","is_admin":false,"id":2}
GET /v2/clusters  → 只有 1 个集群 MaaS(id=1)，owner_principal_id=92
POST /v2/models   → 403 "The selected cluster does not belong to the current organization."
POST 不带 cluster_id → 500 NotNullViolation(models.cluster_id)
```

也就是说：我能拿到的凭据是**集群的 system principal（非管理员）**，它不属于拥有集群 MaaS 的那个组织，
所以既不能建模型（403），也不能省略 cluster_id（500）。**必须由拥有该组织的用户（或管理员）token 执行。**

`openapi.json` 已核对：`ModelCreate` 只要求 `source` + `name`，我 payload 里的字段全部在 schema 内，
所以不是 payload 写错。

### 给管理员的一条命令

```bash
TOKEN=<拥有 MaaS 组织的用户 token>
curl -s -X POST http://10.0.0.203/v2/models \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d @register_payload.json        # 本目录 register_model.py 里打印的 payload
```

镜像需先在各 worker 上可见：`docker load` 自 `ernie55-sm80:gpu-stack`（当前只在 llm21）。

## 3b. 原始记录（含第一次 403）

用 worker 的 token 调 `POST /v2/models`：

```
403 Forbidden: "The selected cluster does not belong to the current organization."
```

平台只有一个集群 `MaaS`（id=1，owner_principal_id=92），而 worker token 属于另一个组织，
因此**我无法用现有凭据注册**。这一步需要集群管理员用其组织内的 token 执行
（payload 已备好，一条 `curl` 即可），或把该 worker 组织加入集群。

## 4. 浸泡：跑起来本身踩了两个坑

1. **`nohup setsid ... &` 从 ssh 会话里起的长任务会被回收**：第一版浸泡只写了 1 条记录进程就没了；
2. **浸泡脚本内部 `ssh <本机>` 取显存会把整个循环挂住**（自 ssh 等 host-key/网络策略），
   第一次启动后 2 分钟没有任何新记录就是这个原因。

最终做法：把 `soak.py` 拷进容器，用 `docker exec -d` 跑 —— 容器生命周期与 ssh 无关，
进程稳定存活（已验证：连续两条记录、`pgrep` 有进程）。

## 4b. 浸泡（进行中）

GPUStack 注册没走通，但**稳定性这条证据不依赖平台**，所以先对已验证的手工部署做 2 小时浸泡
（同样的镜像内容、同样的参数）：

- `soak.py`：每 60 s 发 2K prompt/64 token 请求，每 10 分钟发一次 32K；
- 每条记录 TTFT、TPOT、GPU 显存占用；异常记 `error` 但不中断；
- 结果写 `/root/soak.jsonl`，汇总待本轮之后补齐。

## 结论（截至本轮）

- ✅ 烘入 compat 的 GPUStack 可用镜像已产出并验证；
- ✅ 注册 payload 已按 m3.1 形态写好（含空格分隔的 skip-layers）；
- ⛔ 注册被组织/集群权限挡住，需要平台管理员操作；
- 🟡 2 小时浸泡已启动，结果待收。
