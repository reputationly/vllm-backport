# A100 (SM80) vLLM 镜像出包、验证与上线操作指导

适用范围：GPUStack 生产集群（manager `m`）上 llm 池的 A100 节点，`reputationly/vllm-backport` fork。
本文是标准流程。每一步背后踩过的坑见第 8 节。最后更新：2026-12-12。

## 0. 现状（2026-12-12 晚）

**现网 A100 模型已统一到一个镜像。**

| GPUStack 后端版本 | 镜像 | 来源 | 在用模型 |
|---|---|---|---|
| `unified-rc5base-custom` | `crpi…/vllm-backport:arm64-sm80-unified-rc5base-20261212-0aa9575a`（`4413c3019d6f`） | 新底座 + `master@0aa9575a68` 的 Python overlay（rc5 修复 + qwen4 改动 + ERNIE 主干版本） | deepseek-v4-1-flash、glm-5.3-flash-w4a16、minimax-m3.1-flash、qwen3.8-flash-fp8、qwen4-35b-a3b-fp8、ernie5.5-flash-preview |
| `910b-*` | Ascend 镜像 | 不在本文范围 | ling-3.2、glm-5.3-flash-w4a8 |

回滚用的旧版本都保留：`rep-backport-rc5-custom`（旧 rc5 镜像）、`qwen4-a100-custom`、`ernie55-rc5base-custom`（ERNIE 插件版）。

**新底座** `crpi…/vllm-backport:arm64-sm80-base-rc5-0ba926a0`
- digest：`sha256:59a4d0e7b9fadaaede92de91b01db613a6eeccc70eb1f40c005380f9bff65f0f`；Docker Hub 同名 tag `arronlee/vllm-backport:arm64-sm80-base-rc5-0ba926a0`。
- 源码是 `release/rc5` 分支，vLLM 代码就是 `0ba926a00d`；和旧 rc5 镜像逐文件、pip 列表、`.so` 集合一致。

**统一镜像** = 新底座 + master 的 `vllm/` Python 树（`cp -a` 覆盖，再删 `git diff --diff-filter=D 0ba926a00d <sha> -- vllm` 列出的文件）。master 和底座的 csrc 一致，所以只叠 Python 层即可；csrc 一旦有改动，必须重出底座。

各模型 A/B 结果见 vllm-merge 仓 `docs/deployment/unified-image-ab-20261212/RESULTS.md`。

## 1. 原则

1. **每个镜像都要能对应到 git**：底座对应 `release/*` 分支的 commit，overlay 对应 `master` 的 commit。禁止 `docker commit`，也禁止在容器里手工改文件后直接推送。
2. **tag 不可变**，命名带 commit：
   - 底座：`arm64-sm80-base-<线>-<commit8>`
   - overlay：`arm64-sm80-<模型>-<底座线>base-<日期>-<commit8>`
3. **不覆盖浮动 tag**（`arm64-sm80-base`、`*-latest`）。构建底座时设 `FLOATING_TAG=`。
4. **一次只换一个模型**。其他模型继续用原镜像，等各自测完再切。
5. **凭据不落盘、不进对话**：
   - ACR 凭据从 `devm` 临时拷进一个单独的 `DOCKER_CONFIG` 目录，用完删掉。
   - GPUStack key 放在 `m:/root/.gpustack_deploy_key`（`umask 077`），用完删掉。

## 2. 出底座

完整命令和 build-arg 说明见 `release/rc5` 分支的 `docs/deployment/rc5-base-reproducible.md`，这里只列流程和要点。

1. **构建机**：gpu12（`dev-gpustack-a100-0012`）。上面有本地基座 `local/builder-gh`、`local/nvidia-cuda:13.0.3-base-ubuntu24.04-cn` 和 wheelhouse `/root/m31/findlinks`。
   - 机上常驻 3 个 TTS 实例，所以 `MAX_JOBS=48`、`NVCC_THREADS=1`。
2. **起 wheelhouse 索引**：`python3 -m http.server 8927`。
3. **分两趟构建**：
   - 第一趟 `BUILD_TARGET=base`，只建 builder 侧，避免并行阶段抢 uv 缓存锁；
   - 第二趟构建完整镜像。
4. **验收**：`docker/verify_rc5_base.sh <新镜像> <参照镜像>`，五项必须全部 PASS：`python-tree`、`pip-list`、`so-set`、`runtime`、`sm80`。
   - 再在 A100 上冒烟：跑一个自定义算子（如 `rms_norm`），并确认 `import mooncake, lmcache` 正常。
5. **推送**：只推不可变 tag。
   ```bash
   ssh devm 'python3 -c "import json;d=json.load(open(\"/root/.docker/config.json\"));k=\"crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com\";print(json.dumps({\"auths\":{k:d[\"auths\"][k]}}))"' \
     | ssh gpu12 'umask 077; mkdir -p /root/.acr_push && cat > /root/.acr_push/config.json'
   ssh gpu12 'DOCKER_CONFIG=/root/.acr_push docker push <tag>; rm -rf /root/.acr_push'
   ```
6. **同步 Docker Hub**：
   ```bash
   gh workflow run sync-base-to-dockerhub.yml -R reputationly/vllm-backport --ref master -f base_tag=<tag>
   ```
7. **收尾**：停掉 8927 端口的 wheelhouse 服务，在 `rc5-base-reproducible.md` 里补一条构建记录（commit、digest、验收结果）。

**改了依赖时**：
- 运行时依赖由 `docker/constraints/rc5-arm64-sm80.txt` 锁住，这个文件是从参照镜像的 `pip list --format=freeze` 生成的。
- 要升级某个包，就改这个文件，并在 commit message 里写明原因。
- 约束文件会留在镜像里（`UV_CONSTRAINT`/`PIP_CONSTRAINT`），在它上面叠层时如果有依赖冲突，会直接报错。

## 3. 出模型 overlay（以 ERNIE 为例）

源码目录：`master` 的 `docs/deployment/ernie55-port/newbase/image/`，包括 `Dockerfile`、`build.sh`、`stage_payload.sh`、`hook_rc5.py`。

1. **确认工作区干净**：在 master 的 clone 里执行 `git status`。payload 直接取自工作区，不干净的话镜像就对应不到 commit。
2. **准备 payload，传到 gpu12**：
   ```bash
   D=docs/deployment/ernie55-port/newbase/image
   bash $D/stage_payload.sh                      # 生成 payload/ 和 SHA256SUMS
   COPYFILE_DISABLE=1 scp -r $D/Dockerfile $D/payload gpu12:/root/ernie_img/
   rm -rf $D/payload
   ```
3. **在 gpu12 上构建**：底座通过 build-arg 指定，**不要**依赖 Dockerfile 里的默认值（默认值还是旧的 SWR 镜像）。
   ```bash
   docker build --provenance=false --build-arg BASE_IMAGE=<底座 tag> -t <overlay tag> /root/ernie_img
   ```
4. **GPU 自检**：
   ```bash
   docker run --rm --gpus '"device=3"' --entrypoint python3 <tag> -c \
     'import vllm.plugins as p; p.load_general_plugins(); from vllm.v1.attention.ops import triton_mla_sparse_kernel as k; import inspect; assert "sinks" in inspect.signature(k.triton_mla_sparse_attention).parameters; import vllm_ernie.rc5_native'
   ```
5. **推送 ACR**：同第 2 节第 5 步。记下 digest。
6. **不要用** `.github/workflows/build-ernie55-image.yml`：它的底座默认值和推送目标还是 SWR，需要先改成 ACR。

## 4. 上线前整模验证

### 4.1 预留节点

GPUStack 会把生产实例排到空闲节点上，测试节点必须先设成维护模式。

1. 用 `/v2/workers` 和 `/v2/model-instances` 挑出没有实例的节点（主节点和 subordinate 都要算），再逐台 ssh 核对：
   - 显存 4×4 MiB；
   - 除 `promtail-external`、`gpustack-worker-2.2.3`、`mooncake_client` 外没有其他容器；
   - `/root/Models/<模型>` 存在。
2. 把这几台 worker 的完整对象 GET 下来，存到 `m:/root/<名字>_maint_backup_<ts>.json`。
3. 逐台 `PUT /v2/workers/{id}`，body 为 `{"name", "labels": <原值>, "maintenance": {"enabled": true, "message": "..."}}`。
4. 测完按备份逐台恢复 `labels` 和 `maintenance`，并逐项和备份比对。

### 4.2 测试脚手架

在 `master` 的 `docs/deployment/ernie55-port/newbase/perf/rc5base/artifacts/` 里：
- `setup_container.sh`、`start_rank.sh`、`stop_rank.sh`：使用前要改镜像、节点列表和 `MASTER` IP。
- `launch_v2.sh`、`stop_v2.sh`、`precheck_v2.sh`：在本机运行。
- `run_v.sh <组名> <步骤...>`：在 rank0 节点上用 `setsid nohup` 起，步骤可选 `meta greedy2 lp2 lp decode gsm ttft:<长度>`。
- `long_lp.py`、`cmp_long.py`、`cmp_lp.py`、`gsm8k_chat.py`、`analyze.py`：对比和统计。
- GSM8K 数据在 `/root/Models/ds_gsm8k_ms/main/test-00000-of-00001.parquet`，需要先转成 jsonl。

### 4.3 必测项和通过标准

| 项目 | 做法 | 通过标准 |
|---|---|---|
| 启动 | 各节点日志 | 严格加载 `uncovered=0 truncated=0` 的行数 = TP×PP（ERNIE 为 20）；DSA 绑定 `dsa layer ok` 的行数 = 6 层 × TP（ERNIE 为 24）；无 Traceback；KV 容量和上一版镜像相近 |
| 换镜像的等价性 | 新旧镜像同一配置，`lp2` 加 `greedy2`，再和旧镜像的结果 `cmp_lp` | 只换底座时应**逐位一致** |
| 噪声底 | 同一镜像跑两次 `lp`，GSM8K 跑两次 | 先测出噪声底，再判断改动是否超出 |
| 声称"不改变输出"的改动 | `long_lp.py`（1.2 万和 3.6 万 token）开关对比 | 逐 token 完全相同 |
| 会改变数值的改动 | `cmp_lp` 加 `long_lp` 加 GSM8K | 首选 token 一致率 ≥95%，PPL 变化 ≤0.5%，GSM8K 不低于噪声底 |
| 投机解码 | `decode`，前后抓 `/metrics` 算接受长度；GSM8K | 正确率和错题集合与基线一致，输出差异在噪声底范围内 |
| 长上下文 | `ttft:131072,1048576` | 每次 needle 都找回 |
| 性能 | 各配置都在**预热之后**测 | 不同组之间只比较预热后的数字 |

### 4.4 收尾

1. 停掉所有组的服务，`docker rm -f` 测试容器。
2. 每台确认显存 4×4 MiB，只剩 `promtail-external`、`gpustack-worker-2.2.3`、`mooncake_client` 三个容器。
3. 按备份恢复 worker，删掉 key 文件。
4. 把测试产物和各节点的 rank 日志拷回仓库。

## 5. 分发镜像到节点

GPUStack 在整个 llm 池里自动调度，所以每台 ready 的 llm 节点都必须事先有镜像。不要依赖实例启动时现拉：约 27 GB，而且 ACR 会对并发拉取限流。

```bash
# 在一台已有镜像的节点上导出到共享存储（约 10 GB）
docker save <tag> -o /root/Models/_images/<名字>.tar && chmod 644 /root/Models/_images/<名字>.tar
# 本机并发 6～8 台导入，每台导入后核对镜像 ID
xargs -P 6 -I{} ./dist_one.sh {} < hosts.txt
```

- ssh 别名：
  - worker 名 `newapi-A100-00NN` 可以直接 ssh，也可以用 `llmNN`；
  - `gpucheck-1-00NN` 对应 `llmcNN`。
  - 直连 `10.0.0.x` 的 IP 从本机连不通。
- 维护中的节点不会被调度，可以跳过。它们恢复前要先导入镜像。
- 每台都要核对镜像 ID。命令返回成功不算数，参见 gpustack 仓库的运维手册 §2.6。

## 6. GPUStack 上线

所有写操作前，先把 `/v2/models`、`/v2/inference-backends`、`/v2/model-routes` 整份 GET 下来，存到 `m:/root/<名字>_deploy_backup_<ts>.json`。

1. **新增后端版本**：
   - 先 `GET /v2/inference-backends/backend_name/vLLM`，往 `version_configs` 里加一条：
     ```json
     {"image_name": "<tag>", "run_command": "", "entrypoint": "", "built_in_frameworks": null, "custom_framework": "cuda", "env": {}}
     ```
   - 再用完整 body `PUT /v2/inference-backends/{id}`。
   - 写入后逐项比对，现有版本必须**一个都没变**。
2. **新建模型**：用 `POST /v2/models`，以现有同类模型为模板。
   - 必须带 `"enable_model_route": true`，否则不会自动建路由，`/v1/models` 里看不到这个模型。
   - 先设 `replicas=0`。
3. **扩到 1 个副本**：GET 模型完整对象，改 `replicas`，再 `PUT` 回去。之后确认除 `replicas` 外没有字段变化。
4. **核对新实例**：
   - 每个节点容器的镜像 ID；
   - `non-default args` 里的参数，以及容器里的环境变量；
   - 第 4.3 节的启动日志各项；
   - 通过 `http://127.0.0.1/v1/chat/completions` 跑 chat、工具调用、needle 131K 和 1M。
5. **补建路由**（如果第 2 步漏了）：`POST /v2/model-routes`，带 header `X-Organization-Id: 92`（模型属于 Org 92）。
   ```json
   {"name": "<模型名>", "categories": ["llm"], "meta": {"max_model_len": 1048576}, "access_policy": "authed", "targets": [{"model_id": <id>, "weight": 100}]}
   ```
6. **删旧模型**：先确认旧模型 `replicas=0` 且没有实例，再 `DELETE` 它的路由和模型。旧的后端版本可以保留。
7. **清理**：删掉 key 文件和放到 m 上的临时脚本。

## 7. 现网模型切镜像（逐副本滚动）

1. **先测**：用 GPUStack 测试模型（名字带 `-unitest`/`-perfab`，复制现网参数，Mooncake `cache_prefix` 加后缀隔离，不建路由）和现网同一套测试对比：GSM8K、各长度大海捞针、logprob/长文本、1M 首 token、解码。速度要在**同一批 GPU** 上比（`gpu_selector` 固定 GPU，先旧后新），现网实例有用户流量，不能当速度基线。
2. **改后端版本不会重启实例**（GPUStack 的 ModelController 只同步副本数），改 env/参数同理，只在实例重建时生效。
3. **滚动切换**（`roll.sh`，在本机跑，经 m 调 API）：
   - 备份模型 JSON，把 `backend_version` 改成新版本，副本数 +1；
   - 等新副本 running，核对主节点容器镜像 ID，并直接请求一次；
   - 逐个停掉旧副本所有节点上的容器再删实例，控制器会补一个新副本；
   - 最后一个旧副本停容器后把副本数改回原值；
   - 结束后扫一遍所有节点，确认没有残留容器、空闲卡 4 MiB。
4. **影响**：GPUStack 没有排空，停旧副本那一刻它上面的在途请求会中断。
5. **回滚**：把 `backend_version` 改回旧版本，再按同样方式滚一遍。

## 8. 遇到过的问题和对策

### 构建
| 现象 | 原因 | 对策 |
|---|---|---|
| 线上镜像从任何分支都构建不出来 | 手工 `docker commit` 加单文件热修，commit 不在 master 上 | 逐文件比对出对应的 commit（`0ba926a00d`），从那里拉 `release/rc5` 分支；以后禁止 `docker commit` |
| 依赖解析失败：`nvidia-nccl-cu13==2.31.2` 和 torch 冲突 | 约束文件把 NCCL 锁成了线上版本，torch 自己要 2.30.7 | builder 侧不加约束，只约束运行时侧 |
| aarch64 上从源码编 z3-solver | 最新版没有 aarch64 wheel | 锁 `z3-solver==4.15.4.0` |
| cargo 拉 GitHub 依赖 SSL 失败 | libgit2 绕过了 gh-proxy 的 `insteadOf` | `CARGO_NET_GIT_FETCH_WITH_CLI=true`，加 rsproxy 和阿里云 crates 镜像 |
| `EXTRA_PYPI_PACKAGES` 解析不到 mooncake | 本地 wheelhouse 里没有这个包 | 额外包也走 fallback 索引 |
| `0ba926a00d` 上的 `rust/` 编译不过 | replay 提交 `21cdd55553` 删错了一个枚举分支 | revert 该提交，让 `rust/` 和编译快照一致 |
| 比对报 4975 处差异 | 线上镜像里混进了 macOS 的 `._*` 文件；`vllm-rs` 是编出来的二进制 | `verify_rc5_base.sh` 排除 `._*`、bytecode、`.so`、`vllm-rs` |
| ACR 拒收 manifest | ACR 个人版不认 BuildKit 的 provenance/SBOM | `--provenance=false --sbom=false` |
| 推送卡住，零流量 | ACR 偶发 | 杀掉推送进程重推，已存在的层会跳过 |
| 编译拖慢同机的 TTS | 128 核全占满 | `MAX_JOBS=48` |
| 担心覆盖线上流水线在用的底座 | 构建脚本默认会推浮动 tag | 设 `FLOATING_TAG=` |
| 一次诊断里报 `No module named vllm._C` | 这个 fork 的启动日志本来就有这条（旧镜像同样有） | 以自定义算子的冒烟结果为准 |

### 分发和集群
| 现象 | 原因 | 对策 |
|---|---|---|
| 实例拉镜像返回 403 | worker 没有登录私有 SWR | 用 ACR，并且事先分发 |
| 5 台并发拉取，有 2 台 `too many requests` | ACR 限流 | 错开时间重拉，或者走共享存储 tar 加 `docker load` |
| 测试中途生产实例被排到测试节点 | 空闲节点会被调度 | 先设维护模式再测（第 4.1 节） |
| llm45 GPU 掉卡（PCIe 错误） | 试了 `NCCL_P2P_LEVEL=SYS`，强制跨 CPU 的 GPU 直传 | **禁止**这类设置；这批机器只有 PCIe、没有 NVLink |
| 新模型不在 `/v1/models` 里 | 建模型时没带 `enable_model_route` | 建模型时带上，或按第 6 节第 5 步补建路由 |
| 补建路由时报跨 Org 错误 | 路由归属取自请求上下文 | 加 header `X-Organization-Id: 92` |
| GPUStack key 多次贴进对话 | — | 只放进 m 上 `umask 077` 的文件；万一泄露就轮换 |

### 测试和结论
| 现象 | 原因 | 对策 |
|---|---|---|
| "11.6 万 token 快 2.87 倍"是错的 | 基线那次包含 JIT 编译，后面几组复用了编译缓存 | 只比较预热后的数字；新节点首次启动要多 10～15 分钟编译 |
| 同一配置 GSM8K 两次输出不同 | 并发下不是 batch invariant | 先测噪声底；比正确率和错题集合，不比逐字一致 |
| KL 指标虚高 | `cmp_lp.py` 用 -30 填补 top-5 里缺失的 token | 引用首选 token 一致率和 mean\|dlogprob\| |
| 短 prompt 验证不了 ShardQ | 序列长度 ≤ `index_topk`（2048）时不分片 | 用 `long_lp.py` 的长文本验证 |
| 本机自动化脚本没等上一组跑完就切下一组 | macOS 自带 bash 3.2 不支持 `${var,,}` | 编排脚本放到节点上跑，或者不用 bash 4 语法 |
| DSpark 加 1M 启动失败（KV 不够） | 草稿头约 7.5 GiB 都在最后一段 | `VLLM_PP_LAYER_PARTITION=10,9,9,9,6` |
| DSpark 和新底座对不上，启动报错 | 插件仍调用旧接口；基座禁止 DSpark 和 PP 同用 | `rc5_native.py` 里加兼容补丁；看启动日志里 `[ernie-compat]` 开头的行确认补丁生效 |
| 从 macOS 打的 tar 在节点上解压有警告 | macOS 扩展属性 | 无害；打包时用 `COPYFILE_DISABLE=1` |
| 现网 DeepSeek 关不掉思考 | 厂商接口兼容层（`sampling_policy.py`）会丢掉 `chat_template_kwargs` | 用 `thinking: {"type": "disabled"}` 或 `reasoning_effort: "none"`；测试脚本两者都传 |
| qwen3.8 现网 1M 比测试副本慢 37% | 现网实例在服务用户请求 | 速度只在同一批空闲 GPU 上比 |
| 节点网口断连后 NCCL 报 `ibv_modify_qp failed with 61` | RoCE GID 第 3 号位空了，env 写死了 `NCCL_IB_GID_INDEX=3` | 已从 6 个模型的 env 去掉，NCCL 按 IPv4+RoCEv2 自动选；已在 llm23 上人为制造空位验证 |
| 修 GID 时多出一条 metric 0 的路由 | `ip addr add` 自带一条直连路由 | 删掉那条 metric 0 的路由，和修之前逐条对比 |
| qwen4 模板路径不存在 | `-exp` 目录被删，旧实例启动时已读进内存 | 已改到 `/root/Models/Qwen4-35B-A3B-FP8/tokenizer-compat/chat_template.jinja`，改前用 `/tokenize` 核对过 7 种场景 token 一致 |
| 测试中 llmc11、llm47 宕机，llm07 RDMA 报 `REM_ACCESS_ERR` | 硬件 | 设维护，等硬件排查；`req_remote_access_errors` 计数不为 0 的节点不要放回 |

## 9. 待办

- 出镜像接入 GitHub 流水线（以 ACR 底座为底、从 master 出统一镜像），停用 `build-ernie55-image.yml`。
- 改为跟上游正式版：fork 相对 `8c5ffad660` 改了 234 个文件，对 v0.35.0 的分类见 `fork_delta_vs_v0.35.0.txt`；先用 qwen3.8/qwen4 试点。
- DeepSeek DBO 移植后做 A/B（见单独报告）。
- 维护中的 llm31/llm32/llm40/llm23/llm07/llm47/llmc11 恢复前，先导入统一镜像并做多机通信测试。
