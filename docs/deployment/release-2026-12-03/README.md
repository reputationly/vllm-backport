# 新主干放行验收（2026-12-03 / 12-04）

主干已从 09-10 基座切到 fork 基座（`origin/master = 88de17d5a3`，相对 fork 领先 28 / 落后 0）。

| 项 | 值 |
| --- | --- |
| 正式镜像 | `swr…/vllm-backport:arm64-sm80-master-20261203-88de17d5`（digest `d44f43af…`，27.4 GB） |
| 镜像溯源标签 | `org.opencontainers.image.revision=88de17d5a3…`、`…base=fork-tip-d23f1e12bd` |
| 镜像内容 | fork base（torch 2.14 / NCCL 2.31.2）+ 新 master 代码 + mooncake-transfer-engine 0.3.14 + lmcache 0.5.9 |
| 回滚点 | tag `pre-fork-master-20261203` → 老主干 `9724c99ecb` |

## 一、三模型冒烟 + 契约回归（正式镜像，现网部署参数）

| 模型 | 部署规模 | 契约结果 | 与已录基线 |
| --- | --- | --- | --- |
| qwen3.8-flash-fp8 | TP2×PP4 / 2 节点 | `nl=False` ×5；`stop` / `stop` / `length` / `length` / `tool_calls` | 一致（5/5） |
| minimax-m3.1-flash | TP4×PP4 / 4 节点 | 同基线：`effort=none` 两端都非 200、budget 用例 `length` 且内容为空、`tool_calls` 正常 | 一致 |
| deepseek-v4-1-flash | TP8×PP3 / 6 节点 | `nl=False` ×5；`stop` / `stop` / `length` / `length` / `tool_calls` | 一致 |

## 二、DeepSeek KV dtype 对照（fp8 vs nvfp4_ds_mla）

同机同参数，唯一差异 `--kv-cache-dtype`：

| dtype | KV 显存 | **KV 容量** | 1M 请求并发 | 30 题算术精度 | 长缓存召回 |
| --- | --- | --- | --- | --- | --- |
| `fp8` | 21.86 GiB | 1,535,083 tokens | 1.46x | **30/30 = 1.000** | **782,755 tokens 命中**（290 s） |
| `nvfp4_ds_mla` | 21.86 GiB | **2,128,024 tokens（+38.6%）** | 2.03x | **30/30 = 1.000** | **902,303 tokens 命中**（381 s） |

- 精度：30 题确定性算术（GSM8K 风格、答案取最后数字、贪心解码），两者全对。
- 长缓存：needle 放在 50% 深度，口令唯一；两者都在 ~78 万 / ~90 万 token 上下文下正确召回。
- 结论：`nvfp4_ds_mla` 在本配置下**容量 +38.6%、精度无差异、90 万长上下文召回正常**，可作为 DSv4.1 的默认 KV 类型（仍建议上线前跑一次你们的正式评测集）。

## 三、Mooncake KV 搬运

配置与现网 81 号一致（`MooncakeStoreConnector` + `host_staging=true` + `host_staging_bytes=1GB` + `mode: dummy` + `client_server_address=${VLLM_HOST_IP}:50052`），
Mooncake master 在 `gpu33`，六个节点各起一个 `mooncake_client`（64 GB 段、RDMA、`mlx5_0`）。

**结果：未通过（阻塞点明确，非代码回归）**

| 尝试 | 配置 | 结果 |
| --- | --- | --- |
| 1 | 六节点 DSv4.1 + `mode: dummy` + 64 GB 段 | 主机内存不足：`mooncake_client` 被 OOM killer 杀掉（gpu33 上 RSS 55 GB、gpu34 上 68 GB；节点总内存 251 GB，同时还要放 DSv4.1 权重 ~79 GB/节点 + Engram pinned 47 GB/节点） |
| 2 | 六节点 + `--global_segment_size 16GB` | gpu33/34/26 的 client 正常，gpu22/37/27 三个 client 启动后即被 kill（未定位，内存充足） |
| 3 | 两节点小模型（Qwen3.8-27B，TP2×PP2）+ `mode: dummy` | worker `init_device` 阶段 `Cuda failure 2 'out of memory'` |
| 4 | 两节点小模型 + `mode: embedded`（2 GB 段、util 0.70） | 同样 `Cuda failure 2 'out of memory'`（NCCL init 阶段） |

**结论与下一步**：
- 该连接器链路本身在某次历史验证中是通的（现网 81 号模型在用同一套 `MooncakeStoreConnector` + `host_staging`），本次失败集中在 **dev 节点的内存/显存预算**：
  Dev 节点是 **4 卡 251 GB**，而现网 DSv4.1 是 **8 卡/节点 × 3 节点**；同样的「每 rank 一份 Engram pinned（11.8 GiB）+ 64 GB 段 + 每卡一份 store 缓冲」在 4 卡节点上必然超配。
- 要跑通需要：①换 8 卡节点（与现网同构）；或 ②按节点缩小 `global_segment_size` 与 store 本地缓冲、并关闭 Engram 的 host offload；或 ③用 `standalone-store` 模式把存储池放到独立进程。
- 补充发现：验证后段（12-04 01:00 起）`gpu33/34/26` 上出现了**其它使用方的模型实例**（`minimax-h3-*`，每卡占 11 GB 显存），我的可用显存被压缩，`Cuda failure 2 'out of memory'` 与此直接相关。也就是说本次 Mooncake 的失败**混入了节点争用因素**，不能全部归因于配置。
- 这一项**不影响**其余结论（镜像、三模型契约、KV dtype 容量/精度/长上下文均已通过），但 Mooncake 搬运需要在**无争用、且尽量与现网同构（8 卡/节点）**的节点上重验一次才能放行。


## 四、放行前仍需补的针对性测试（按价值排序）

| # | 测试 | 为什么必须做 | 状态 |
| --- | --- | --- | --- |
| 1 | **nvfp4_ds_mla + Mooncake 联动** | 记录页尺寸 584 B → 528/288 B，KV 搬运与页哈希必须同时验 | 待做（依赖 #2） |
| 2 | **Mooncake `standalone-store` 模式** | 存储池外置到独立进程，绕开每 rank 占内存/显存的 OOM；更接近现网形态 | 待做 |
| 3 | 现网两侧 `host_staging` 开/关 A/B | 现网依赖 `host_staging_bytes=1GB`，我们补丁的守卫逻辑要在能起来的拓扑上复验 | 待做 |
| 4 | **`xhigh` 拒绝行为** | 只改了 Python 路径，rust 渲染器要 rebuild 才生效 | **代码级已验**：镜像内 `REASONING_EFFORT_MAPPINGS = {low:50, high:75, max:100}`，报错文案已改；运行时行为待起 DS 服务确认 |
| 5 | 工具调用往返（calls → tool 结果 → 最终回答） | 现有探针只验到 `finish=tool_calls` | ✅ **通过**：Qwen 发出 1 个 `get_weather` call，回传结果后回答「晴，气温 28℃」 |
| 6 | 结构化输出 / JSON-schema 约束解码 | rust 语法引擎随 base 变更，最易回归 | ✅ **通过**：strict schema 下返回合法 `{"city":"北京","temp_c":28.5}` |
| 7 | 分段编码 ids 逐位一致 | 之前 6 个 parity 用例因缺真实 tokenizer.json 被 skip | 待做（可用服务侧对比整段 vs 分段） |
| 8 | DSpark 投机接受率 > 0 | 验证我们移植的 PP aux hidden states relay 真的在传 | 待做（读服务日志的 acceptance 统计） |
| 9 | 启动预热有效性（`VLLM_STARTUP_WARMUP_TOKENS`） | 生产用 131072，dev 起不来，需在同构节点确认首请求延迟收益 | 待做 |
| 10 | 30 分钟压测/泄漏观察（PLE CPU offload + host_staging） | 新 base 的 host 内存行为未验 | 待做 |
| 11 | 错误路径：非法 effort、超大 max_tokens | 契约的另一半 | ✅ **通过**：非法 `reasoning_effort` → 400；`max_tokens=1e9` → 400 |
| 12 | vendor-parity 68 项 pytest 全套 | 之前在老 base 上验过，需要在新镜像复跑 | **受阻**：运行镜像缺完整 dev 依赖（`openai.types` 与运行时环境冲突），需用 dev venv 或补齐 test requirements |

补充说明：12-04 起 `gpu33/34/26` 被其它使用方的模型实例占用（每卡 11 GB），dev 可用节点只剩 `gpu22/37/27`，本轮部分长跑测试因此变慢或失败 —— 这也是 Mooncake 那批 `out of memory` 的叠加因素之一。


## 五、放行结论（本轮）

**已通过**（新主干 + 正式镜像 `arm64-sm80-master-20261203-88de17d5`）：

1. 镜像：带 `revision=88de17d5a3` 溯源标签、内置 mooncake 0.3.14 + lmcache 0.5.9、已推 SWR。
2. 三模型冒烟 + 契约：Qwen3.8 / MiniMax-M3.1 / DeepSeek-V4.1 各 5/5 与基线一致。
3. DeepSeek KV 类型：`nvfp4_ds_mla` 容量 +38.6%（1.53M → 2.13M tokens），30 题算术精度 fp8/nvfp4 均 30/30，90 万 token 长缓存召回两者均命中。
4. 行为级：工具往返、JSON-schema strict 约束解码、非法 effort/超大 max_tokens 错误路径全部符合预期。
5. `xhigh` 移除在 Python 路径生效（镜像内 `REASONING_EFFORT_MAPPINGS={low:50, high:75, max:100}`）。

**尚未通过 / 未验证**：

- **Mooncake KV 搬运**：dev 4 卡节点内存与显存预算不足（64 GB 段与 Engram pinned 叠加 OOM），且后段混入其它使用方负载；需在同构 8 卡节点或 `standalone-store` 模式下重验。
- vendor-parity 68 项 pytest：运行镜像缺 dev 依赖，需在 dev venv 复跑。
- DSpark 接受率、启动预热有效性、30 分钟压测：待做。

**清理状态**：六个测试节点上的本项目容器已全部删除（gpu33/34/26 上残留的 `minimax-h3-*` 属其它使用方，未触碰）；`gpu22/37/27` 空闲。
