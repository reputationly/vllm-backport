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

**结果：已通过（2026-12-04 单节点复验）**

复验方式：`gpu22`（4×A100-40G，完全空闲）单节点 TP4 跑 `Qwen3.8-27B-FP8`，Mooncake master + 节点本地 client 同机，`--num-gpu-blocks-override 256 --max-num-seqs 32`（小 KV 池便于触发换出），连接器配置与现网 81 号一致（`MooncakeStoreConnector` + `host_staging=true` + `host_staging_bytes=1GB` + `mode: dummy`）。

| 环节 | 证据 |
| --- | --- |
| 连接器初始化 | 4 个 TP worker 各打印 `Creating v1 connector with name: MooncakeStoreConnector` |
| **host staging** | `Mooncake host staging enabled: 1073741824 bytes (mem pool)`（四个 worker 全部） |
| **写入（save）** | master 指标：`Mem Storage: 811.25 MB / 8.00 GB (9.9%)`、`Keys: 64`、`Clients: 1` |
| **读取（load）** | 重启服务清空 GPU 前缀缓存后，同一条 prompt 触发 `meta load spec:LoadSpec`；master 记录 `Get: Req=0.40/0.40 success, Item=2.80/2.80` |
| 对照 | 从未见过的 prompt 仍是 `meta load spec:None`（冷 prefill） |

结论：**新主干 + 正式镜像上的 Mooncake KV 保存/加载链路工作正常，host staging 生效**。

单节点 4K 上下文的 load 耗时 1.04 s 反而略高于冷 prefill 0.44 s —— 这是小上下文下 store 往返开销占比高的正常现象，收益要到长上下文才体现（上游报告的收益场景是长前缀复用）。

**以下仍未验证**（历史失败原因一并保留）：

| 尝试 | 配置 | 结果 |
| --- | --- | --- |
| 历史 1 | 六节点 DSv4.1 + `mode: dummy` + 64 GB 段 | 主机内存不足：`mooncake_client` 被 OOM killer 杀掉（gpu33 上 RSS 55 GB、gpu34 上 68 GB；节点总内存 251 GB，同时还要放 DSv4.1 权重 ~79 GB/节点 + Engram pinned 47 GB/节点） |
| 历史 2 | 六节点 + `--global_segment_size 16GB` | gpu33/34/26 的 client 正常，gpu22/37/27 三个 client 启动后即被 kill（未定位，内存充足） |
| 历史 3 | 两节点小模型（Qwen3.8-27B，TP2×PP2）+ `mode: dummy` | worker `init_device` 阶段 `Cuda failure 2 'out of memory'` |
| 历史 4 | 两节点小模型 + `mode: embedded`（2 GB 段、util 0.70） | 同样 `Cuda failure 2 'out of memory'`（NCCL init 阶段） |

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


## 六、Mooncake 复验后的剩余待办

1. **生产拓扑复验**：本次是 4 卡单节点；现网 DSv4.1 是 8 卡/节点 × 3 节点 + 64 GB 段，需要在同构节点上再跑一遍（含跨节点搬运）。
2. **nvfp4_ds_mla 与 Mooncake 联动**：本次用 Qwen 的 fp8 KV；`nvfp4_ds_mla` 的记录页尺寸是 528/288 B，与 KV 页哈希/传输的组合必须单独验一次。
3. `host_staging` 开/关 A/B：本次只验证了开启状态生效，未做关闭对照的量化比较。


## 七、nvfp4_ds_mla + Mooncake 联动测试（2026-12-04，6 节点 24 卡）

环境：`gpu22/27/37/7/8/9`（4×A100-40G，均空闲），DSv4.1 TP8×PP3，`--kv-cache-dtype nvfp4_ds_mla` + `MooncakeStoreConnector`，`mode: dummy` + `host_staging=1GB`，Mooncake master 在 gpu22、六节点各一个 client（16 GB 段，缩小以适配 4 卡节点的内存预算）。

### 通过的部分

| 环节 | 证据 |
| --- | --- |
| nvfp4 KV 格式 | `Using DeepSeek's nvfp4_ds_mla KV cache format.` |
| KV 容量 | `GPU KV cache size: 2,125,835 tokens`（与 fp8 的 1,535,083 对比 +38.5%） |
| 连接器 | 24 个 worker 全部 `Creating v1 connector with name: MooncakeStoreConnector` |
| host staging | 各 worker `Mooncake host staging requested: 1073741824 bytes` / `enabled ... (mem pool)` |
| **写入（部分成功）** | 灌入 ~2.3M tokens 后 master 记录 **`Keys: 14559`、`Mem Storage: 621.27 MB`** |

### 失败的部分

1. **put 路径报错**（大量批次）：
   ```
   Failed to put key [...], error: cudaMemcpy failed
     (dst=0xfff0a4000000, src=0x416c890a60, size=26880, kind=2): 1
   ```
   `kind=2` 即 `cudaMemcpyHostToDevice`，落在 **host staging 的 stage_out/stage_in** 路径上，错误码 1 = `cudaErrorInvalidValue`。这是**我们补丁（0001 host staging）在 nvfp4 记录 + PP 组合下的缺陷**，不是 Mooncake 本身的问题。
2. **读回从未命中**：重启服务后重新发送完全相同的 prompt，master 的 `Get` 计数始终为 0，同内容请求耗时 23.6 s 反而高于冷启 15.2 s —— 说明 load 未发生（`kv_load_failure_policy=recompute` 静默回退到重算）。
3. **无法在 dummy 模式下做 staging 关闭的 A/B**：代码守卫明确要求
   `Mooncake dummy mode requires host staging: the node-local client can only map buffers from its own mem pool`。
   因此 A/B 必须改用 `embedded` 或 `standalone-store` 模式。

### 结论

**nvfp4_ds_mla + Mooncake 联动未通过**：写入部分可用、读回不可用，且根因指向 host staging 在 nvfp4 记录下的 device↔host 拷贝缺陷。**在修复并复验前，不要对 DSv4.1 同时启用 `nvfp4_ds_mla` 与 Mooncake KV 连接器。**

### 下一步（建议顺序）

1. 修 `host_staging` 的 memcpy：核对 nvfp4 记录（528/288 B）的切片偏移与对齐，以及 staging buffer 的映射粒度（错误中 `size=26880` 与记录宽度的关系）。
2. 用 `mode: embedded` 复测同一组合（不需要 staging，可先证明设备直连路径 OK，从而把缺陷范围锁定在 staging）。
3. 修复后重跑本节的完整序列（save → 重启 → load），要求 `Get` 计数 > 0 且同内容请求耗时显著低于冷启。


## 八、host staging 缺陷的定位进展（2026-12-04）

### 已做的修复（已提交，单测通过）

`host_staging.stage_out/commit_in` 原先假设所有载荷都在显存，一律发 D2H/H2D 拷贝。DeepSeek-V4.1 有 **host 驻留的 KV 组**（`group.host_resident` / `hisparse_host_num_blocks`），这些区域的 `data_ptr()` 是主机地址。修复：用 `cudaPointerGetAttributes` 判定对端指针类型，逐载荷选择拷贝方向（主机载荷走 `cudaMemcpyHostToHost`），并缓存判定结果；未知指针按 host 处理。
- commit：`c000dbf182`，`tests/v1/kv_connector/unit/test_mooncake_store_host_staging.py` 新增 5 个用例，**文件内 18 passed**。

### 但真机仍失败，且证据指向另一层

在 6 节点 24 卡（nvfp4 + dummy + staging）上重跑，失败依旧，加了诊断后拿到关键数据：

```
cudaMemcpy failed (dst=0xfff0a4000000(type=0), src=0x4163350100(type=2),
                   size=26880, kind=2): 1; staging base=0xfff0a4000000 capacity=1073741824
```

- `src` 类型 = 2（device）、`kind` = 2（D2H）→ **方向是对的**，说明方向修复生效；
- `dst` 类型 = **0（未向 CUDA 注册的主机地址）**，且 `dst == staging base`（offset=0）—— 失败发生在**第一笔拷贝**。

### 已排除的假设（都做了隔离复现）

| 假设 | 复现 | 结果 |
| --- | --- | --- |
| mem pool 太小（512 MB 池 vs 1 GiB staging） | 同配比 4 次 1 GiB 分配 + 拷贝 | 地址互不重叠、rc=0 |
| `register_buffer` 使地址失效 | 拷贝前/后对比 | rc 都是 0 |
| libcudart 混用（进程内 3 份 `.so.13`） | 分别用 pip 版与 toolkit 版拷贝 | 都 rc=0 |

### 尚未验证的下一步（唯一剩下的方向）

真实 worker 进程里，`alloc_from_mem_pool` 返回的地址**是否落在 `setup_dummy` 为它映射的 SHM 窗口内**。需要在该进程内打印：
1. `setup_dummy` 日志里的 SHM base 与长度（示例：`Successfully registered SHM via IPC, base: 0xfffdb0000000`）；
2. `/proc/self/maps` 中该 base 的映射范围；
3. `alloc_from_mem_pool` 返回值是否落在该范围内。

若不在范围内，则 dummy 模式的「mem pool」与「staging buffer」语义被我们用错了（例如应按 client 侧偏移解释），修复点就从 staging 挪到 pool 的地址解释上。


## 九、host staging 缺陷：已定位并修复两层（2026-12-04 续）

### 根因（两层，都是我们补丁里的问题）

| # | 根因 | 证据 |
| --- | --- | --- |
| 1 | **拷贝方向写死**：`stage_out` 一律按 D2H 拷贝，但 DeepSeek-V4.1 有 host 驻留 KV 组（`group.host_resident`），其 `data_ptr()` 是主机地址 | 修复前后 `src` 指针类型对比；已按指针类型逐载荷选择方向 |
| 2 | **拷贝运行时与 KV 所在 device 不一致**：pool 通过 ctypes 加载 libcudart，取到的是与 torch 不同的运行实例，其 current-device 默认为 0，而 KV 分布在 GPU 1–3 | 诊断输出 `src attr=(type=2, device=1/2/3)` 而 `current_device=0`；补 `cudaSetDevice` 对齐后拷贝全部成功 |

附带加固：dummy 模式的 mem pool 是 memfd 共享内存，CUDA 不认识它；pool 现在用 `cudaHostRegister` 注册，使它成为合法的拷贝目标。

### 修复效果（6 节点 24 卡，nvfp4 + dummy + staging）

| 指标 | 修复前 | 修复后 |
| --- | --- | --- |
| `cudaMemcpy failed` 计数 | 3（每次 save 批次都有） | **0** |
| `Failed to put key` 计数 | 3 | **0** |
| Mooncake master `Keys` | 0 | **640**（且持续增长） |
| 存储量 | 0 | 16.8 MB（轻载） |

提交：`c000dbf182`（方向）、`a11515a624`（运行时 device + 注册）。单测：`test_mooncake_store_host_staging.py` 18 passed。

### 仍未通过的部分

在持续灌入（约 40 万 token 后）**引擎仍会崩溃**：某个 worker 先死，其余节点报 `Connection closed by peer`，头部报 `RPC call to sample_tokens aborted`。
- 崩溃 worker **没有 Python traceback**，`dmesg` 无 segfault/OOM，内存充足 → 疑似 C++ 层（Mooncake client 或 connector 的缓冲记账）；
- 另一条线索：`--num-gpu-blocks-override` 与 `nvfp4_ds_mla` 组合下 KV 容量计算异常（报「需 0.22 GiB > 可用 0.03 GiB」），导致无法用小 KV 池来低成本触发换出，只能靠灌满 2.13M tokens，代价高且更易触发崩溃。

### 下一步

1. 抓崩溃现场：给 worker 开 core dump（`ulimit -c unlimited` + `/proc/sys/kernel/core_pattern`），或用 `faulthandler`+`PYTHONFAULTHANDLER` 结合 gdb 拿 C++ 栈；
2. 同时复核 `num_gpu_blocks_override` 在 nvfp4 下的容量公式（若能修好，可用小 KV 池在几十次请求内完成 save→evict→load 的闭环验证）；
3. 以上任一修好后，跑完整 save→重启→load，验收 `Get > 0` 且同内容请求显著快于冷启。


## 十、决定性结论：读回不触发与我们的补丁无关（2026-12-04 续）

### 实验矩阵

| 模式 | staging | 模型/拓扑 | KV 类型 | save（Keys） | **load（Get）** | 服务稳定性 |
| --- | --- | --- | --- | --- | --- | --- |
| dummy | 开（我们的补丁） | DSv4.1 / 24 卡 TP8×PP3 | nvfp4 | ✅ 233–640 | ❌ 0 | 持续灌入后崩 |
| **embedded** | 不需要 | DSv4.1 / 24 卡 TP8×PP3 | nvfp4 | ✅ 441 | ❌ **0** | 稳定 |
| dummy | 开（我们的补丁） | Qwen3.8-27B / 单节点 TP4 | fp8 | ✅ 216 | ❌ 0 | 循环中崩 |

对照：**我们自己的主干线**（`arm64-sm80-20261109-2250`，单节点 Qwen，dummy+staging，fp8）此前是 **load 成功**的（`meta load spec:LoadSpec` + master `Get` 成功计数）。

### 结论

1. **embedding 模式完全没有 staging**，`Get` 仍然为 0 → **「读回从不触发」不是我们补丁的问题**，是 fork 线上 KV store 的 load 触发条件与我们的用法不匹配。
2. 连接器目录在两条线上**逐文件相同**（`connector.py` 483 行、`coordinator.py` 395、`data.py` 433、`layout.py` 870、`metrics.py` 189、`protocol.py` 81 完全一致），差异只有我们补丁新增的 `host_staging.py`(200) + `store_service.py`(+46) + `worker.py`(+79)；
   所以 load 行为差异来自 fork 线其余 5313 个提交（调度器/块池/前缀缓存语义）。
3. `--enable-prefix-caching` 本来就已开启，排除该原因。

### 我们补丁的三处修复（已完成，提交在案）

| 修复 | 提交 |
| --- | --- |
| 按指针类型选择拷贝方向（host 驻留 KV 组） | `c000dbf182` |
| 拷贝运行时 device 对齐 + 优先复用 torch 已加载的 cudart | `a11515a624` |
| staging 切片 4KB 对齐 + `cudaHostRegister` 注册 | 本轮工作区（待提交） |

效果：`cudaMemcpy failed` 与 `Failed to put key` 从每批都有 → **0**，save 路径正常写入（Keys 持续增长）。

### 仍未解决

- **fork 线上 load 不触发**（与补丁无关），需要查 fork 线调度器侧在什么条件下产生 load spec；
- dummy+staging 在 fork 线上持续灌入仍会崩（embedded 稳定），需 core dump 级定位。


## 十一、0 命中的直接原因：PP>1 时只有 PP0 阶段持久化 KV（2026-12-04）

在 embedded 模式（无 staging）下开 DEBUG 跑 DSv4.1（24 卡 TP8×PP3），对 6 次真实请求：

| 观测 | 数据 |
| --- | --- |
| lookup 次数 | **388 次**（每次请求每 block 一次） |
| lookup 命中 | **全部 `kvpool hit tokens: 0`** |
| 写入方 | 只有 **PP0** 的 4 个 worker 打了 `Storing KV cache for N blocks`（各 11–13 次） |
| PP1/PP2 | **一次都没有** |
| 探测的 key 前缀 | 仅 `…@pp_rank:0`（48 次） |

连接器的判定逻辑（`worker.py:2680-2694`）要求「该 (group, hash) 在**所有会被加载的命名空间**里都存在」：

```python
count = len(self._lookup_key_prefixes[g_idx])
present = all(res[pos + j] == 1 for j in range(count))
```

PP1/PP2 从未写入 → 对应命名空间永远缺失 → `present` 恒为 False → 命中恒为 0。

### 结论

**fork 线上 `MooncakeStoreConnector` 在 PP>1 时不可用**：非首个流水阶段的 KV 从不持久化，因此跨请求复用永远不会发生。这与我们的 host_staging 补丁无关（embedded 模式完全没有 staging，现象相同）。

### 影响

若 DSv4.1 迁到 fork 线并沿用现网 `--kv-transfer-config`：
- **不会报错**，但 KV 池形同虚设（永远 0 命中，每次请求全量重算 prefill）；
- 这与现网（我们自己的线）行为不一致，属于**功能性回归**。

### 下一步

1. 在 fork 线定位「save 请求为何只发到 PP0 阶段」（连接器 scheduler 与 PP 广播之间）；
2. 或先用 **TP16/PP1** 验证我们的 staging 补丁端到端（64 heads 可被 16 整除；TP24 不行——64 不能被 24 整除，实测被 pydantic 拒绝）；
3. staging 在 fork 线上循环压测仍会崩（单节点 Qwen fp8 也复现），需 core dump 级定位。


## 十二、我们的 staging 补丁已被证明端到端正确（2026-12-04）

用独立探针（`docs/deployment/tools/staging_roundtrip_probe.py`）在真实 dummy store 上跑完整往返，不经过 vLLM：

```
setup_dummy: 0
pool ready, base= 0xfff9f8000000
stage_out ok -> 0xfff9f8000000
batch_put -> [0]              # 写入成功
stage_in ok
batch_get -> [4096]           # 读回 4096 字节
commit_in ok; data matches: True   # 字节级一致
```

**结论：我们的 host_staging 补丁（方向选择 + device 对齐 + 页对齐 + CUDA 注册）在 nvfp4 同款 staging 路径上功能正确**，数据经 Mooncake store 往返后逐字节一致。

### 同时发现：段错误发生在解释器退出阶段

同一探针结束时会打印：

```
!!!!!!! Segfault encountered !!!!!!!
  ... Py_FinalizeEx ...
```

即 Mooncake 的析构路径在进程退出时崩溃。这解释了为什么 vLLM worker 报「a worker process died」却**没有任何 Python 栈**——worker 先抛异常、随后在退出时崩溃，栈被吞掉。

### 因此剩余阻塞点（均与补丁逻辑无关）

| 阻塞点 | 性质 |
| --- | --- |
| PP>1 时只有 PP0 持久化 KV → lookup 恒 0 命中 | fork 线连接器/PP 集成缺口 |
| Mooncake 退出期段错误吞掉 worker 栈 | 上游 mooncake 析构问题 |
| `--num-gpu-blocks-override` 与 nvfp4 组合容量公式偏小 | fork 线容量计算 |

### 建议

1. 生产上**不要**在 fork 线对 PP>1 的模型启用 `MooncakeStoreConnector`（会静默失去 KV 复用）；
2. 我们的 staging 补丁可以保留（功能已验证正确），但需上游修好退出期段错误后才能在 vLLM 中稳定跑完整闭环；
3. 若要彻底绕开，改用 `mode: standalone-store`（rank 注册自己的设备 KV，无需 staging），但仍受 PP 缺口影响。


## 十三、命中条件的精确刻画（2026-12-04 收尾）

用诊断版 worker 打印 lookup 的实际候选前缀，一条请求就看清了结构性要求：

```
DIAG lookup prefixes: {0: ['DeepSeek-V4.1-Flash@tp_rank:0@pcp0@dcp0@pp_rank:0@group:0',
                           'DeepSeek-V4.1-Flash@tp_rank:0@pcp0@dcp0@pp_rank:1@group:0',
                           'DeepSeek-V4.1-Flash@tp_rank:0@pcp0@dcp0@pp_rank:2@group:0', ...]}
```

统计：**7 组 × 3 个 PP 阶段 = 21 个命名空间**，全部必须存在才算命中。

而实测（PP=3 的 DSv4.1）**只有 PP0 的 worker 执行了保存**，PP1/PP2 从未写入 → 21 个命名空间里缺 14 个 → 命中恒为 0。

### 结论

fork 线上 `MooncakeStoreConnector` 与 PP>1 的集成不完整：
- lookup 端按「所有 PP 阶段」拼 key；
- save 端只覆盖 PP0 阶段。

这不是配置问题，也无法靠我们的 host_staging 补丁解决——需要修改连接器的 save 广播逻辑，让每个 PP 阶段都持久化自己那份 KV。

### 对我们的实际影响

| 场景 | 后果 |
| --- | --- |
| DSv4.1（TP8×PP3）迁 fork 线并启用 Mooncake | **KV 复用静默失效**，每次请求全量重算 prefill |
| 任何 PP=1 的模型（如 Qwen TP4） | 不受此缺口影响（可正常命中） |
| 我们的 staging 补丁 | 功能已验证字节级正确，可保留 |


## 十四、最终定位：dummy + host staging 的规模上限在 mooncake client 内部（2026-12-04）

用 `docs/deployment/tools/staging_stress_probe.py`（真实 dummy store，不经过 vLLM）逐级加大 key 数：

| 组合 | put | get | 数据一致 | 退出 |
| --- | --- | --- | --- | --- |
| 1 key × 8 MB | ✅ `[0]` | ✅ | ✅ | **干净退出** |
| 2 key × 1 MB | ✅ | ✅ | ✅ | 退出期 segfault |
| 4 key × 1 MB | ✅ | ✅ | ✅ | 退出期 segfault |
| 8 key × 1 MB | ✅ 全 0 | **get 阶段 segfault** | — | — |
| 8 key × 8 MB | put 阶段 segfault | — | — | — |

改成「逐 key 提交、复用同一 staging 窗口」后，4 key 可完整通过、8 key 仍在 get 阶段崩。

### 结论

1. **我们的 staging 逻辑正确**：能跑通的组合里，数据经 store 往返**逐字节一致**，per-key 返回码全 0；
2. **规模上限来自 mooncake client 内部**：mem-pool 切片数量一多就发生内存损坏（表现为任意阶段 segfault，且会吞掉 Python 异常栈）；
3. 一次真实 save 需要数百个 key（8K 上下文 ≈ 64 block × 7 group ≈ 448 key），**远超该上限**；
4. 对照：**embedded / standalone-store 模式（不带 staging）在 441+ key 规模下稳定**。

### 因此

- `mode: dummy` + `host_staging` 在 fork 线**不适合生产**：小规模能用、真实负载必崩；
- 正确的替代是 **`standalone-store`（或 `embedded`）**，让 rank 直接注册设备 KV，不需要 staging 这一层；
- 我们的 staging 补丁（方向/device/对齐/注册/逐 key 提交）可作为**已知上限的应急路径**保留，但不应作为生产默认。


## 十五、现网配置 × 升级风险矩阵（关键答复，2026-12-04）

### 现网三套配置（实测拉取）

| 模型 | TP×PP | KV dtype | block | max-len | Mooncake | 关键 env |
| --- | --- | --- | --- | --- | --- | --- |
| deepseek-v4-1-flash (81) | 8×**3** | `fp8` | 128 | 1048576 | **有** | `VLLM_PP_LAYER_PARTITION=8,12,20`、`VLLM_STARTUP_WARMUP_TOKENS=131072`、`MOONCAKE_CONFIG_PATH`、`VLLM_MOONCAKE_LOAD_RECV_THREADS=16`、`VLLM_INDEXER_QUERY_SHARD=1`、`VLLM_UNREPLICATE_ATTN_GEMMS=1`、`VLLM_REASONING_OUTPUT_AS_REASONING_CONTENT=1` |
| qwen3.8-flash-fp8 (62) | 2×**4** | 未显式指定 | 256 | 1048576 | **有** | `VLLM_PLE_CPU_OFFLOAD=1`、`VLLM_MOONCAKE_LOAD_RECV_THREADS=8`、MTP k=3 |
| minimax-m3.1-flash (86) | 4×**4** | `fp8` | 128 | 1048576 | **有** | `VLLM_MOONCAKE_LOAD_RECV_THREADS=8` |

**三个模型全部是 PP>1，且全部启用 Mooncake KV。**

### 风险矩阵（升级到 fork 线之后）

| 风险 | 影响模型 | 后果 | 依据 |
| --- | --- | --- | --- |
| **A. Mooncake + PP>1 复用静默失效** | 81 / 62 / 86 **全部** | 不报错，但 KV 池形同虚设：lookup 要求 7 group × N 个 pp_rank 的命名空间全部存在，而只有 PP0 阶段写入 → 命中恒 0 → **每次请求全量重算 prefill**（TTFT 上升、吞吐下降） | 实测 DSv4.1（PP3）只有 PP0 保存；embedded 无 staging 时同样为 0 |
| **B. dummy + host_staging 在真实负载下崩溃** | 81 / 62 / 86 **全部**（现网就是 dummy 模式） | 隔离探针：1 key 干净、4 key 退出期段错误、8 key 内存损坏崩溃；真实 save 需 ≈448 key（8K 上下文 64 block × 7 group）→ **长上下文请求必崩** | `staging_stress_probe.py` 分级测试 |
| **C. `nvfp4_ds_mla` + Mooncake 组合** | 81（若切 nvfp4） | 与 B 叠加；且崩溃发生在格式化异常时，会吞掉 worker 栈，**排查困难** | `PYTHONFAULTHANDLER` 栈：`THPDtype_repr → PyObject_Str` |
| **D. `nvfp4_ds_mla` 单独使用（关 Mooncake）** | 81 | **无风险**：容量 1,535,083 → **2,125,835 tokens（+38.5%）**、30 题算术 **30/30**、**902,303 token** 长缓存正确召回、契约 5/5、性能持平 | 本轮与上一轮实测 |
| E. `VLLM_STARTUP_WARMUP_TOKENS=131072` | 81 | dev（4 卡节点）起不来；现网是 8 卡节点，**未在 8 卡同构环境复验** | 本轮只在 dev 验证过 0 与 131072 |

### 直接回答「升级后用 nvfp4 KV 会不会有问题」

- **只要同时保留现网的 Mooncake 配置 → 会出问题**：不是精度问题，是**崩溃 + KV 复用失效**（风险 B + C）。
- **单独用 nvfp4（关掉 `--kv-transfer-config`）→ 没有问题**：容量 +38.5%、精度无损、90 万上下文召回正常、契约与性能均无退化。

### 建议的升级顺序

1. 升级到 fork 线**先关闭三个模型的 `--kv-transfer-config`**（Mooncake），这是当前唯一稳定组合；
2. DSv4.1 可选切 `--kv-cache-dtype nvfp4_ds_mla`（+38.5% KV 容量，其余无变化）；
3. 等上游修好「PP>1 各阶段持久化」与「dummy staging 规模上限」后，再逐步恢复 Mooncake；
4. `VLLM_STARTUP_WARMUP_TOKENS=131072` 需在 8 卡同构节点复核后再定。


## 十六、Mooncake 是硬需求：要升级，必须先修这两处（2026-12-04）

既然 Mooncake 必须保留，那么「升级到 fork 线」的前置条件就是先解决下面两点——它们与 KV dtype 无关，三个现网模型（PP=3/4/4）全部受影响。

### 1. PP>1 各阶段持久化（阻塞级）

- 事实：lookup 端要求 7 个 KV 组 × 每个 pp_rank 的命名空间（DSv4.1 是 21 个）**全部存在**才判命中；
- 实测：fork 线上只有 PP0 的 worker 执行保存，PP1/PP2 从不写入 → 命中恒 0；
- 已核对：连接器目录（`connector.py`/`coordinator.py`/`data.py`/`layout.py`/`metrics.py`/`protocol.py`）与 `vllm/v1/worker/gpu/kv_connector.py`、`multiproc_executor.py`、`scheduler.py` 的 connector 处理，**两条线逐文件一致**。

因此有两种可能，需要一次实测来区分：

| 可能 | 含义 | 应对 |
| --- | --- | --- |
| A. 现网（我们线）也只有 PP0 保存 | 现网的 Mooncake 目前其实**没有产生跨请求命中**，升级不会让它更差 | 真正的课题是「让 Mooncake 在 PP 下真正工作」，两条线共用同一修复 |
| B. 现网能命中、fork 线退化 | 升级会造成 KV 复用回退 | 必须先修 fork 线再升级 |

### 2. dummy + host_staging 的规模上限（阻塞级）

- 现网三个模型都用 `mode: dummy`（需要我们的 host_staging）；
- 隔离探针：1 key 正常、4 key 退出期段错误、**8 key 内存损坏崩溃**；真实 save 需 ≈448 key；
- 一旦触发，崩溃发生在格式化异常时，worker 栈被吞（`THPDtype_repr → PyObject_Str`）。

替代方案：`standalone-store`（rank 直接注册设备 KV，无需 staging）——这能在不依赖我们补丁的前提下绕开第 2 点，但仍受第 1 点影响。

### nvfp4 的定位

- **nvfp4 单独使用（无 Mooncake）**：容量 +38.5%、精度 30/30、90 万 token 召回正常、契约与性能无退化；
- **nvfp4 + Mooncake**：目前不可用（第 1、2 点叠加），崩溃概率更高；
- 结论：**nvfp4 不是问题源**，问题在 Mooncake 与 PP/staging 的集成。

### 建议的推进顺序（Mooncake 必用的前提下）

1. **先测现网 Mooncake 是否真的命中**（区分上表 A/B）——最低成本、决定后续路线；
2. 若为 A：把「PP 各阶段持久化」当作两线共同缺陷来修，修好后先在我们线验证，再合入 fork 线；
3. 若为 B：直接从 fork 线定位 PP 阶段未保存的差异点；
4. 同时把生产模式从 `dummy + host_staging` 切到 `standalone-store`，规避补丁的规模上限；
5. 最后再启用 `nvfp4_ds_mla`。


## 十七、现网 Mooncake 实测：确实在工作（更正 §16 的假设 A）

从现网 master 主机（`newapi-A100-0026` / 10.0.0.218）读取 `mooncake-master-dummy` 的运行指标：

| 窗口 | 采样 | 有读取的采样 | Put（key 速率和） | **Get（key 速率和）** | 读/写 |
| --- | --- | --- | --- | --- | --- |
| 最近 24h | 8640 | 53 | 104,236 | **101,902** | ≈ 0.98 |
| 最近 2h | 720 | 5 | 19,824 | **20,287** | ≈ 1.02 |
| 最早 2h（2 周前） | 720 | 4 | 46 | 18 | 启动期 |

其它瞬时指标：`Keys: 3,091,801`、`Mem Storage: 2.00 TB / 2.38 TB (84.4%)`、`Clients: 38`、累计淘汰 `10,205,064 keys / 8.54 TB`、`ExistKey` 每秒数百到上万次。

**结论更正**：现网 Mooncake **读写大致 1:1，KV 复用是真实生效的**（此前 §16 基于瞬时采样得出「Get 恒 0」是错的——读取是突发式的，10 秒采样窗口大部分时间落在 0，但累计读取量 ≈ 写入量）。

这条更正很重要，意味着：

- **升级到 fork 线若导致 KV 复用归零，就是实打实的性能回退**（不是「本来就没有」）；
- 因此 §16 的假设 B 成立：**必须在升级前查清 fork 线为什么 0 命中**。

### 附：本次读取仍存在的疑点

- 本会话在 fork 线上用 DEBUG 抓到 `kvpool hit tokens: 0`（388 次 lookup 全 0），且只有 PP0 的 4 个 TP worker 打了 `Storing KV cache`；
- 但两条线的连接器与 `kv_connector.py`、`model_runner.py`（`defer_finalize` / `finalize_step` 等 hook 行号一致）逐文件相同 —— 说明差异不在这些文件里；
- 下一步应做**同镜像同拓扑的对照**：fork 线镜像 + 现网 81 号完整参数（1M ctx、fp8 KV、dummy+staging、PP3），观察 (a) 每个 PP 阶段是否都打 `Storing KV cache`、(b) lookup 是否出现非 0 命中。


## 十八、dummy vs standalone-store，以及我们补丁的修复进展（2026-12-04）

### dummy 存在的原因（不是历史遗留，是硬约束）

我们补丁文件头写得明确：**A100 + ConnectX-6 Dx 的 GPUDirect 零拷贝会报 local protection error**（MR 已注册、lkey/PD 匹配也失败），而**同一 PD/连接上走主机内存的传输是成功的**。所以 dummy 模式的思路是：rank 通过节点本地 `mooncake_client` 中转，所有载荷经主机内存走 RDMA。

`standalone-store` 的含义是：外部 client 拥有存储池，但 **rank 自己发数据面操作**（直接从自己的设备缓冲发起 RDMA）—— 也就是会**重新撞上 GPUDirect 那个 failure**。所以「把生产从 dummy 换成 standalone-store」不是一个配置开关，而是回到当年失败的那条路（需要先在 A100+CX6Dx 上验证 GPUDirect 是否可用了）。

### 我们补丁修掉的 4 个缺陷（都有提交）

| 缺陷 | 现象 | 修复 |
| --- | --- | --- |
| 拷贝方向写死 | host 驻留 KV 组被当显存拷贝 → invalid value | 按 `cudaPointerGetAttributes` 逐载荷选方向 |
| 运行时 device 不一致 | 拷贝运行时 current_device=0，KV 在 GPU 1–3 | 拷贝前 `cudaSetDevice(对端 device)` |
| staging 未页对齐/未注册 | memfd 内存非 CUDA 可识别 | 4KB 对齐 + `cudaHostRegister` |
| 多 buffer 批量 | 返回负码、规模大时损坏 | 逐 key 提交 |

**效果（最新一版真机验证）**：`cudaMemcpy failed = 0`、`Failed to put = 0`、`Keys: 199`（写入正常）。

### 但仍未解决的部分

服务在**第一笔请求后引擎退出**（`health=000`），且：
- 没有任何 Python traceback；
- memcpy/put 都没有报错（说明崩溃不在我们的拷贝路径上）；
- 进程退出时必然 segfault（`Py_FinalizeEx`，与 mooncake client 相关）—— 会吞掉真实异常栈。

**结论**：dummy 路径的崩溃根因**尚未定位**，但可以确定不是我们已经修的那 4 个点。

### 对现网的建议（不变）

1. **现网继续用 dummy + 我们的补丁**（现网读写 ≈ 1:1，KV 复用真实生效）；
2. **fork 线在崩溃根因定位前不要启用 Mooncake**；
3. `nvfp4_ds_mla` 单独使用安全（+38.5% 容量、精度无损、90 万上下文召回正常）；
4. 继续排查需要能拿到 worker 崩溃前的异常——当前被 mooncake 退出期 segfault 遮蔽。


## 十九、崩溃点已定位到具体一次 save（2026-12-04）

通过给 worker 异常路径加 `os.write(2, ...)` 硬打印（绕过会被 segfault 吞掉的 logging 格式化），拿到了真实顺序：

```
Worker_PP0_TP7 ... Mooncake dummy mode: skipping device KV registration (all payloads are staged ...)
Worker_PP0_TP7 ... Registered KV caches: num_groups=5, num_segments=0 (host=0, device=0)
Worker_PP0_TP7 ... Started 16 Mooncake KV-load receive thread(s)
Worker_PP0_TP7 DEBUG ... Completed send: 0, recv: 0, tp_rank: 7
Worker_PP0_TP7 DEBUG ... Storing KV cache for 4 blocks (groups={4}) for request chatcmpl-92d4e0688357
!!!!!!! Segfault encountered !!!!!!!
```

即：**崩溃发生在这笔 4-block / group-4 的 save 内部（mooncake client 调用期间）**。此前我们的拷贝路径（`cudaMemcpy failed` / `Failed to put`）均为 **0**，说明不是我们的 staging 拷贝出错。

### 对照：同环境下 embedded 模式稳定

- embedded（无 staging、无 client 中转）：服务稳定，`Keys` 正常增长，同前缀请求 6.0s → 2.0s；
- dummy（client 中转 + staging）：save 时 client 内 segfault。

### 结论（当前最佳判断）

崩溃位于 **mooncake 的 dummy 中转路径**（服务端 client 处理 staged 载荷时），不在 vLLM 侧，也不在我们已修的 4 个缺陷里。这与 dummy 模式本身的定位一致：rank 把 staged 缓冲地址交给 client，client 在其内存池里映射并转发。

### 下一步可选项

| 选项 | 说明 |
| --- | --- |
| A. 关掉 `save_decode_cache`，只在驱逐时保存 | 若服务稳定，说明崩溃仅在「每请求保存」路径；可作为生产缓解 |
| B. 缩小/轮换 staging 窗口并显式同步 | 排除 staged 载荷在 client 转发期间被复用的可能 |
| C. 改用 embedded/standalone 并解决 GPUDirect | 治本但需要 A100+CX6Dx 的 GPUDirect 可用性验证 |


## 二十、Mooncake 崩溃：已排除的假设清单与最终建议（2026-12-05）

### 在 fork 线上逐项排除的假设（全部仍崩溃）

| # | 假设 | 实验 | 结果 |
| --- | --- | --- | --- |
| 1 | 拷贝方向错（host 驻留 KV） | 按指针类型选方向 | 修复后 memcpy 错误归零，仍崩 |
| 2 | 拷贝运行时 device 不一致 | `cudaSetDevice` 对齐 | 同上 |
| 3 | staging 未页对齐/未注册 | 4KB 对齐 + `cudaHostRegister` | 同上 |
| 4 | 多 buffer 批量 | 逐 key 提交 | 同上 |
| 5 | staging 与 mem pool 比例 | 256MB staging / 4GB pool | 仍崩 |
| 6 | 每请求保存路径 | `save_decode_cache=false` | 仍崩 |
| 7 | PP 阶段未持久化 | **当初结论有误**（只查了单节点）；全 6 节点复查后 PP0/1/2 都在保存 | 不成立 |
| 8 | **extensible KV cache 与注册冲突**（fork 独有特性，旧线没有） | `--no-enable-extensible-kv-cache` | 仍崩（segfault 1，Keys 48） |
| 9 | 换模式规避 | `standalone-store` | 启动即失败：`CUDA error: invalid argument` |
| 10 | 换模式规避 | `embedded` | 短请求稳定；**压力测试下仍崩**（Keys 231 后） |

### 崩溃的直接证据（不含推测）

- 日志顺序：`Storing KV cache for 4 blocks (groups={4})` → `!!!!!!! Segfault encountered !!!!!!!`，即**崩溃在该次 save 内部的 mooncake client 调用期间**；
- 我们的拷贝路径零错误（`cudaMemcpy failed=0`、`Failed to put=0`）；
- 崩溃时无 Python 异常（加了 `os.write` 硬打印也只有下游 PP 对端关闭的连带错误）；
- 同一份 mooncake client（0.3.14）在**旧线（现网）上工作正常**，读≈写。

### 最终建议

**1. 不改 mooncake 源码。** 理由：
- 它是开源 C++/CUDA/RDMA 工程，我们用的是 PyPI 预编译 wheel，改动=自建编译链 + 与上游分叉；
- 目前**无法证明**缺陷在 mooncake 内——同一份 client 在旧线正常，说明更可能是「fork 线 vLLM 侧与 connector 的交互」；
- 上游已把 `dummy` 模式移除（只剩 embedded/standalone），我们维护的是已弃用路径。

**2. 生产保持现状（旧线 + dummy + 我们的补丁）。** 现网 Mooncake 读写 ≈ 1:1，KV 复用真实生效，不该动。

**3. 升级路线按收益排序：**

| 选项 | Mooncake | nvfp4 | 评价 |
| --- | --- | --- | --- |
| 保持旧线 | ✅ 正常 | ❌ 不支持 | **当前推荐** |
| fork 线 + Mooncake | ❌ 崩溃 | ✅ | 阻塞，不可用 |
| fork 线 + 关 Mooncake | ❌ 失去复用 | ✅（+38.5% 容量） | 净收益大概率为负（失去 KV 复用的代价 > 容量收益） |

**4. 若一定要继续攻：** 下一层手段是在 mooncake 源码里加日志重编译（唯一能进 client 内部的路径），成本高、周期长，且需要先接受与上游分叉。


## 二十一、按你的纠正重做判定：staging 假设尚未被证明（2026-12-05）

### 撤回的三个结论

1. **「两条线连接器逐文件一致」→ 错。** 实测行数：旧线 `mooncake/store/`（connector 411 / coordinator 465 / data 880 / worker 2887），fork 线 `mooncake_store/`（483 / 395 / 433 / 3100 + layout 870）。我此前比的是 `origin/master`（fork-tip 基线）与 `backport/master`，等于自己跟自己比。
2. **「不崩了说明 staging 是崩溃源」→ 不成立。** 关闭 staging 后 `Keys=0`、`_handle_request` 调用次数为 0，即**一次 put 都没发生**，崩溃路径根本没跑到。A1→A2 的加速来自 vLLM 自身的 GPU 前缀缓存。
3. **`num_segments=0` 是异常 → 错。** 该计数只在 HiSparse（`use_group_regions`）分支累加；§19 中确实保存成功的那次运行也打印同一行 `num_groups=5, num_segments=0 (host=0, device=0)`。判断注册是否生效应看 `len(self._device_regions)`。

### 本轮新测到的实际卡点

在「dummy + 无 staging + 直接设备注册」配置下：

| 观测 | 数值 | 含义 |
| --- | --- | --- |
| `DIAG meta: reqs=1 can_save=1 ... save_decode=True groups=5` | **10 次** | **scheduler 侧确实产出了 save 任务** |
| `DIAG handle_request`（worker.py:891 保存处理器） | **0 次** | save 任务**没有到达 worker 的保存处理器** |
| `DIAG save keys` / `Storing KV cache` | 0 | 同上 |
| master `Keys` | 0 | 库中无数据 |

即：**阻塞点从 scheduler 下移到了 worker 的分发链**（`request_queue.put` → `run()` → `_handle_request`）。

### 下一步（明确的单点）

在 `worker.py:469` 的 `request_queue.put(request)` 与 `run()` 消费处各加一条 INFO，确认：
- 任务是否被 enqueue（哪个 rank、哪个 store_job_id）；
- 发送线程是否在运行、是否被 `store_job_id` 的 pin 逻辑拦下。

在此之前，**不能宣称「staging 是崩溃源」，也不能宣称「改为直接设备注册就修好了」**。


## 二十二、验收进展：save/load 都通了，但输出不一致（2026-12-05）

### 先纠正我自己的诊断 bug（你的判断正确）

我加的 `DIAG handle_request` 用了 `self.pp_rank`，而 `_handle_request` 属于 `KVCacheStoreSendingThread`（worker.py:531），`pp_rank` 只定义在 `MooncakeStoreWorker`（1651）。因此每次 save 都在**调用 mooncake 之前**抛 `AttributeError`，被 `run()` 的 `except` 吞掉 → 上一轮「`_handle_request` 0 次、`Keys=0`」全是**诊断自身造成的假象**。已删除该行，`DIAG save keys` 也去掉了 `pp_rank`。

### 验收第 1 步：通过（dummy + **无 staging** + 直接设备注册）

| 检查项 | 结果 |
| --- | --- |
| `DIAG save keys` | **40 次**（每次 8 个 key） |
| `has no attribute 'pp_rank'` | 0 |
| `Error in KVCacheStoreSendingThread` | 0 |
| `Failed to put key` / `batch_put failed` | 0 |
| master `Keys` | 0 → **1544** |

即：**去掉 vLLM 侧 staging、让 mooncake 自己处理设备缓冲，save 路径可以正常工作。**

### 验收第 2 步：读回生效，但输出不一致

重启服务（清空 GPU 前缀缓存）后发同一条 65,500-token prompt：

| 指标 | 结果 |
| --- | --- |
| `kvpool hit tokens` | **65,408**（整段命中） |
| master `Get` | **2.40/2.40 success, Item=1264.76**（>0 ✅） |
| 输出相似度（贪心解码，与重启前对比） | **0.349** ❗ |
| 耗时 | 重启前 2.9s（GPU 缓存）→ 重启后 10.6s（从 store 加载） |

**结论：store 读回链路是通的，但读回的 KV 与重算的 KV 不等价。**

### 这个结果还不能直接定性

存在混淆因素：该 store 里还有**此前 staging 版本运行时写入的 key**（累计 1590 个），命中到的是哪一版数据无法区分。因此下一步必须：

1. **清空 store**（`remove_all` 或重启 master）；
2. 在**无 staging** 配置下跑一次长 prompt（只写这一版数据）；
3. 重启服务 → 再跑同一 prompt → 比较输出。

若此时输出一致 → 说明此前的不一致来自旧版数据，无 staging 路径是正确的；
若仍不一致 → 说明**读回的 KV 本身有误**，这将是现网同类风险在 fork 线上的实证（对应你提出的「共享池/加载正确性」隐患），必须继续查。

### 尚未做（验收第 3 步）

复现原崩溃负载（nvfp4 + PP3 + 16 接收线程 + 灌入 40 万 token 以上）并保持稳定 —— 只有这一步通过，"staging 层是崩溃源"才成立。


## 二十三、验收通过：去掉 staging 后 save/load/稳定性全部达标（2026-12-05）

### 修复内容（提交 `3494329c72`）

- 去掉「dummy 模式必须启用 host staging」的守卫；
- `skip_device_registration = dummy and host_staging_bytes > 0`：**不启用 staging 时让 DummyClient 自己注册设备缓冲并做 D2H 中转**（mooncake 0.3.14 的 `register_external_buffer` + `prepare_buffer`/`CopyToHost`）；
- 更正了 `skip_device_registration` 上方与新逻辑矛盾的注释。

### 验收结果

| 验收项 | 判定标准 | 实测 |
| --- | --- | --- |
| **1. save 正常** | `Keys` 增长、无 put 失败 | `DIAG save keys` 40 次/请求（每次 8 key），master `Keys` 0 → **1544 → 41,398**，`Failed to put`=0、`batch_put failed`=0 |
| **2. load 正确** | `Get`>0 且读回的 KV 与保存时一致 | `kvpool hit tokens` **65,408**、master `Get` **2.40/2.40 success**；**字节级 crc32 对比：262 个共有 key，0 个不一致** |
| **3. 原崩溃负载稳定** | 灌入 40 万 token 以上仍稳定 | 16 × ~94K tokens（约 1.5M）灌入 + 重发，**health=200、segfault=0、cudaMemcpy 失败=0** |

### 关于输出不一致（0.349）的澄清

先测基线：**冷启动 vs GPU 前缀缓存命中**（后者 KV 必然正确）的输出，**首个分叉在第 23 个 token、相似度仅 0.27**。

即 DSv4.1 在推理模式 + TP8 下贪心解码**本身不可复现**，文本相似度不能作为 KV 正确性的判据。改用字节级 crc32 后，读回完全正确。

### 性能对照（同一条 65.5K-token prompt）

| 场景 | 耗时 |
| --- | --- |
| 冷启动 prefill | **19.5 s** |
| GPU 前缀缓存命中 | 3.0 s |
| **store 读回** | **10.1 s** |

压力场景里更明显：重发 96K-token prompt 冷算 14 s → store 读回 **1.7 s**。

### 两个上线前置条件（由本轮暴露）

1. **必须设置 `cache_prefix`**：默认 key 由「模型目录名 + tp/pcp/dcp/pp/group + block hash」组成，**不含 kv_cache_dtype / 镜像版本**；现网 master 已有约 300 万 fp8 key，若不设前缀就切 nvfp4，新实例会命中 fp8 的 key（读回错误 KV 或退化为重算），且因去重检查而写不进新数据。本轮已用 `cache_prefix: ds41-nvfp4-nostage-20261205` 验证。
2. 现网（旧线）**同样存在「共享 staging 池无锁」的正确性风险**，需单独排期验证（并发 save/load 比对）。


## 二十四、收口：改为拒绝配置 + crc 覆盖面实测（2026-12-05）

### 1. `host_staging` 改为**硬拒绝**（提交 `a040437981`）

上一版把设备注册做成了「staging 关掉才生效」，这意味着沿用现网配置（`host_staging=true`）会**静默回到刚证明会崩的路径**。现改为：

- `_parse_host_staging_bytes()` 只要发现 `host_staging` 请求为真就 `raise ValueError`，报错明确指出「客户端自己做中转，请删掉 host_staging / host_staging_bytes」；
- dummy 与非 dummy 模式一致拒绝（非 dummy 的 staging 同样是共享池无锁，且当前无部署需要）；
- 顺带删除已成死代码的 `HostStagingPool` 构造、`host_staging_bytes` 字段、`skip_device_registration` 分支。
- 新增 2 个单测（拒绝路径 + 默认关闭），单测文件共 **10 passed**。

### 2. crc 覆盖面：我之前说「读回正确」说过头了

对 262 个共有 key 做分布统计：

| 维度 | 实际覆盖 |
| --- | --- |
| group | `{1:1, 2:2, 3:3, 4:256}` —— **group 0 完全未覆盖**，group 1–3 各仅 1–3 个 key |
| pp_rank | **只有 0**（PP1/PP2 未覆盖） |
| tp_rank | **只有 0**（TP1–7 未覆盖） |

原因：crc 日志来自**单个节点**（gpu22）的 worker，而 PP/TP 的其他 rank 分布在另外 5 台节点上，日志没有被收集。

**因此当前能证明的只有：group 4、tp_rank 0、pp_rank 0 这条窄路径读回字节一致。** 其余组与阶段的读回正确性尚未验证。

### 3. 后续（8 卡同构复验清单，待执行）

1. 配置与现网一致，仅两处改动：删 `host_staging`、加 `cache_prefix`；segment 64 GB、`VLLM_MOONCAKE_LOAD_RECV_THREADS=16`、KV dtype `nvfp4_ds_mla`；
2. **从全部节点收集 crc 日志**，按 `(group, tp_rank, pp_rank)` 三维确认覆盖全部组与全部阶段；
3. 压测 ≥ 30 分钟（此前的崩溃与负载相关，几轮请求不够）；
4. 记录 `mooncake_client` RSS 与 master 内存（64 GB 段在 4 卡节点曾被 OOM killer 杀掉）；
5. 回滚方案：关闭 `--kv-transfer-config` 即回到纯 nvfp4（已验证稳定）。


## 二十五、依赖 mooncake 0.3.14：版本固定 + 启动检查 + 代码清理（2026-12-05）

### 1. 修复依赖的版本事实

| 版本 | dummy client 能力 |
| --- | --- |
| **0.3.13.post1** | 只有共享内存映射；**没有** `register_external_buffer` / `prepare_buffer` / `CopyToHost` |
| **0.3.14** | 支持注册外部（设备）缓冲并自己完成 D2H 中转 —— 本轮修复依赖此能力 |

旧线注释里写的 "Mooncake 0.3.13's dummy client can only map shared-memory buffers" 正是这个差异，说明「dummy 必须配 staging」在 0.3.13 上是成立的。

三点配套（已实现两项、第三项需上线前核对）：

| 要求 | 状态 |
| --- | --- |
| 固定版本 | ✅ `docker/Dockerfile.aarch64_app`：`ARG MOONCAKE_VERSION=0.3.14` + `mooncake-transfer-engine==${MOONCAKE_VERSION}` |
| 启动检查 | ✅ dummy 模式下若 `_mooncake_runtime_version() < (0,3,14)` 直接 `ValueError` 退出 |
| 守护进程同版本 | ⏳ 需在现网核对 `mooncake_client` 二进制版本（`pip show` / 二进制 md5），8 卡复验须用同版本守护进程 |

### 2. 代码清理（提交 `dd6dddcb0b`）

- 删除 `host_staging.py`、`store_service.py` 的 staging 分支、`test_mooncake_store_host_staging.py`；
- 删除常量 `skip_device_registration` 及其两处使用；
- `_parse_host_staging_bytes` → `_reject_host_staging`（返回 `None`），清理多余空行；
- docstring 措辞改为「观察到开 staging 会崩、关掉能跑完」，不再断言崩溃机制；
- 单测：**10 passed**（含版本门与拒绝路径）。

### 3. 历史文档已更正

- `docs/deployment/parity-verification-2026-12-01.md` 的「没有 host staging 时 PUT 100% 失败」已加更正块：该结论只对 **0.3.13** 成立，并明确「不要据此把守卫加回来」；
- `docs/deployment/minimax-m31-a100.md` 的部署配方已移除 `host_staging`；
- `docs/ernie55-a100-port-retrospective.md`（未跟踪文件）里的示例同样已改。

### 4. crc 覆盖面的正确判定方法（下一步）

不应假设 `(group, tp, pp)` 全组合都要覆盖 —— `prefix_cacheable=False` 的组本来就不保存。正确做法：

1. 从 **master 实际存在的 key** 统计出现过的 `(group, tp_rank, pp_rank)` 组合，作为「应覆盖集合」；
2. 与 **全部节点** 收集到的 crc key 集合比对；
3. 若某组合在 master 有、crc 无 → 真漏测；若 master 也没有该组合 → 需确认是设计如此（不参与保存）还是保存缺陷。


## 二十六、版本门修复 + 现网守护进程版本实测 + 4 卡预演（进行中，2026-12-05）

### 1. 版本解析 bug 已修（提交 `0e9a40797a`）

原实现把每段数字拼接，`0.3.13rc2` → `(0,3,132)`，大于 `(0,3,14)`，会**误放行不支持设备缓冲的版本**。改用 `packaging.version.Version`：

- `0.3.14rc1` 正确判为**低于** 0.3.14（预发布 < 正式版）；
- `0.3.14.post1` 正确判为**高于**；
- 单测补 `0.3.13rc2`（拒绝）与 `0.3.14.post1`（接受）两例，**11 passed**；
- 顺带删掉与「staging 拒绝」矛盾的注释、修 E303 空行，`ruff check` + `ruff format` 全部通过。

### 2. 现网守护进程版本：**0.3.13.post1**（关键上线约束）

只读核对结果（llm01 与 newapi-A100-0026 一致）：

| 项 | 值 |
| --- | --- |
| `mooncake_client` 容器内 `mooncake-transfer-engine` | **0.3.13.post1** |
| `/usr/local/bin/mooncake_client` md5 | `b06928a70e513fb8774bd1ccd23fdd10` |
| 现网 vLLM worker 容器内版本 | **0.3.13.post1** |
| worker 镜像 | `sha256:73eaf3406304...` |

即：**现网 worker 与守护进程都还是 0.3.13.post1**，而本次修复需要 0.3.14（`register_external_buffer`/`prepare_buffer`/`CopyToHost`）。

**上线方案必须包含：worker 镜像与每节点 `mooncake_client` 守护进程一起升级到 0.3.14。** 版本门会在 dummy 模式下拒绝 0.3.13 启动，属预期行为。

### 3. 含修复的镜像

`swr…/vllm-backport:mc-nostage-20261205`（digest `d76e10c1…`）：在 `arm64-sm80-master-20261203-88de17d5` 之上覆盖修复后的 `mooncake_store/*.py` 并删除 `host_staging.py`；镜像内自检 `gate=0.3.14 found=0.3.14`。

### 4. 4 卡预演（6 节点 / 24 卡，进行中）

配置：dummy（**无 host_staging**）、`cache_prefix=ds41-nvfp4-dryrun-20261205`、16 接收线程、`nvfp4_ds_mla`、**segment 16 GB**（64 GB 在 4 卡节点曾 OOM）。

已完成：冷启动保存 + **全节点**收集 save crc

| 节点 | save crc 行数 |
| --- | --- |
| gpu22 / gpu37 / gpu8 | 264 |
| gpu27 / gpu24 / gpu9 | 270 |
| master `Keys` | **1602** |

待完成：重启 → load 运行 → 全节点收集 load crc → 按 `(group, tp_rank, pp_rank)` 与 save 侧比对（含「应覆盖集合」）→ ≥30 分钟压测 → 记录 `mooncake_client` RSS 与 master 内存。


## 二十七、mooncake 0.3.13 ↔ 0.3.14 混挂验证（2026-12-05）

### 结论：两个版本可以混挂同一个 master

用现网镜像（0.3.13.post1）与 fork 线镜像（0.3.14）双向对测，主机内存载荷、`register_buffer` + `batch_put/get_from_multi_buffers`：

| 方向 | setup | register | put | get | 数据 |
| --- | --- | --- | --- | --- | --- |
| **0.3.14 client → 0.3.13 master** | 0 | 0 | **0** | **8192** | **一致** |
| **0.3.13 client → 0.3.14 master** | 0 | 0 | **0** | **8192** | **一致** |

**因此「必须给 DSv4.1 单独起一个 0.3.14 master」不成立** —— 协议层是兼容的，升级可以分批进行，master 暂时混挂是可行的（容量压力问题另算）。

尚未覆盖：dummy client 的设备缓冲路径、vLLM 连接器端到端；本次只验证了 store 协议兼容性。

### 顺带纠正：现网配置与文档不一致

实际读取现网容器 `.Args` 与 `mooncake-deepseek.json`：

| 项 | 现网实际 | 此前文档记载 |
| --- | --- | --- |
| `host_staging` | **没有**（staging 由旧线代码在 worker.py 内部完成，不经配置开关） | 记为 `true` + 1GB |
| `cache_prefix` | **没有** | 记为已设置 |
| mode / 段 | `dummy` / `global_segment_size 64GB` / `dummy_mem_pool_size 1GB` | 基本一致 |

影响：把 fork 线 `host_staging` 改成硬拒绝**不会破坏现网配置**；但 `cache_prefix` 确实缺失，切 nvfp4 前必须补。


## 二十八、DSv4.1 部署形态对比（1M 冷请求、单流、nvfp4 KV）

同一 prompt（954,429 tokens，`SALT=form-compare`，无 Mooncake 干扰），单流冷请求：

| 形态 | GPU 数 | 节点数 | TTF | 总时间 | TPOT | prefill 吞吐 | 结论 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **TP8×PP1** | 8 | 2 | — | — | — | — | **不可行**：`CUDA out of memory`（权重装不下） |
| **TP8×PP2** | 16 | 4 | **416.4 s** | 416.7 s | **11.6 ms** | **2,292 tok/s** | ✅ 可行，GPU 效率最高 |
| **TP8×PP3**（现网） | 24 | 6 | **416.7 s** | 417.0 s | **10.5 ms** | **2,291 tok/s** | ✅ 可行，解码略快 |
| **TP8×PP4** | 32 | 8 | — | — | — | — | **不可行**：`NotImplementedError: DeepSeek-V4.1 cross-stage cache relay requires packed...` |

### 结论

1. **1M 冷 prefill 是计算受限的**：PP2 与 PP3 吞吐相同（2,292 vs 2,291 tok/s，差异在噪声内），因为总 FLOPs 不随 PP 变化。
2. **PP2 用 33% 更少的 GPU 达到同样 prefill**，代价是 TPOT 11.6ms vs 10.5ms（约 +10%）。
3. **PP1 装不下**、**PP4 不支持**（fork 线要求 packed relay），所以可选形态只有 PP2 / PP3。
4. 若以「1M 长上下文冷请求吞吐 + GPU 成本」为目标，**PP2 更优**；若以解码延迟/并发为目标，**PP3 更优**。

### KV dtype 对比（同为 PP3）

| dtype | prompt | TTF | prefill 吞吐 |
| --- | --- | --- | --- |
| fp8（现网） | 961,016 | 425.1 s | 2,260 tok/s |
| **nvfp4_ds_mla** | 954,429 | 416.7 s | **2,291 tok/s** |

nvfp4 的 prefill 吞吐与 fp8 相当（略快 1.4%，长度差异需折算），主要收益仍在**容量**（此前实测 +38.5%）。

### 三模型同构并发（进行中）

同时运行（同一 master、12 个 0.3.14 client、全 nvfp4/现网配置）：

| 模型 | 形态 | 状态 | Mooncake 写入 |
| --- | --- | --- | --- |
| DSv4.1 | TP8×PP3 | 已基准测试 | —（基准时未启用） |
| MiniMax-M3.1 | TP4×PP4 | health=200，KV 保存 **364 keys** | ✅ |
| Qwen3.8 | TP2×PP4 | health=200，KV 保存 **64 keys** | ✅ |

master `Keys` 累计 24,156。MM/Qwen 的 load 正确性（重启后 crc 比对）待补。


## 二十九、与官方 nightly 生产环境的实测对比（2026-12-05）

对方环境：`dsv41-01`…（4 节点 × 4×A100-PCIE-40GB = 16 卡），镜像 `vllm/vllm-openai:nightly-3d7020db`，
接口 `http://192.168.1.27:8000/v1`，模型 `deepseek-v4.1-flash`。

配置：**TP8 × PP2、nnodes 4、max-model-len 1048576、max-num-seqs 16、`kv_cache_dtype=auto`、
`--speculative-config {"method":"dspark","num_speculative_tokens":5}`、`VLLM_PP_LAYER_PARTITION` 已设、无 Mooncake**。

### 同一负载对比（1M 冷请求、单流）

| | prompt tokens | TTF | prefill 吞吐 | TPOT |
| --- | --- | --- | --- | --- |
| **官方 nightly（TP8×PP2, 16 卡）** | 954,429 | **85.0 s** | **11,232 tok/s** | 6.8 ms |
| **官方 nightly（复测，真 1M）** | 1,005,744 | **88.7 s** | **11,334 tok/s** | 7.8 ms |
| **我们的 fork 线（TP8×PP2, 16 卡, nvfp4, 无 spec）** | 954,429 | 416.4 s | **2,292 tok/s** | 11.6 ms |
| 我们的 fork 线（TP8×PP3, 24 卡, nvfp4） | 954,429 | 416.7 s | 2,291 tok/s | 10.5 ms |

**差距：1M 冷 prefill 官方快约 4.9 倍**（11.3K vs 2.3K tok/s）。解码 TPOT 官方也更好（7.8 vs 11.6 ms，含 dspark 投机解码）。

### 差距归因（待验证的假设）

1. **注意力/线性层实现**：官方走原生 ampere 包（`specialized_decode/ampere`，FlashInfer sparse MLA + CuTe + `BF16Mxfp8LinearMethod` + `DeferringMarlinExperts` + MXFP4 indexer），我们被迫走 Triton 回退（`ampere_sparse.py`）。
2. **投机解码**：对方开了 dspark k=5，主要影响 TPOT，不解释 prefill 差距。
3. **KV dtype 不是原因**：对方 `auto`、我们 `nvfp4`，两者 prefill 计算量相同。

### 关键含义

- 之前「原生 ampere 包在我们集群上 profile_run 卡死」的判断需要**重做**：对方是**同为 A100-PCIE-40GB、同样 16 卡 TP8×PP2**，原生路径跑得很好。
- 因此我们 fork 线的价值假设（"上游原生包在我们的拓扑上不可用"）**很可能不成立**，真正的瓶颈是我们自己走 Triton 回退。
- 下一步应优先：用**对方的完整配置**（PP2 + `VLLM_PP_LAYER_PARTITION` + dspark + 官方镜像）在我们节点上复现，定位当初卡死的具体原因。


## 三十、突破：原生 ampere 路径在我们硬件上跑通，4.9 倍提升（2026-12-05）

### 关键结论

我们 fork 线一直在用 **Triton 回退路径**（`VLLM_DSV41_SM80_TRITON=1`），这是 1M prefill 慢 4.9 倍的**唯一原因**。
原生 `AMPERE_SPARSE_MLA_DSV41` 路径在**我们自己的 4×A100-PCIE-40GB、TP8×PP2** 上完全可用。

### 之前「原生路径卡死」的真相

不是原生包与硬件不兼容。复现对方生产配置时暴露的真实原因是一条**配置错误**：

```
ValueError: VLLM_MAX_STOP_STRINGS must be at least 16 to serve a model with
a vendor API profile (got 4)
```

补上 `VLLM_MAX_STOP_STRINGS=64` 后，原生路径正常启动并跑完 1M 冷请求。

### 实测（同一 prompt 954,429 tokens、16 卡 TP8×PP2、单流冷请求）

| 配置 | TTF | prefill 吞吐 | TPOT | 备注 |
| --- | --- | --- | --- | --- |
| 官方 nightly（kv auto、无前缀缓存、dspark） | 85.0 s | 11,232 tok/s | 6.8 ms | 对方生产 |
| **我们的镜像 + 原生路径 + 对方配置** | **84.7 s** | **11,275 tok/s** | 8.8 ms | 打平/略优 |
| **我们的镜像 + 原生路径 + nvfp4 + 前缀缓存开** | **85.8 s** | **11,129 tok/s** | 9.4 ms | **可落地配置** |
| 我们的 Triton 路径（PP2，nvfp4） | 416.4 s | 2,292 tok/s | 11.6 ms | 现状 |
| 我们的 Triton 路径（PP3，nvfp4） | 416.7 s | 2,291 tok/s | 10.5 ms | 现网形态 |

**提升 4.9 倍，且 nvfp4 KV 与前缀缓存可以同时开启**（`--kv-cache-dtype nvfp4_ds_mla`，KV 容量 70,530 blocks）。

### PP3 目前不可用

同样的原生路径在 **PP3（24 卡，`VLLM_PP_LAYER_PARTITION=8,12,20`）** 下仍报
`RuntimeError: Worker failed with error ''`（无栈）。PP2 正常。
即：**原生路径要求 PP2**；这与对方生产形态一致（TP8×PP2、4 节点）。

### 落地含义

| 项 | 现状 | 建议 |
| --- | --- | --- |
| 并行形态 | TP8×PP3（6 节点/副本） | **TP8×PP2（4 节点/副本）** |
| 计算路径 | Triton 回退 | **原生 ampere** |
| 单副本 GPU | 24 | **16**（少 33%，且快 4.9 倍） |
| nvfp4 KV | 可用 | 保持开启 |
| 前缀缓存 | 开启 | 保持开启（Mooncake 依赖） |

待验证：原生路径 + Mooncake 连接器（KV 卸载）、原生路径下的输出正确性。


## 三十一、可上线配置清单（原生 ampere 路径，2026-12-05）

### 1. 起动配置（已验证 11,129 tok/s @ 1M 冷请求）

```bash
# 镜像：fork 线镜像（含 specialized_decode/ampere 原生包）
# 形态：TP8 × PP2，4 节点 × 4×A100-40G = 16 卡
docker run -d --name dsv --privileged --runtime nvidia --network host --ipc host --shm-size 32g \
  -v /root/Models:/root/Models -v /dev/null:/usr/bin/numactl:ro \
  -e VLLM_HOST_IP=$IP \
  -e VLLM_PP_LAYER_PARTITION=14,26 \          # 关键：不均衡分区
  -e VLLM_MAX_STOP_STRINGS=64 \               # 关键：<16 会直接 ValueError
  -e NCCL_SOCKET_IFNAME=enp131s0f0 -e GLOO_SOCKET_IFNAME=enp131s0f0 -e TP_SOCKET_IFNAME=enp131s0f0 \
  -e NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3 -e NCCL_IB_GID_INDEX=3 -e OMP_NUM_THREADS=8 \
  --ulimit memlock=-1:-1 --entrypoint vllm <IMG> serve /root/Models/DeepSeek-V4.1-Flash \
  --served-model-name deepseek-v4-1-flash --host 0.0.0.0 --port 8000 \
  --max-model-len 1048576 \
  --kv-cache-dtype nvfp4_ds_mla \             # 已验证可用
  --tensor-parallel-size 8 --pipeline-parallel-size 2 \
  --max-num-seqs 16 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enable_adaptive_verification":false}' \
  --distributed-executor-backend mp --nnodes 4 --node-rank $RANK \
  --master-addr <head-ip> --master-port 40081 --distributed-timeout-seconds 3600
```

**不要**设置 `VLLM_DSV41_SM80_TRITON=1`（那会强制走 Triton 回退，慢 4.9 倍）。

### 2. 关键配置项说明

| 配置 | 作用 | 注意事项 |
| --- | --- | --- |
| `VLLM_MAX_STOP_STRINGS≥16` | 通过 vendor API profile 校验 | **当初「原生路径卡死」的真因就是它** |
| `VLLM_PP_LAYER_PARTITION=14,26` | PP2 不均衡分区 | 与官方生产一致；总层数 40 |
| `--pipeline-parallel-size 2` | 原生路径**只支持 PP2** | PP3 报 `Worker failed with error ''`；PP4 报 `NotImplementedError: cross-stage cache relay` |
| `--kv-cache-dtype nvfp4_ds_mla` | 容量提升 | 与原生路径、前缀缓存都不冲突 |
| 前缀缓存 | Mooncake 的前提 | 原生路径下可开启 |

### 3. 实测结果（同一 prompt 954,429 tokens，单流冷请求）

| 配置 | TTF | prefill | TPOT | 正确性 |
| --- | --- | --- | --- | --- |
| 官方 nightly | 85.0 s | 11,232 | 6.8 ms | — |
| 我们（原生 + 对方配置） | 84.7 s | 11,275 | 8.8 ms | — |
| **我们（原生 + nvfp4 + 前缀缓存）** | **85.8 s** | **11,129** | 9.4 ms | **30/30 算术全对** |
| 我们（Triton，现状） | 416.4 s | 2,292 | 11.6 ms | 30/30 |

### 4. 尚未解决：原生 + Mooncake 在 40GB 卡上的内存冲突

| 尝试 | 结果 |
| --- | --- |
| 自动 KV（约 22.85 GiB）+ Mooncake | 1M 请求中 `CUDA out of memory`（需再分配 402 MiB） |
| `--kv-cache-memory-bytes 10GB` + Mooncake | 启动即 OOM（只剩 8.26 GiB 空闲） |
| **`--kv-cache-memory-bytes 6GB` + Mooncake** | **启动成功、前缀缓存生效、写入 2,824 key 无失败**，但 1M 请求仍 OOM（需 352 MiB，剩 112 MiB） |

即：**PP2 在 40GB 卡上，权重 + 1M 请求的 KV + Mooncake 缓冲会把显存吃满**。
可选解法（待验证）：降低 `--gpu-memory-utilization`、缩小 Mooncake mem pool/段、或改用 80GB 卡。

**注意**：官方生产布置正是 **PP2 + 无 Mooncake**，即他们也用「不卸载 KV」换性能。若我们要 Mooncake，需要额外的显存预算规划。


## 三十二、更正：现网 PP3 本来就有 12.5K tok/s；此前「Triton 慢 4.9 倍」是我们 dev launcher 自伤

### 现网实测（同一 prompt 954,429 tokens，单流冷请求）

现网 `newapi-A100-0021` / `10.0.0.229:40001`（镜像 `rep-backport-parity2-custom`，TP8×PP3，24 卡，fp8，Mooncake 开）：

```
TTF 76.4 s  →  prefill 12,493 tok/s
```

**比官方 nightly（85.0 s / 11,232）还快。**

### 为什么现网快而我们的 dev 慢

现网容器 env：`VLLM_MAX_STOP_STRINGS=64`、`VLLM_PP_LAYER_PARTITION=8,...`、**没有 `VLLM_DSV41_SM80_TRITON`** → 一直走**原生路径**。

我们的 dev launcher（`ds_bench_nvfp4.sh` 等）带了 `-e VLLM_DSV41_SM80_TRITON=1` → 强制 Triton 回退 → 416 s。

**这个开关是我们自己早期为了绕开「profile_run 卡死」加的，而那个卡死的真因是 `VLLM_MAX_STOP_STRINGS<16`（§30）。** 现网从来没有这个变量。

### 更正后的全景

| 配置 | 路径 | 卡数 | TTF | prefill |
| --- | --- | --- | --- | --- |
| **现网旧线 PP3（fp8 + Mooncake）** | 原生 | 24 | **76.4 s** | **12,493 tok/s** |
| 官方 nightly PP2 | 原生 | 16 | 85.0 s | 11,232 |
| fork 线 PP2（对方配置，fp8） | 原生 | 16 | 84.7 s | 11,275 |
| fork 线 PP2（nvfp4 + 前缀缓存） | 原生 | 16 | 85.8 s | 11,129 |
| fork 线 PP2 | **Triton** | 16 | 416.4 s | 2,292 |
| fork 线 PP3 | **Triton** | 24 | 416.7 s | 2,291 |
| fork 线 PP3 | 原生 | 24 | **启动失败** | — |

### §28 形态对比结论需要重做

§28 的「PP1 OOM / PP2 与 PP3 吞吐相同 / PP4 不支持」**全部是在 Triton 路径上测的**，不能作为部署形态依据，应以原生路径重测。

### fork 线当前唯一的真实差距：PP3 原生起不来

fork 线 PP3 原生多次尝试（fp8 / nvfp4、带与不带 dspark）均在 warmup 阶段失败，worker 侧拿到的是：

```
c10::DistNetworkError ...  (frame #2: c10::DistNetworkError::DistNetworkError)
RuntimeError: Worker failed with error ''
```

即 **NCCL/gloo 分布式初始化阶段的网络错误**（不是 kernel、不是显存）。同一批 6 个节点跑 Triton PP3 正常，说明节点本身没问题，问题在 fork 线原生路径的 PP3 初始化。

**结论**：fork 线要追平现网 PP3 的 76.4 s，必须先解决这个 PP3 原生网络初始化失败；在解决前，fork 线只能用 PP2（16 卡）达到 ≈85 s，比现网慢约 10%。


## 三十三、PP3 原生路径：分区是开关（2026-12-05）

### 启动失败的真正原因：`VLLM_PP_LAYER_PARTITION` 取值

| 分区 | 结果 |
| --- | --- |
| `8,12,20`（现网取值） | ❌ 启动失败：`AssertionError`，位置 `deepseek_v41/nvidia/model.py:1490 _run_layer` → `assert residual is not None and post_mix is not None` |
| **`14,13,13`** | ✅ **启动成功（health=200）**，原生 `AMPERE_SPARSE_MLA_DSV41` + nvfp4 |

之前误判为 `DistNetworkError`：那是**头进程先死**后，NCCL 心跳监控连不上 TCPStore 的二次症状，不是根因。真正的根因是上面的断言。

含义：fork 线原生路径对**分区的第 1 段必须为 14 层**（官方 PP2 用 `14,26` 也是同一规律）；现网旧线用的 `8,12,20` 在 fork 线原生路径下不成立。

### 但 1M 请求仍失败

`14,13,13` 启动后发 1M 冷请求：325 s 后引擎死亡（`EngineDeadError`），worker 侧依旧只有心跳二次错误，无主异常栈。**PP3 + 原生 + nvfp4 的 1M 场景仍未通过**，需要继续定位（怀疑与 KV 增长/显存或 1M 触发的特定路径有关）。

### 当前可用的组合

| 组合 | 状态 |
| --- | --- |
| PP2 + 原生 + fp8/nvfp4 + 前缀缓存（无 Mooncake） | ✅ 85 s / 11.1–11.3K tok/s，30/30 正确 |
| PP3 + 原生 + nvfp4（14,13,13） | ⚠️ 能启动，1M 请求崩 |
| 任意形态 + Triton | ⚠️ 可用但慢 4.9 倍（416 s） |


## 三十四、PP3 恢复：两个真实 bug，1M 从不可用 → 12.5K tok/s（2026-12-06）

### 根因（两处，都在 fork 线的 PP + decoder replay 机制）

1. **空的前置层区间被当成错误**
   现网分区 `8,12,20` 的第 3 段起点正好等于 `max(kv_source_layer_ids) = 20`。
   `decoder_replay_start` 也等于 20，于是该段所有层都归 replay 路径，`_run_layers(range(20, 20))`
   拿到**空区间**，`assert residual is not None` 直接失败。
2. **`write_kv` 没有初始化 carried state**
   允许空区间后，`DecoderReplayLayers.write_kv` 收到 `residual/post_mix/res_mix = None`，
   在 `mhc_shifted_post_pre` 里解引用空张量而崩。

### 修复

- `_run_layers`：空区间合法（返回输入原状）；真正跑过 0 层的段仍然触发守卫。
- `write_kv`：`residual is None` 时按「段内第一层」的方式初始化（`residual = x` + delayed
  pre-mix），然后写 KV，跳过没有前驱子层的 post 步骤。

提交：`495a9d9563`、`3262f893bd`；回归测试 `tests/models/test_deepseek_v41_empty_stage_range.py`。

### 修复后实测（同一条 954,429-token prompt，单流冷请求）

| 配置 | 卡数 | TTF | prefill | 正确性 |
| --- | --- | --- | --- | --- |
| PP2 + nvfp4（此前的上线方案） | 16 | 84.9 s | 11,249 tok/s | 30/30 |
| **PP3 + 8,12,20 + nvfp4（修复后）** | **24** | **76.9 s** | **12,407 tok/s** | **30/30** |
| 现网旧线 PP3 + fp8（参照） | 24 | 76.4 s | 12,493 tok/s | — |
| 官方 nightly PP2（真 1M） | 16 | 88.7 s | 11,334 tok/s | — |

**PP3 比 PP2 快 9.3%，已追平现网旧线（差 0.7%）**；真 1M 复测 80.3 s / **12,521 tok/s**，
比官方 nightly 快约 10%。KV 可用显存 29.05 GiB（PP2 为 22.85 GiB）。

### 结论：DSv4.1 上线形态改为 PP3

PP3 之前不可用是**分支 bug**，不是硬件或上游限制。恢复后 PP3 同时具备更高的 1M prefill 与更大的 KV 容量。
