# DeepSeek-V4.1 在 fork 线 A100 上「起不来」的根因与修复（2026-12-03）

本文记录把三个现网模型迁到 fork 线（`wtdcode/vllm-backport` tip `d23f1e12bd` + 我们重放的 18 个提交）时，**DeepSeek-V4.1 在 dev 集群无法完成引擎初始化**的完整排查过程、根因和最终修复方式。

## 1. 结论速览

| 项 | 内容 |
| --- | --- |
| 现象 | 24 rank 全部就绪、48/48 权重分片加载完，随后卡死在 `determine_available_memory → profile_run`；executor 等超时后 shutdown，头部报 `Worker failed with error ''` |
| **根因** | fork 在 A100(SM80) 上默认走 `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/`（按 A100 164 KB smem 定制的**原生解码/注意力内核**），这条路线在本项目的 24 卡 PP 配置下于 profile 阶段**挂死（hang）**，不是崩溃 |
| **修复** | **部署参数**：启动时加 `VLLM_DSV41_SM80_TRITON=1`，让 SM80 改走 `vllm/models/deepseek_v41/ampere/ampere_sparse.py` 的 **Triton sparse-MLA 路线** |
| 效果 | 同一套现网参数下 **550 s 就绪**，三项验收全部通过（契约 4/5 一致 + 1 项输出长度差异、性能不劣化、智力逐题一致） |

> 修复不是改代码，而是**选路线**。fork 两条 SM80 路线并存，默认那条在我们的 PP=3、TP=8、24 rank 组合下不可用。

## 2. 证据链

### 2.1 排除「镜像是我们改坏的」

用**纯 fork tip 基础镜像**（`fork-parity-base-20261202`，不含任何重放提交与补丁）跑同一套 6 节点参数：

- 失败点更早：`model_runner.load_model → set_eagle3_aux_hidden_state_layers → verify_supports_aux_hidden_states_over_pp(model, "dspark")`；
- 原因：fork 的 `deepseek_v41` 模型没有 `supports_aux_hidden_states_over_pp` 属性；
- **我们的重放提交 `1d8912fd27`（来自 `afa7bc06e3`，PP 下转发 DSpark aux hidden states）正好补上这个属性** —— 这条重放在 fork 线上是必需的。

带了重放提交之后，校验通过，失败点才后移到 `profile_run`。

### 2.2 排除「崩溃类」原因

| 假设 | 证据 | 结论 |
| --- | --- | --- |
| GPU 显存不足 | 全程采样显存 ~12 GB（A100-40G 上限 40 GB） | 否 |
| 主机 OOM | `dmesg` 中 oom-kill 计数 0；主机 available 162 GB | 否 |
| 段错误 | `dmesg` 无 segfault/general protection；`nvidia-smi` 无 XID | 否 |
| Python 异常被吞 | `PYTHONFAULTHANDLER=1` + `TORCH_SHOW_CPP_STACKTRACES=1` 均无 `Fatal Python error`；日志无 `WorkerProc hit an exception` | 否 |
| CUDA 异步错误 | 加 `CUDA_LAUNCH_BLOCKING=1` 后仍无 CUDA 报错 | 否 |

决定性证据是这行：

```
[shutdown] Executor: workers still running after SIGTERM; sending SIGKILL count=4
```

worker **还活着**，是被 executor 超时清理时 SIGKILL 掉的 —— 所以「`Worker failed with error ''`」的空消息不是异常没 message，而是**压根没有异常，只有超时**。

### 2.3 定位到具体阶段

`py-spy dump` 在挂死窗口内抓到的栈（头部首个 PP 段 4 个 rank 一致）：

```
GPUModelRunner.profile_run                     (model_runner.py:1112)
 └ EncoderRunner.profile_encoder_cache         (encoder_runner.py:141)
   └ EncoderRunner.execute_mm_encoder          (encoder_runner.py:185)
     └ DeepseekV41ForCausalLM.embed_multimodal (vl_model.py:269)
       └ encode_images → DeepseekV4ViT.forward_packed → DeepseekV4PatchEmbed.forward
         └ fused_mm_input_norm_triton → triton JIT compile
```

补充验证：

- 单卡单独跑 `fused_mm_input_norm_triton`（P=1/4，L=65536/529984/1048576）**编译与执行都正常**；
- 单卡按 `vision_config` 实例化 `DeepseekV4ViT` 跑 256/1024 token 前向**都正常**（`patch_embed` + 32 层 + RMSNorm 全通）。

即：单卡没问题，**24 rank + PP 组合下挂死**，且只出现在 fork 默认的 SM80 原生解码路线。

### 2.4 单项排除（都在重放镜像上做）

| 变体 | 结果 |
| --- | --- |
| 去掉 `--speculative-config`（无 DSpark） | 仍挂死 |
| `--enforce-eager`（跳过编译/图捕获） | 仍挂死 |
| `--gpu-memory-utilization 0.80` | 仍挂死 |
| `--skip-mm-profiling`（跳过编码器缓存预热，图片输入仍支持） | 仍挂死 |
| 以上组合 + `CUDA_LAUNCH_BLOCKING=1` | 仍挂死 |

### 2.5 决定性对照

加 `VLLM_DSV41_SM80_TRITON=1`（其余参数完全不变）：

- 越过 `determine_available_memory`，`Available KV cache memory` 正常打印；
- **550 s 就绪**，三项验收全部通过。

## 3. 根因说明（代码层面）

`vllm/models/deepseek_v41/nvidia/model.py:248-268` 的路线选择逻辑：

```python
device_capability = current_platform.get_device_capability()
if device_capability is not None and device_capability.major == 8:
    # SM86/SM89 (and SM80 with VLLM_DSV41_SM80_TRITON=1): the SM80 kernels
    # above are sized for A100, so these take the Triton sparse-MLA route.
    from vllm.models.deepseek_v41.ampere.ampere_sparse import (
        DeepseekV41AmpereMLAAttention,
    )
    return DeepseekV41AmpereMLAAttention
```

以及 `specialized_decode/ampere/__init__.py:60-66`：

```python
def sm80_opted_out() -> bool:
    """`VLLM_DSV41_SM80_TRITON=1`: SM80 leaves this package for the Triton
    sparse-MLA route ..."""
    return os.environ.get("VLLM_DSV41_SM80_TRITON", "0") == "1"

def is_ampere() -> bool:
    if not current_platform.is_cuda() or sm80_opted_out():
        return False
    capability = current_platform.get_device_capability()
    return capability is not None and capability.to_int() == AMPERE_CAPABILITY
```

即 **A100（SM80）默认 `is_ampere() == True`，走 `specialized_decode/ampere` 原生内核包**；只有显式设置 `VLLM_DSV41_SM80_TRITON=1` 才会绕开它。

## 4. 修复（部署参数）

```bash
-e VLLM_DSV41_SM80_TRITON=1
# 与现网 81 号模型其余参数一致；另两个必须项见 §6
```

**注意**：这条只影响 DSv4.1 在 SM80 上的注意力/解码实现选择，不改模型权重、不改变量化格式、不影响图片输入（图片预热可正常工作，验证时只是没启用 `--skip-mm-profiling`）。

## 5. 仍未定位的部分（如实记录）

- 默认原生路线**为什么**挂死，我们只定位到「路线级」，没有定位到具体 kernel。原因：worker 无异常、无栈溢出、py-spy 抓到的位置是 Triton 编译帧（该帧在正常运行时也会出现），无法区分「编译慢」与「死锁」。
- 因此没有产出代码级补丁，只产出部署规避 + 现象证据。若后续要在 fork 上继续用原生路线，需要内核级调试（gdb attach / `NCCL_DEBUG` / 逐 kernel 二分）。

## 6. 另外两个必须项（同批验证中踩到）

| 项 | 说明 |
| --- | --- |
| `VLLM_STARTUP_WARMUP_TOKENS` | 现网 env 里是 `131072`；**在 dev 的 6 节点 PP 配置下会让两个镜像都起不来**（启动预热一次 13 万 token 的预填充失败）。验证时设 `0`，生产保留该值 |
| `NCCL_IB_HCA=mlx5_0`（MiniMax 用） | dev 节点有 3 个 RDMA HCA，只有 `mlx5_0`/`mlx5_1` 配了 `29.165.x/16` 地址；不固定 HCA 时 16 卡 PP 会卡在集合通信（**现网镜像同样如此**，不是镜像差异） |

## 7. 相关产物

- 验收报告（三模型 × 三类验收）：`docs/deployment/fork-replay-dev-verification-2026-12-02.md`
- 重放分支：`sync/fork-tip-replay`（远端 tip `a7628668a8`，fork tip + 18 个提交）
- 部署镜像：`swr…/vllm-backport:fork-replay-mc-20261203`（digest `de537e3a…`，含 mooncake 0.3.14 + lmcache 0.5.9）
- 探针脚本：`docs/deployment/tools/{stream_probe,perf_probe,intel_probe}.py`


## 8. 现网有没有这个配置？——没有，而且不需要

查现网模型 81（`deepseek-v4-1-flash`）的 `model.env`（19 项）与运行中容器的实际 env：

| 变量 | 现网 |
| --- | --- |
| `VLLM_DSV41_SM80_TRITON` | **未设置**（容器 env 里也没有） |
| `NCCL_IB_HCA` | 未设置 |

原因是**现网镜像（我们 master 线）里根本没有 fork 那条原生内核路线**：

- 我们 master 的 `vllm/models/deepseek_v4_1/nvidia/model.py:128-138`：SM8x 上**无条件**走
  `vllm/models/deepseek_v4_1/ampere/ampere_sparse.py`（`DeepseekV41AmpereMLAAttention`，Triton sparse-MLA），
  没有原生内核选项，也没有任何开关；
- `VLLM_DSV41_SM80_TRITON` 这个变量在 master 里**不存在**（`git grep` 零命中），是 fork 独有；
- fork 则在同一位置提供两条路线：默认 `specialized_decode/ampere/`（原生内核，按 A100 164 KB smem 定制），
  设 `VLLM_DSV41_SM80_TRITON=1` 后改走 `ampere/ampere_sparse.py`。

**所以 `VLLM_DSV41_SM80_TRITON=1` 不是新增能力，而是把 fork 调回我们现网一直在用的那类 Triton 路线。**

## 9. dev 验证配置 vs 现网配置的完整差异

除下表之外，其余参数与现网一致（同 TP8×PP3、`VLLM_PP_LAYER_PARTITION=8,12,20`、1M ctx、fp8 KV、DSpark k=5、`--swa-bounded-replay`、`marlin` 无关的其余项、`cudagraph_mode=FULL_DECODE_ONLY` 等）。

| 项 | 现网 | dev 验证时 | 差异原因 / 后续动作 |
| --- | --- | --- | --- |
| `VLLM_DSV41_SM80_TRITON` | 未设置 | `1` | fork 默认原生内核路线在本配置下挂死；加 1 走 Triton 路线（等价现网实现）。**迁到 fork 线时必须在部署模板里加这一项** |
| `VLLM_STARTUP_WARMUP_TOKENS` | `131072` | `0` | dev 6 节点 PP 下预热 13 万 token 会失败（两个镜像都起不来）。**生产保留 131072**；迁 fork 线后需在同等规模环境复测该值 |
| `--kv-transfer-config`（MooncakeStore） | 有 | 无 | 验证时 fork 镜像缺 `mooncake` 包。**新镜像 `fork-replay-mc-20261203` 已内置 mooncake 0.3.14，可加回**（尚未复测 KV 连接器端到端） |
| `NCCL_IB_HCA` | 未设置 | `mlx5_0` | 仅 dev 节点问题：3 个 RDMA HCA 只有 `mlx5_0/1` 有 `29.165.x/16` 地址，不固定会卡 PP 集合通信（现网镜像同样如此）。生产节点若 HCA 布局一致则不需要 |
| `MOONCAKE_CONFIG_PATH`、`VLLM_MOONCAKE_LOAD_RECV_THREADS` | 有（GPUStack 注入） | 无 | 依赖 Mooncake KV 连接器，未启用时无意义 |
| `GPUSTACK_MODEL_VRAM_CLAIM` | 有（GPUStack 注入，用于反算显存比例） | 无 | 直接用 `--gpu-memory-utilization 0.90` 代替 |
| `NCCL_SOCKET_IFNAME`/`GLOO_SOCKET_IFNAME`/`TP_SOCKET_IFNAME`、`OMP_NUM_THREADS`、`VLLM_HOST_IP` | 有（GPUStack 注入，值相同） | 手写同值 | 等价，非差异 |

> 未在本次验证覆盖的两项：`--kv-transfer-config` 的 Mooncake 端到端（新镜像已具备条件）与 `VLLM_STARTUP_WARMUP_TOKENS=131072` 在 fork 线上是否可用。
