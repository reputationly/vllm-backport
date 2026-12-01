# ERNIE 5.5 A100 移植：工具与复现包

配套文档：[`REPORT.md`](REPORT.md)（结论）、[`HANDOFF-ernie55-a100-port.md`](../../../HANDOFF-ernie55-a100-port.md)（935 行全过程记录）。

所有脚本都在**容器内**运行过（镜像 `arm64-sm80-*`，aarch64 + A100-40G），路径按 `/models/Models/<ckpt>`（只读挂载）与 `/w4a16/<产物>` 组织。

---

## A. 兼容垫片与架构注册（部署必需）

| 文件 | 作用 |
|---|---|
| `sitecustomize.py` | 早期垫片形态（**已弃用**：每个 Python 进程都会 import torch，拖死 ray daemon） |
| `regpatch.py` | **当前形态**：写 `vllm/models/ernie55_bridge.py`（先 `ernie_compat.register()` 再 import 插件模型）+ 在 `_VLLM_MODELS` 静态注册 `Ernie5_5_MoeForCausalLM` |
| `patch_loader.py` | 让插件 loader 跳过"模型不定义"的张量（原实现会 `KeyError`） |
| `patch_experts.py` / `patch_experts2.py` | ct 融合专家张量的加载：`_packed/_scale/_zero_point` 走直接 `param.data.copy_`（`RoutedExperts.weight_loader` 需要 3 个额外参数） |
| `rayfix.py` / `rayfix2.py` | 排查 ray 执行器 `local_rank`/GPU id 类型问题（**最终未采用**，正解是切到 v2 执行器） |

垫片本体（`ernie_compat` 包，vLLM general plugin 形态）在容器内 `/tmp/ernie_compat_pkg`，用 `add_filter.py` 生成。

## B. 冒烟/服务脚本

| 文件 | 用途 |
|---|---|
| `tiny_mixed.json` / `tiny_hca2.json` | 4 层缩小配置：HCA+DSA 混合 / 纯 HCA |
| `wp1_gen.sh` | 起服务→打 completion→收错误（`CFG/PORT/LOG/UTIL` 可参数化） |
| `mtp12.json` + `mtp_verify.sh` | ECHO/MTP 投机解码验证（12 层真实 hidden） |
| `mknode.sh` / `mknode2.sh` | 建**多节点容器**（带 NCCL/RoCE env；`mknode2` 额外挂 `/w4a16`） |
| `mkworker46.sh` / `mkworker47.sh` | 单台 worker 容器模板 |
| `mn_serve.sh` / `full_serve.sh` / `real_serve.sh` | 2 节点 ray 服务（TP4×PP2）；`real_serve` 走逐张量加载（**已弃用**） |
| `fp8_serve.sh` | 官方 FP8 权重对照（`--tokenizer /w4a16/tok_fixed`） |
| `ray_serve_test.sh` | 2 节点 ray 冒烟（含 `VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1`） |
| `serve_slice12.sh` / `slice_serve.sh` | 单节点切片服务 |
| **`regress.sh`** | **BF16 基线回归门禁**：清理残留进程 → 起 4 层 BF16 服务 → 校验 startup/KV/completion → 输出 `RESULT=PASS/FAIL`。**任何插件改动前后都要跑** |

## C. 卸载/搬运

| 文件 | 用途 |
|---|---|
| `send_shards.sh` / `recv_shards.sh` | RoCE `tar|nc` 传分片（**端口必须避开 ray 的 10002–19999**） |
| `send_delta.sh` / `recv_delta.sh` | 只补差集分片（按 PP 阶段需要） |
| `drop_tensors.py` | 按正则删张量并重写分片 |

## D. 量化（WP3）

| 文件 | 用途 |
|---|---|
| `wp3_quant_probe.py` | 27 个真实专家张量的量化误差选型（W4/W8、g64/g128、对称/非对称） |
| `wp3_pack.py` | GPTQ/Marlin 打包器 + 打包/解包自校验 |
| `wp3_convert.py` | 流式全量转换（逐 shard 落盘，常驻内存 ~1 GB） |
| `wp3_verify_full.py` | 产物结构 + 抽样反解误差校验 |
| `wp3_meta_check.py` | fork 对产物元数据的解析检查 |
| `wp3_slice.py` / `wp3_slice2.py` | 真实权重切片（`slice2` 为逐层流式，峰值 RSS 恒定 5,177 MiB） |
| `wp3_fused.py` | **融合专家布局**切片/全量（当前主用） |
| `mk_bf16_slice.py` | 未量化 BF16 切片（A/B 基线） |
| `diff_params.py` | 模型参数 ↔ 产物张量 全量差集 |

## E. 数值对拍

| 文件 | 用途 |
|---|---|
| `golden_logprobs.py` | 采集 6 条固定 prompt 的 top-5 logprobs |
| `cmp_golden.py` | 两份 logprobs 的 top-1 一致率 / \|Δlogprob\| |
| `ref_mhc_check.py` / `ref_situ_check.py` / `ref_fp8_sm80_check.py` / `ref_vha_check.py` / `ref_mlp_check.py` | 单层/单算子对拍（mHC、SiTU、fp8_sm80 编码、VHA、dense MLP） |
| `layer_ab.py` / `layer_dump.py` | 层内 A/B（**未跑通**：需要自建 `set_forward_context`） |
| `cmp_packed.py` / `list_expert_params.py` / `tok_test2.py` | 辅助诊断 |

## F. 已知的关键坑（务必先读）

1. **端口冲突**：ray 占用 10002–19999，`nc` 监听要用 20000+ 或 <10000，否则监听被 ray 抢走、传输静默失败。
2. **搬运不能并发读同一块盘**：NFS rsync + 两路 `tar|nc` 同时读会互相拖到个位数 MiB/s。
3. **转换脚本必须流式落盘**：早期"全量驻留内存"把两台节点压到 OOM 重启。
4. **分词器模板**：官方 `tokenizer.json` 把 `<|ERNIE_MASK|>` 当 BOS，需改成 `<|ERNIE_BEGIN|>`（`fix_tok.py`）。
5. **多节点执行器**：必须 `VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1`；v1 的 compiled-DAG 在跨节点会 `'0' is not in list`。
