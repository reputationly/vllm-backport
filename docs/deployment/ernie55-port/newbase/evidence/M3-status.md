# M3 状态汇总（2026-12-08）

| 子项 | 状态 | 证据 |
|---|---|---|
| a-1 内核 + sink | ✅ | `M3-a-kernel.md` |
| a-2 DSA 8 子模块 | ✅ | `M3-a2-modules.md` |
| b indexer | ✅ | `M3-b-indexer.md` |
| c mHC pre | ✅ | `M3-c-mhc.md` |
| d HCA 层 | ✅ | `M3-d-hca.md` |
| e 端到端负对照 | 🟡 2/5 | `M3-e-controls.md`、`M3-e-controls-wip.md` |

## M3-e 剩余三项的就绪状态

代码改动均已完成（`ernie_compat/rc5_native.py`）：

1. `sink_off` / `gate_off` 改为在 **`process_weights_after_loading` 之后重放**
   （`_FAULT_POST_HOOKS`）——原因：该步骤会用 `attn_sink` 参数重建 `impl.sinks`，
   覆盖 `__init__` 里的 `fill_(-inf)`；
2. `gate_off` 的输出维度改用 `module.weight.shape[0]`（原来用了不存在的 `module.output_size`）；
3. 准备了 **546 token** 的长 prompt（`/root/prompt_long.txt`），用于真正触发 indexer
   （30 token 时全部落在 `sliding_window=128` 内）。

## harness 使用建议

- 每个控制**重建容器** + 独立端口 + `/health` 判就绪 + 校验 `fault injected:` 标记；
- `--enforce-eager`，**不要**传 `--kernel-config`（经 ssh/docker 两层引号会被拆坏，
  报 `Invalid JSON: key must be a string`）；
- 单次启动约 10–12 分钟，等待窗口给到 20 分钟；
- 失败时**不要**自动删容器，否则没法看日志（当前脚本会删，建议调试时手动跑）。


## 第 10 轮补充（2026-12-08 晚）

- **长 prompt 的 baseline 指纹已取得**：458 token，`sum(logprob) = -7002.4739`
  （llmc01，路径 `/root/m3i_baseline.json`）。这是后面三个控制要对比的基准。
- **`sink_off` 失败原因（已修）**：`_verify_sinks` 严格拒绝 `-inf` sink，
  于是故障注入被自己的断言挡住（`RuntimeError: ERNIE DSA sink has NaN/inf after loading`）。
  已改为：当 `ERNIE_FAULT=sink_off` 时跳过有限性检查（身份/类型检查仍保留）。
- **`one_control.sh` 的 health 检查写错**：容器用 `--host <节点IP>` 绑定，`http://127.0.0.1`
  探不通，导致明明已 `Application startup complete` 也判 NOT_READY。已改为用节点 IP。
- **改用 Python driver**（`evidence/controls_driver.py`，已 `py_compile` 通过并在 llmc11 上跑通前半段），
  彻底避开 shell 引号问题；它用 `urllib` 探 `/health`、发 completions、写 JSON。
- 并行化：llmc01 与 llmc11 两台各跑一个控制可以把 wall-clock 减半。

**第 11 轮计划**：用 driver 在 llmc01/llmc11 并行跑 `sink_off` + `indexer_off`，再跑 `gate_off`，
与 baseline(458 token, -7002.4739) 比 Δsum/Δmean；完成后 M3-e 关闭并转入 M4。
