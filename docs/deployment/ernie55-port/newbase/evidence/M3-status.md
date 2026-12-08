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
