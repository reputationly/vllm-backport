# Ling-3.3-flash 官网 API 与 A100 自建对比（2026-12-26）

## 口径

- 官网：`https://api.ant-ling.com/v1`，model `Ling-3.3-flash`，用户提供的 API key（不写入仓库）。
- 自建：GPUStack 网关 `http://10.0.0.203/v1`，model `ling-3.3-flash`（model 176），1 副本 /
  6 节点 / 24×A100-40GB，TP4×PP6；本节所有自建数据都在 **已接入 Mooncake** 之后。
- 同一脚本从同一台管理机 `m` 发起，均用流式 SSE；TTF 是首个 reasoning/content
  token 的时间，total 是流结束时间。每组只跑 1 次，是 smoke 级样本，不是稳定 benchmark。
  官网的实际 GPU、量化、spec-decode 未知，不能把差异当作纯软件优劣。
- thinking 开关：官网会忽略 `chat_template_kwargs.enable_thinking`，要顶层 `enable_thinking`；
  我们的 vLLM 分支则用 `chat_template_kwargs.enable_thinking`（顶层字段不生效）。对比时
  两边分别用了各自有效的关闭/开启开关，并确认 reasoning tokens 对齐（关闭时为 0）。
- 原始逐条输出、token 数和耗时在 `evidence/official_compare_20261226.json`。

## 短问答 / 推理 / 结构化（同一 messages，temperature 0）

| 任务 | 官网 TTF / total | 自建 TTF / total | completion 官网 / 自建 | 结果 |
|---|---:|---:|---:|---|
| `1+1` 只回数字 | 0.545 / 0.813 s | 0.569 / 0.786 s | 8 / 8 | 都是 `2` |
| 9.11 vs 9.9 | 0.428 / 1.072 s | 0.553 / 2.389 s | 38 / 62 | 都是 `9.9` |
| 注水问题（开 reasoning） | 0.703 / 6.105 s | 0.570 / 39.812 s | 1305 / 1303 | 都是 `8/3` 小时（2h40m），措辞略有差异 |
| 三句话解释前缀缓存 | 0.632 / 1.508 s | 0.568 / 2.785 s | 79 / 74 | 内容措辞不同，语义都正确 |
| 只输出 JSON（2+2） | 0.459 / 0.825 s | 0.570 / 1.244 s | 23 / 23 | JSON 文本逐字相同，合法 |
| Python 回文函数 | 0.428 / 0.777 s | 0.556 / 1.769 s | 41 / 41 | 代码逐字相同 |
| 图片颜色/形状 | 0.87 s total | 1.48 s total | 23 / 23 | 图片描述逐字相同 |

短任务里：算术和 JSON/code 输出一致，注水题与“三句话”只有措辞差异；图片题两边
都答对“red square background + white square + blue circle”。官网这组多数更快，
唯一自建更快的样本是 `1+1`（0.79s vs 0.81s）。

## 长上下文 needle（同一条生成 prompt，未命中本地缓存）

| prompt tokens | 官网 TTF / total | 自建 TTF / total | 回答 |
|---:|---:|---:|---|
| 30,521 | 2.12 / 2.39 s | 4.15 / 4.32 s | 两边都命中 `831427` |
| 1,022,769 | 58.13 / 58.50 s | 115.05 / 115.16 s | 两边都命中 `831427` |

- 上下文上限两边都是 `1,048,576` token。最初同一构造的 prompt 被官网数成
  `1,053,393` tokens 并返回 `400: The input (1053393 tokens) is longer than the model's
  context length (1048576 tokens)`；缩到 `1,022,769` tokens 后两边通过。
- 1M 这一档官网 TTF **58.13 s**，自建 **115.05 s**（约 2.0×），两边答案正确。
  自建接 Mooncake 前的 dev 测量是 949,542 tokens / 77.29 s（不同 prompt、不同长度，
  仅作参考）；开启 Mooncake 的 1M cold 代价已在上一节记录。
- 30k 档官网 2.12 s，自建 4.15 s（约 1.96×）。

## 结论

就本次 smoke：**正确性没有看到差异**（短任务/代码/JSON/图片/30k 与 1M needle 都答对，
5 组逐字一致）；**速度上官网这组样本明显更快**：30k/1M 的 TTF 都约为自建的 2 倍，
长 reasoning 生成差距更大（约 6.5 倍）。官网硬件/推理栈未公开，且每组只取一个样本，
这只能作为当前现网配置的横向参考，不是同硬件的消融。
