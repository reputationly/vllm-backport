# 整模型质量 A/B：新基座 vs 老镜像（2026-12-09）

## 口径

| 项 | 新基座 | 老镜像 |
|---|---|---|
| 镜像 | `arm64-sm80-dsv41-rc5-20261207-0ba926a0` + `extend.md` 兼容层（DSA 走稀疏 MLA + sink）| `arm64-sm80-ernie55-20261208b`（DSA 层映射到 HCA-Ampere 路径）|
| 拓扑 | TP4×PP5，20 卡，mp | TP4×PP4，16 卡，**ray** |
| 量化 | `experts_int8` | `experts_int8` |
| 上下文 | 64K（KV 435,852 tokens）| 64K（KV 237,929 tokens）|
| 测量 | 同一份 `quality_suite.py`（needle 唯一前缀 nonce / 同文档 PPL / 同 51 题）| 同左 |

> 拓扑不同（20 vs 16 卡）不影响质量比较：权重与量化相同；影响的是吞吐/时延，不属于本表。

## 结果

| 指标 | 新基座 | 老镜像 | 判读 |
|---|---|---|---|
| 重复文本 PPL（`FILLER×400`，12,402 token） | **1.0127** | **1.5001** | 这是**复制/归纳**探针，不是自然长文 PPL；说明老镜像连复制都做不好 |
| 51 题问答（关键词判定） | **48/51** | 45/51 | 基本持平，新基座略好 |
| needle 8K（深度 10/50/90%） | **3/3** | **0/3** | 关键差异 |
| needle 32K | 1/3 | 0/3 | 新基座略好 |
| needle 60K | 0/3（空回答）| 0/3，且**服务崩溃**（HTTP 500 → engine shutdown）| 都不可用，形态不同 |

## 重要限定（2026-12-09 修订）

1. needle 每档只有 3 个样本，**没有官方基线**（未跑官方部署/官方 API）；
   32K 1/3 无法区分"模型上限"与"我们的缺陷"——而 `P0-chunk-invariance.md` 已经证明
   分块路径有真实缺陷，因此 32K 以上的数字**不能归因于模型**。
2. 结论应表述为：**修复了 8K 检索**；32K 以上仍未达标。

## 最重要的观察：老镜像是"编造"而不是"检索失败"

老镜像 needle 的原始回答（同一条 8K 用例）：

```
The access code is 7391-2048.            ← 植入的是 AR-xxxxxx
The answer is: [REDACTED]. The northern gate is now open...
The code is 7391-adero.                  ← 32K 用例
The code is a single word: "Frostgate".
```

新基座在同一构建下（8K 三档）都能答出**植入的真实串**。

这与"老镜像把 DSA 层降级成 HCA-Ampere"的诊断一致：**稀疏选择失效 → 长上下文检索变成编造**。
也就是说，这次移植修复的不只是"能起来"，而是**长上下文能力**。

## 仍未回答/未完成

1. **60K 档两边都不行**：新基座返回空（`completion_tokens=1`），老镜像直接 500 并拖垮引擎。
   需要区分"模型能力上限"与"服务/提示工程问题"（下一步：换多样化自然语料 + 关前缀缓存 + 重试策略）。
2. **512K / 1M 档未测**：新基座当前 KV 只够 435K token 总量，单请求上限 64K；要测需改配置。
3. **E8 性能 A/B**（32K c=1 TTFT/TPOT ≤ 老镜像×1.25）尚未做。

## 复现

```
# 新基座（20 卡）
bash start_newbase.sh <rank>            # TP4×PP5 mp
# 老镜像（16 卡，ray）
ray start --head/--address ...
vllm serve ... --distributed-executor-backend ray --tensor-parallel-size 4 --pipeline-parallel-size 4 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":32}'
# 测量
python3 quality_suite.py --ip <head> --port <port> --tag <tag> --only needle|ppl|qa
```
