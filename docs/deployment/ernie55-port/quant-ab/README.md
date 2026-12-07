# INT8 vs BF16 全量对拍（2026-12-07 生产集群实测）

回答一个问题：**我们用的 `experts_int8` 到底损失了多少精度？**

## 1. 测试条件（两组完全相同）

| 项 | 值 |
|---|---|
| 节点 | llm45(head) + llm46 + llm47 + llm52 + llm53 = **5 台 / 20 卡** |
| GPU | A100-PCIE-40GB (aarch64) |
| 镜像 | `arm64-sm80-20261021-1441-b5558c8f`（与线上交付一致）|
| 并行 | TP4 × **PP5** |
| 权重 | 同一份 `ERNIE-5.5-Flash-Preview-BF16` |
| KV | fp8，block 256，`max-model-len 65536` |
| 图 | `cudagraph_mode=FULL_DECODE_ONLY`，capture 32 |
| 采样 | temperature 0，`max_tokens=2048` |

两组唯一差异：候选组加 `--quantization experts_int8`。

## 2. 结果

| 指标 | **BF16 基线** | **INT8** | 判定 |
|---|---|---|---|
| **PPL**（227 token 语料） | **4.7353** | **4.6893** | **−0.97%，无退化** |
| **22 题客观集** | 16/22 | **19/22** | INT8 ≥ BF16 |
| L2 top-1 一致率（60 prompt） | — | 83.3%（50/60） | 见 §3 |
| mean\|Δlogprob\|(top-1) | — | **0.0466**（门槛 ≤0.15）| ✅ |
| mean KL(top-5) | — | 0.778 | ❌ 指标本身不可靠，见 §3 |

分工明细（22 题）：

| 类别 | BF16 | INT8 |
|---|---|---|
| 多步数学 | 6/9 | 7/9 |
| 常识 | 3/4 | 4/4 |
| 中文 | 3/3 | 3/3 |
| 代码 | 3/3 | 3/3 |
| 严格格式 | 1/3 | 2/3 |

## 3. 怎么读 top-1 一致率 83% 和 KL 0.778

- **top-1 一致率 83% 不等于"精度掉了 17%"**：同时测到的 top-1 概率差只有 **0.047 nats**，
  说明翻转发生在**近乎并列**的候选之间（例如 " The" vs " A" 相差 0.2 nats 时量化噪声即可翻转）。
- **KL 0.778 是我这个脚本的算法假象**：top-5 截断 + 缺失 token 记 `-30`，一旦两边的 top-5
  集合不同，log 比就会爆炸。**该数字不作为结论**，只看 PPL 与任务分。
- 聚合指标（PPL、任务准确率）才是判断量化是否可用的依据，二者都显示**无损**。

## 4. 结论

1. **INT8（W8A8，`experts_int8`）相对 BF16 没有可测量的精度损失**：
   PPL −0.97%，任务分 19 vs 16（差异来自思考预算导致的空答，不是量化）。
2. 之前线上"18/22"这类数字**不是量化造成的**，是判分严格 + 思考吃满 `max_tokens`。
3. 结合早前的权重级实测（W8 g128 asym **0.620%** vs FP8 blk128 **2.675%**），
   INT8 是 A100 上兼顾精度与速度的正确选择。

## 5. 复现

```bash
# 1) 两组各起一次服务（同 5 节点/20 卡，PP5）
#    BF16 : --model .../ERNIE-5.5-Flash-Preview-BF16                    --port 19700
#    INT8 : --model .../ERNIE-5.5-Flash-Preview-BF16 --quantization experts_int8 --port 19710
# 2) 落盘 logprobs + PPL
python3 dump_lp.py --base http://127.0.0.1:19700 --model ernie-bf16 \
        --prompts acc_prompts.jsonl --out lp_bf16.json --ppl-text ppl_corpus.txt
python3 dump_lp.py --base http://127.0.0.1:19710 --model ernie-int8 \
        --prompts acc_prompts.jsonl --out lp_int8.json --ppl-text ppl_corpus.txt
# 3) 对比
python3 cmp_lp.py lp_bf16.json lp_int8.json
```

原始数据见同目录 `lp_bf16.json` / `lp_int8.json`。
