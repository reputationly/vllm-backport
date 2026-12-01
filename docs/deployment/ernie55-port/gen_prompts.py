import json, random
random.seed(7)
base = [
 "The history of computing shows that cost per operation, not raw speed, decides which problems become practical.",
 "在一个分布式系统里，最难的部分从来不是吞吐，而是让所有节点对同一份历史达成一致。",
 "A train leaves at 9:40 and arrives at 13:10; how many minutes is the trip? Answer:",
 "请用一句话解释光合作用：",
 "def quicksort(xs):\n    if len(xs) <= 1:\n        return xs\n    pivot = xs[len(xs)//2]\n    return",
 "The capital of Australia is Canberra, and the capital of Canada is",
 "在合同法里，不可抗力条款通常需要满足三个条件：不可预见、不可避免、不可克服。",
 "SELECT name, salary FROM employees WHERE department = 'engineering' ORDER BY",
 "Rainfall in temperate zones depends on warm ocean currents, prevailing winds and",
 "写一个 Python 函数，输入列表并返回其中的最大值：",
 "MoE 模型在推理时的瓶颈通常不是算力，而是每步需要读取的专家权重字节数，因此量化收益主要来自",
 "The replication protocol must handle leader election, log truncation and snapshot",
]
prompts = []
for i in range(60):
    p = base[i % len(base)]
    prompts.append({"prompt": p})
with open("/tmp/acc_prompts.jsonl", "w") as f:
    for p in prompts:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
print("wrote", len(prompts))
