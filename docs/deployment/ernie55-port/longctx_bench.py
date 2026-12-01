"""长上下文冷请求基准：512K / 750K / 1M，测 TTFT(prefill) 与 decode。"""
import argparse, json, time, urllib.request

FILLER = [
    "分布式系统中最难的从来不是搬运字节，而是让各方对字节的含义达成一致。时钟会漂移，消息会延迟或被重复，进程会独立失败。"
    "Paxos 与 Raft 用不同的方式在复杂性与安全性之间取舍，而它们的实现还必须处理成员变更、快照与负载下的选举。",
    "The history of computing moves from mechanical calculators through relay machines, vacuum tubes, discrete "
    "transistors and integrated circuits. Each transition lowered cost per operation and made new problem classes "
    "tractable. Engineers measured progress in clock speed for decades, then in parallelism once frequency growth stalled.",
    "降水模式取决于暖洋流、盛行风与地形的相互作用。气象学家用公里级网格来模拟这些过程，而预报仍然是概率性的，"
    "因为初始条件的微小扰动会在混沌的大气中迅速放大。",
    "存储引擎的写路径通常最棘手。日志结构合并避免了随机写，却放大了读并引入压缩开销；B 树变体给出可预测的延迟，"
    "代价是精细的页管理。持久性保证永远伴随明确的同步开销。",
]

def build(chars: int, salt: int) -> str:
    out, n, i = [], 0, salt
    while n < chars:
        seg = f"[{i:07d}] " + FILLER[i % len(FILLER)]
        out.append(seg)
        n += len(seg)
        i += 1
    return "\n".join(out)[:chars]

def run(base, model, key, target_tokens, max_tokens=16, salt=0, cpt=2.8):
    prompt = build(int(target_tokens * cpt), salt)
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens,
            "temperature": 0.0, "stream": True, "ignore_eos": True,
            "stream_options": {"include_usage": True}}
    hdr = {"Content-Type": "application/json"}
    if key:
        hdr["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(f"{base}/v1/completions", data=json.dumps(body).encode(), headers=hdr)
    t0 = time.perf_counter(); ttft = None; n = 0; usage = {}
    with urllib.request.urlopen(req, timeout=7200) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            try:
                o = json.loads(d)
            except Exception:
                continue
            if o.get("usage"):
                usage = o["usage"]
            if o.get("choices"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                n += 1
    total = time.perf_counter() - t0
    ptok = usage.get("prompt_tokens")
    ctok = usage.get("completion_tokens") or n
    dec = (ctok - 1) / max(total - ttft, 1e-6) if ttft and ctok > 1 else 0
    print(f"  {target_tokens/1024:.0f}K(target): prompt={ptok if ptok else 'n/a'} tok  TTFT={ttft:.2f}s  "
          f"prefill={ptok/ttft:,.0f} tok/s  decode={dec:.1f} tok/s  total={total:.2f}s"
          f"  cached={usage.get('prompt_tokens_details')}", flush=True)
    return ttft, ptok / ttft if ttft else 0, dec

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--key", default=None)
    ap.add_argument("--sizes", type=int, nargs="+", default=[524288, 768000, 1000000])
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--chars-per-token", type=float, default=2.8)
    a = ap.parse_args()
    for i, s in enumerate(a.sizes):
        try:
            run(a.base, a.model, a.key, s, a.max_tokens, salt=i * 100003, cpt=a.chars_per_token)
        except Exception as e:  # noqa: BLE001
            print(f"  {s/1024:.0f}K: ❌ {type(e).__name__}: {str(e)[:200]}", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
