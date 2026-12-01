"""对比两份 golden logprobs（例如 W4A16 vs FP8），给出 top-1 一致率与 KL/最大偏差。"""

import argparse
import json
import math


def load(path):
    return {r["prompt"]: r for r in json.load(open(path))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    args = ap.parse_args()

    A, B = load(args.a), load(args.b)
    common = [p for p in A if p in B]
    if not common:
        print("no common prompts")
        return 1

    top1_match = 0
    total_tok = 0
    max_abs = 0.0
    kl_sum = 0.0
    kl_n = 0
    for p in common:
        ta = A[p].get("tokens") or []
        tb = B[p].get("tokens") or []
        la = A[p].get("top_logprobs") or []
        lb = B[p].get("top_logprobs") or []
        n = min(len(ta), len(tb))
        for i in range(n):
            total_tok += 1
            if ta[i] == tb[i]:
                top1_match += 1
            da = {k: v for k, v in (la[i] or {}).items()}
            db = {k: v for k, v in (lb[i] or {}).items()}
            keys = set(da) | set(db)
            for k in keys:
                pa, pb = da.get(k), db.get(k)
                if pa is not None and pb is not None:
                    max_abs = max(max_abs, abs(pa - pb))
                    kl_sum += abs(pa - pb)
                    kl_n += 1
    print(f"prompts={len(common)} tokens={total_tok}")
    print(f"top-1 agreement: {top1_match}/{total_tok} = {top1_match/max(total_tok,1):.1%}")
    print(f"max |Δlogprob| over shared top-k tokens: {max_abs:.4f}")
    print(f"mean |Δlogprob|: {kl_sum/max(kl_n,1):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
