"""Summarise soak.jsonl: success rate, latency drift, memory drift."""

from __future__ import annotations

import json
import statistics
import sys


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "/root/soak.jsonl"
    rows = [json.loads(line) for line in open(path) if line.strip()]
    short = [r for r in rows if r.get("kind") == "short"]
    long_ = [r for r in rows if r.get("kind") == "long"]
    errs = [r for r in rows if "error" in r]
    print(f"records={len(rows)} short={len(short)} long={len(long_)} errors={len(errs)}")
    if errs:
        print(f"  failure rate = {len(errs)/len(rows):.2%}")
        for r in errs[:5]:
            print(f"  {r.get('ts')} {r.get('kind')} {r['error'][:70]}")

    def drift(subset, label):
        ok = [r for r in subset if "ttft" in r and r["ttft"]]
        if len(ok) < 4:
            print(f"{label}: not enough samples ({len(ok)})")
            return
        half = len(ok) // 2
        a, b = ok[:half], ok[half:]
        f = lambda ss, k: statistics.mean([r[k] for r in ss if r.get(k)])
        print(
            f"{label}: n={len(ok)}  TTFT first={f(a,'ttft'):.3f}s last={f(b,'ttft'):.3f}s "
            f"({f(b,'ttft')/f(a,'ttft'):.2f}x)  TPOT first={f(a,'tpot')*1000:.1f}ms "
            f"last={f(b,'tpot')*1000:.1f}ms ({f(b,'tpot')/f(a,'tpot'):.2f}x)"
        )

    drift(short, "short(2K)")
    drift(long_, "long(32K)")

    mems = [r["gpu"] for r in rows if r.get("gpu")]
    if mems:
        first, last = mems[0], mems[-1]
        print(f"gpu mem first={first} last={last}")
        if first != last:
            print("  (memory changed during the soak — check for leaks)")


if __name__ == "__main__":
    main()
