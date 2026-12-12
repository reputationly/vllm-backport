import json, math, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
for k in a:
    x, y = a[k], b[k]
    assert len(x) == len(y), (k, len(x), len(y))
    d = [abs(p - q) for p, q in zip(x, y) if p is not None and q is not None]
    nll = lambda v: -sum(t for t in v if t is not None) / sum(t is not None for t in v)
    print(f"{k} chars: tokens={len(x)} identical={sum(t == 0 for t in d)}/{len(d)} max|d|={max(d):.4g} mean|d|={sum(d)/len(d):.4g} "
          f"ppl_a={math.exp(nll(x)):.5f} ppl_b={math.exp(nll(y)):.5f}")
