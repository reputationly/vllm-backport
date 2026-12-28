# TP2×PP12 repartition B/A test (2026-12-28)

Plan: `pp12-repartition-plan-20261228.md`. Only the PP layer partition and
Mooncake cache prefix were changed; code, image `arm64-sm80-v035-20261227-1226-9654fa0c`,
DSpark mixed schedule `[[1,1,5],[2,4,3],[5,8,2]]`, gpu0.88 and all other
settings stayed equal to model224.

## Setup and safety

- Backed up model224 (2 replicas), route117, target128, instances and workers
  to `m:/root/ling33_pp12_pre_20261228.json` and
  `evidence/pp12_repartition_20261228/model224_p7_pre_payload.json` before
  changing anything.
- Production model224 was scaled 2 → 1. The surviving replica (head
  `newapi-A100-0018`) remained ready and the gateway returned `SCALE1_OK`.
- Six freed nodes (`newapi-A100-0013/0027/0019/0044/0004/0051`) were clean and
  used for the test models; the test models were never attached to route117.

## B: partition `7,6,6,6,6,7,6,6,6,7,6,3`

Test model `ling-3.3-flash-p7b-test` (model227 on the re-run), prefix
`ling33-dspark-tp2pp12-p7b-20261228`, gpu0.88.

### Capacity gate: FAILED

Startup log:

```text
GPU KV cache size: 1,160,523 tokens, Maximum concurrency for 1,048,576 tokens per request: 1.11x
```

This is below the plan's 1.6x gate and far below the 2.45x/1.98x estimate.
PP0 Available KV was 18.1 GiB (PP0 was underloaded), while PP5/PP9 with 7
layers loaded 28.53/27.52 GiB weights. B was therefore not adoptable, but per
the user's instruction to continue testing B, the speed suite was completed.

### 1M cold TTF: FAILED

Both prompts were cold (`prefix_cache_hits_total` and external hits stayed 0):

| prompt tokens | TTF (s) | current model224 (53.25 s reference) | plan B gate |
|---:|---:|---:|---|
| 967,841 | 50.96 | -4.3% | FAIL (>48 s) |
| 968,073 | 50.23 | -5.7% | FAIL (>48 s) |

### Other prompt lengths: PASSED

Same calibrated prompts as step 5; all cache hit deltas were 0:

| prompt tokens | B TTF (s) | current (s) | change |
|---:|---:|---:|---:|
| 16,412 | 3.168 | 3.141 | +0.9% |
| 32,785 | 3.689 | 3.818 | -3.4% |
| 65,554 | 5.027 | 5.356 | -6.1% |
| 131,095 | 7.817 | 8.507 | -8.1% |
| 262,145 | 13.49 | 14.95 | -9.8% |
| 524,274 | 25.439 | 28.539 | -10.9% |
| 786,468 | 38.275 | 43.351 | -11.7% |

No length slowed by more than 3% (worst +0.9%).

### Generation speed and DSpark acceptance

Three runs per concurrency; medians compared with required 97% floors
36.86 / 113.49 / 191.09 tok/s:

| concurrency | B aggregate tok/s (3 runs) | median | floor | result |
|---:|---|---:|---:|---|
| 1 | 37.67, 38.63, 37.87 | 37.87 | 36.86 | PASS |
| 4 | 119.10, 117.70, 119.81 | 119.10 | 113.49 | PASS |
| 8 | 178.36, 179.34, 190.85 | 179.34 | 191.09 | **FAIL** |

DSpark accepted length (tokens per draft step incl. bonus), mean of 3:

- c1: 1.898 vs current 1.905 (-0.4%)
- c4: 1.934 vs current 1.917 (+0.9%)
- c8: 1.835 vs current 1.824 (+0.6%)

All are within the ±5% requirement. The c8 throughput loss is therefore not
acceptance loss.

### 24-GPU power sampling during the first B 1M prefill

Active samples (`utilization.gpu >= 20`) across the 2 GPUs of each PP stage:

```text
PP0  163.2 W mean (median 208.0)   PP1  189.1 W
PP2  174.9 W                       PP3  173.0 W
PP4  144.9 W                       PP5  193.8 W  <-- highest
PP6  180.9 W                       PP7  178.8 W
PP8  178.4 W                       PP9  159.4 W
PP10 174.4 W                       PP11 136.8 W
```

Moving two layers off PP0 worked as intended for PP0, but the bottleneck moved
to PP5 (7 layers including CSA layer31). This is consistent with B's 1M speed
being much worse than the 37–44 s estimate and with its low capacity. Per the
plan risk note, do not keep tuning partition blindly once power shows the
bottleneck moved.

## A: fallback partition `8,7,6,6,5,7,6,6,5,7,6,3`

Test model `ling-3.3-flash-pa-test` (model228), prefix
`ling33-dspark-tp2pp12-pa-20261228`, gpu0.88.

### Capacity gate: FAILED

```text
GPU KV cache size: 1,525,034 tokens, Maximum concurrency for 1,048,576 tokens per request: 1.45x
```

This is below 1.6x and cannot fit two ~930k-token requests concurrently.
The plan's 2.56x estimate did not hold on hardware.

### 1M cold TTF: speed line PASSED, but adoption requires all gates

| prompt tokens | A TTF (s) | vs 53.25 s current | plan A >=5% line |
|---:|---:|---:|---|
| 967,841 | 49.91 | -6.3% | PASS |
| 968,073 | 50.09 | -5.9% | PASS |

Both prompts were cold (local/external hit deltas 0). A is only ~1 s faster than
the current partition and has 1.45x capacity, so it cannot satisfy the
two-93万-concurrency / 1 GiB headroom requirement or the 1.6x capacity gate.
Further heavy B/A tests (needle, restart cache, GSM8K, tools) were not run
because both candidates already failed hard capacity/speed gates; the plan's
failure branch is to restore the current configuration.

Power sample for A (same methodology): PP0 mean 180.0 W, PP1 159.1, PP2 160.9,
PP3 167.7, PP4 153.8, PP5 159.8, PP6 167.8, PP7 171.0, PP8 163.7, PP9 162.5,
PP10 160.5, PP11 129.6. PP0 is still near the top at 180 W.

## Restore

Per plan section 6 ("both fail → delete test, restore model224 to 2 replicas"):

- A model228 was deleted and its six nodes cleaned; B model227 was already
  deleted and cleaned. Temporary `ling33-p7b` worker labels were removed.
- model224 config is unchanged: partition `9,6,6,6,6,6,6,6,6,6,6,3`, prefix
  `ling33-dspark-tp2pp12b-20261227`, gpu0.88, DSpark mixed schedule.
- model224 is back at **replicas=2, ready=2**: replica heads
  `newapi-A100-0013` (`10.0.0.69:40020`) and `newapi-A100-0018`
  (`10.0.0.99:40033`).
- route117 target128 → model224 is active with `ready_targets=1`; gateway
  request returned `RESTORED_TWO_OK`. Only `ling-3.3-flash` remains among the
  Ling 3.3 model definitions.

Evidence under `evidence/pp12_repartition_20261228/`: B/A payloads, all B
1M/length/generation JSONs, B/A capacity logs, raw 24-GPU power samples and
summaries, A 1M JSONs, and final restored state.
