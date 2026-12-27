# DSpark 1M capacity restore: partition 15,12,12,12,12,9 @gpu0.92 (test17)

Same fixed layers [56,64,72], windowKV, block1152, retention34560, dynamic
draft schedule [[1,4,5],[5,8,2]], maxlen1M, new Mooncake prefix f
(`ling33-dspark-cap-20261227f`). Production model176 unchanged.

- Test17 (model202) on six free nodes. **GPU KV cache size 1,838,345 tokens =
  1.75x 1M** (target >=1.6x; old DSpark 1.14x; online noDSpark 1.60x).
- Per-stage Available KV: PP0 5.78, PP1 4.55, PP2 4.60, PP3 4.55, PP4 4.60,
  PP5 7.48 GiB. Available-KV memory is lowest around PP1-4 (~4.55 GiB); under the old partition the token-capacity bottleneck was PP5 because of its larger page size.
- Two concurrent needle prompts: 917,515 and917,582 prompt tokens, both running
  simultaneously (metrics `num_requests_running=2`, `num_requests_waiting=0`),
  both returned correct needles. TTF 120.81s /139.71s under contention.
- Per-GPU memory.free while both active: PP0 all3473MiB; PP1 [1543,1543,1543,1541];
  PP2 all1673; PP3 likePP1; PP4 all1673; PP5 all2089MiB. After completion
  PP0=3471, PP1=1541, PP2=1669, PP3=1541, PP4=1669, PP5=2089. Every GPU
  >=1541MiB >1GiB. (Five node labels: PP0=0018, PP1=0038, PP2=0004,
  PP3=0017, PP4=0013, PP5=0007.)
- Single long prompt 923,490 tokens at same salt as prior: TTF **99.73s**
  vs prior test13 99.87s — not slower.
- 1.75x fits two ~918k requests but not two full 1M; online 1.60x also cannot
  fit two full1M, so this is not a regression. If business requires two full1M,
  next would be FP8 KV or TP2xPP12.

## Gray route

Created route id116 name **ling33-dspark-gray**, only target test17 model202
(one replica, all traffic to one instance). Route115 / model176 untouched.
Gateway call with model "ling33-dspark-gray" returned HTTP200 and "OK" (one
canary ping). New route uses new cache_prefix f / block1152; it cannot share
Mooncake cache with route115. No actual business traffic switched yet; to canary
send a small set to the separate route, pinning a conversation there.
