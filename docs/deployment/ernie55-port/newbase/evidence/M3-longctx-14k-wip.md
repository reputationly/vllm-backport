# 长上下文扩档：显存耦合、dump 回归待判（2026-12-09）

## 已经证实的事实

| 配置 | 结果 |
|---|---|
| batch 8192 / maxlen 16384 / util 0.78 | `No available memory for the cache blocks`（激活把 KV 挤没）|
| batch 6144 / maxlen 16384 / util 0.70 | `To serve … max seq len (16384), 1.0 GiB KV cache is needed` → 失败 |
| batch 6144 / maxlen 8192 / util 0.78 | 需要 0.65 GiB KV → 仍失败 |
| **batch 4096 / maxlen 16384 / util 0.80** | ✅ 4K 档可用（KV 149,949 tokens）|

结论：**在这套 4×A40/切片配置上，单块 prefill > 4096 token 放不下**，更高档位只能走分块。

## 分块带来的新问题

用 batch 4096 跑 14,252 token 的 prompt：被切成 2048 的块，dump 拿到的是**最后一块** T=2048，
cache 里有全部 14K 行。此时：

- **输出级门槛本应仍可判**（`kv_unique` 覆盖所有被选中的行）——但实测 **cos min 0.614、mean 0.72（FAIL）**；
- 这个失败有两种可能，尚未区分：
  1. 我新加的**行裁剪 dump**（`kv_unique` + `kv_unique_idx` + 重映射）有 bug；
  2. 分块场景下参考实现本身不成立（跨块位置的处理）。

## 下一轮的决定性实验（一次即可分开两者）

**回归测试**：用**新 dump 代码**重跑 4K 档（同样 batch 4096、prompt ≈6900），看是否仍是 cos ≈0.999999。

- 若 4K 仍 0.999999 → 新 dump 路径没问题，14K 的偏差是分块场景的真实问题；
- 若 4K 也掉到 0.6 → 是 `kv_unique` 重映射的 bug，先修 dump。

之后再决定：高档次是否需要"按块编号 dump + 拼接完整前缀"（Jaccard 需要全部 hidden states）。

## 顺带修掉的驱动缺陷

`lc_driver.py` 结尾用 `cp -r $OUTDIR /root/dump_<tag>`，而 `$OUTDIR` 是**容器内**路径 →
宿主上根本不存在，复制一直静默失败，导致 `/root/dump_baseline` 仍是旧的 4K 产物。
改为 `docker cp m4:$OUTDIR /root/dump_<tag>`。
