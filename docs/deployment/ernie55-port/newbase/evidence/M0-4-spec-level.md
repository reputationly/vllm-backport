# M0-4 预检（spec 级，2026-12-08）

不加载模型，直接用新基座的真实代码路径算 KV page、跑 Phase 3、跑 unify。
脚本：`m0_4_spec2.py`（A100 / rc5 镜像内运行，`torch 2.x + vllm 20261202`）。

## 输入

| 量 | 值 | 来源 |
|---|---|---|
| HCA / DSA 行宽 | 576 B/元素（`kv_lora_rank 512 + qk_rope 64`）| checkpoint config |
| 主层（HCA）dtype | fp8 → 1 B/token | `--kv-cache-dtype fp8` |
| DSA latent | bf16 → 2 B/token | skip-layers / wrapper |
| indexer | uint8 132 B/token（128 + 4 scale）| `DSA_INDEXER_KV_DTYPES` |
| block | 主层 256，DSA/indexer 64（插件 `DSA_BLOCK_SIZE`）| 现网配置 |

## 结果

```
HCA  fp8  block256 page=147,456
DSA  bf16 block64  page= 73,728   (block_stride_alignment=9216)
idx  uint8 block64 page=  8,448

路线A（skip-layers）Phase3: block_size 256 -> 256，skip_page_size_padded=294,912
   ⇒ Phase 3 触发了，但**没有抬高 block_size**
unify: OK
   layers.0.attn      block=256 page=147,456
   layers.7.attn      block=128 page=147,456   ← 由 64 自动缩放到 128
   layers.7.indexer   block= 64 page=147,456   ← 补到同一 page
路线B（不设 skip-layers）: block_size = 256（未改动，Phase 3 不触发）
```

## 判读

1. **混合 KV 在 spec 层可行**：三组 page 最终都等于 147,456，`unify` 没有抛
   `NotImplementedError`，因此**不需要**走 full-allocation 兜底。
2. 关键对齐：`fp8(1B) × 256 = bf16(2B) × 128`，正好相等，所以 MLA 不需要"任意 page 补齐"
   （`unify` 对 MLA 本来就不允许那样补）。
3. Phase 3 虽然触发（`skip_page_size_padded=294,912` 非空），但按 `_align_heterogeneous_kv_block_size`
   的判定 `primary_block_size=128 < 当前 256`，**不抬高全局 block_size**。
   注意它估算 page 时用的是 `model_config.get_head_size()`；ERNIE 带 `compress_ratios`，
   该函数走 `return hf_config.head_dim` = **512**（不是 576），与非 MLA 模型的估算口径不同，
   但两种口径下所需的 primary block 都是 128 ≤ 256，结论一致。
4. 两条路线在 spec 层都成立；**路线 B 更保守**（完全不触发 Phase 3）。

## 尚未验证（必须真机跑）

- 真实 `ModelConfig` 下的 `get_head_size()` 取值与 Phase 3 日志（需插件注册后才可构造）
- engine 初始化时 KV 分组的最终形态、1M 下 KV token 数
- 这些要等 M2 的 HCA 适配 + DSA 绑定能在切片模型上起来之后才能测
