# ERNIE-5.5 新基座落地：交接摘要（2026-12-09）

## 一句话

ERNIE-5.5（43 层 / 280B-A14B）已在 **A100 + 现网基座**
`arm64-sm80-dsv41-rc5-20261207-0ba926a0` 上完整跑起来：**TP4×PP5 / 20 卡 / `experts_int8` / 64K**，
HCA(fp8) 与 DSA(bf16) 混合 KV 共存，KV 435,852 tokens，chat 可服务；
逐层数值对拍（M3）与 N1–N5 负对照全部通过。

## 已完成与其证据

| 阶段 | 结论 | 证据 |
|---|---|---|
| M1 内核 sink（fork 分支 `ernie55-dsa-sm80`，提交 `ce3bc9937f`） | 69 测试通过；有量纲元素 ≤2 bf16 ULP | `M3-a-kernel.md` |
| M2 compat（运行时补丁，不改插件源码） | 2 节点 TP4×PP2 + INT8：`uncovered=0/truncated=0`，sink 身份 + 载后二次校验 | `M2-closeout.md`、`M2-rework-sink-and-load.md` |
| M3-a DSA 层 | 内核 + 8 子模块全在 1e-3 量级 | `M3-a-kernel.md`、`M3-a2-modules.md` |
| M3-b indexer | 三段 2.2–2.7e-3；FP8 与 fp32 的 top-2048 **Jaccard=1.0** | `M3-b-indexer.md` |
| M3-c mHC | fork 的 pre 实现 vs 独立 torch：2.3–5.2e-3 | `M3-c-mhc.md` |
| M3-d HCA 层 | 8 子模块 2.1–4.5e-3，`attn_sink` 逐位一致，inverse RoPE 源码确认一次 | `M3-d-hca.md` |
| M3-e 负对照 | sink +31.47 / dsa −592.49 / vha −420.55 / gate −470.89 / indexer −305.69（同一 458 token prompt） | `M3-e-controls-final.md` |
| M4-a 全模型 | 20 卡 43 层起来，KV 435,852，chat 200 | `M4-a-full-model.md` |
| M4-b E8（新基座） | c=1 2K TTFT 1.194s / 32K 5.735s，TPOT 28.9ms | `M4-b-e8.md` |

## 唯一未闭合项

**E8 与老镜像的 A/B（设计门槛「32K TTFT ≤ 老镜像 × 1.25」）未做**：
老镜像 `arm64-sm80-ernie55-20261208b` 只存在于 llm21，其余 4 台需各拉 ~20 GB，
在本次轮次预算内不可行。闭合步骤写在 `REPORT.md` §7（同镜像、同 `e8_final.py`、同拓扑）。

## 复用要点（踩过的坑，按重要性）

1. **`--kv-cache-dtype-skip-layers` 是 `nargs='+'`**（空格分隔）；写逗号会被当成一个层名，DSA latent 仍是 fp8 → sink 与 bf16 latent 全失效。
2. **sink 为 None 的已核实根因是"节点装了没打补丁的 vLLM"**，不是 impl 被重建：
   llm26 上 `triton_mla_sparse_kernel.py` / `triton_mla_sparse.py` 的哈希与上游 `0ba926a0`
   逐字节相同，未打补丁的 impl 把 `sinks` 吞进 `**kwargs`、从不设置 `self.sinks`（见 `M2-closeout.md`）。
   ⚠️ 另外在 M3-e 做 `sink_off` 注入时，`__init__` 里 `fill_(-inf)` 会被覆盖，**怀疑**
   是 `process_weights_after_loading` 重建了 `sinks`——这条只是**未证的假设**，
   当时靠"载权重后重放"绕过去了，没有单独验证重建点。
3. **mp 多机要 5 个 rank 秒级内一起起**，否则 601 s 内凑不齐 client（`DistStoreError`）。
4. **服务端 hook 不命中真实请求**（只有 profile 批次），逐层抓取要用离线直调（`layer7_offline.py`）。
5. **测 TTFT 必须每请求唯一前缀**，否则前缀缓存给出不可能的小值。
6. **write 失败会静默丢编辑**：`python3 - <<PY` 里中途 assert 失败时整份改动都不落盘——改完必须回读校验。
7. 安装 payload 必须**逐个 sha256 校验**（曾出现某节点漏装 kernel，导致 sink 静默失效）。

## 长任务怎么起（血泪）

- `nohup ... &` 或 `nohup setsid ... &` 从 ssh 会话里起的进程**不保证存活**（本项目实测被回收两次）；
  可靠做法是 `docker exec -d <ctr> bash -c "<cmd> > log 2>&1"`，容器还在进程就在；
- 脚本里**不要 `ssh <本机>`**：自 ssh 会等 host-key/网络策略，把循环挂死（浸泡脚本第一版就这么挂的）；
- `docker cp` 到**已存在的符号链接**会静默写穿（`/proc/self/fd/0` 那次），换文件名或先 `rm -f`；
- mp 多机起服务时**所有 rank 必须秒级内一起起**，否则 601 s 内凑不齐 client。

## 脚本清单

| 脚本 | 用途 |
|---|---|
| `install_slice.sh` | 装插件 + compat + 打补丁 kernel，并逐个 sha256 校验 |
| `m4_setup_start.sh` | 建容器 + 安装 + 起全模型引擎（TP4×PP5） |
| `e8_final.py` | E8 TTFT/TPOT（唯一前缀，规避前缀缓存） |
| `controls_driver.py` | 负对照驱动（每控制重建容器、/health 判就绪、校验 fault 标记） |
| `layer7_offline.py` / `layer7_stages.py` / `hca_ref.py` / `mhc_ref.py` / `indexer_ref.py` | 逐层 fp32 对拍 |
| `mk_slice8.py` | 生成 8 层切片产物 |
