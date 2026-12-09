# 安全处置：泄露的 GPUStack key 与仓库历史改写（2026-12-09）

## 1. 凭据吊销（先做，真正止损）

| 项 | 内容 |
|---|---|
| 泄露形态 | `gpustack_8253d27d…`，明文写在 5 个文件里（`hard_eval.py`、`mini_eval.py`、`prod_bench_128.py`、`sweep_mm.sh`、`sweep_prod.sh`），自 `2ffbd9299f`（2026-12-01）起进入公开仓库 |
| GPUStack 中身份 | API key **id=42，名称 `maas`** |
| 吊销前 | 用该 key 访问 `/v2/users/me` → `admin`，**有效** |
| **吊销** | `DELETE /v2/api-keys/42` → 成功 |
| 吊销后验证 | 用该 key 访问 → **401 `Invalid authentication credential`**；key 列表中已无 id=42 |
| 仓库内明文 | 5 个文件改为读 `GPUSTACK_API_KEY` 环境变量，当前树中明文出现 **0** 次 |

## 2. 历史改写（force-push）

- 工具：`git-filter-repo 2.47.0`；替换表把该 key 全部替换为 `REDACTED_GPUStack_KEY_REVOKED`
- 备份（改写前，含全部 refs）：`/tmp/vllm-backport-before-rewrite.bundle`（318 MB），
  以及镜像克隆 `/tmp/vllm-backport-rewrite.git`
- 规模：27,989 个提交被解析，341 个 refs，重写耗时 17 s
- **推送**：`refs/heads/*` 强制推送成功（master `1960c619a7 → e367f4d2d3`）；
  `refs/tags/*` 中 34 个被远端 pre-receive hook 拒绝（tag 保护），但见下条的干净性验证

## 3. 改写后的验证

```
本地重写仓库:  git log --all -S "gpustack_8253d27d"   → 空
origin:        refs/heads/master = e367f4d2d3（内容抽查 sweep_prod.sh 已是环境变量版）
origin 全部 refs: 53 个与重写后一致 / 35 个仍是旧 SHA
              → 逐个做 merge-base --is-ancestor 2ffbd9299f 检查：**无一个受污染**
              （这 35 个都是 2026-09 的老 tag 与 refs/pull/1/head，早于泄露提交）
泄露提交 2ffbd9299f / ad15f28794: 已不被任何 remote ref 包含
```

## 4. 仍然存在的风险（必须知道）

1. **GitHub 上的悬空对象**：force-push 之后旧提交仍可按 SHA 直接访问（`2ffbd9299f` 等），
   直到 GitHub GC 或由 GitHub Support 清除；要彻底消除需联系 GitHub Support 或重建仓库。
   因为 key 已吊销，实际风险已降为"无凭据价值"，但历史里的 `10.0.0.x` 拓扑仍可读。
2. **fork（已核实：不含该 key）**：远端 `backport = wtdcode/vllm-backport` 虽然同源，
   但**从未包含**本次泄露内容。核查（匿名访问，141 个 refs）：

   ```
   git cat-file -t 2ffbd9299f              → 该提交不在 fork 中
   git log --all -- docs/deployment/ernie55-port/sweep_prod.sh   → 0 个提交
   git log --all -- docs/deployment/ernie55-port/hard_eval.py    → 0 个提交
   git log --all -- '*ernie55*'                                  → 0 个提交
   fork 的 master = d23f1e12b（"docker: bump LMCache …"），是另一条提交线
   ```

   结论：**fork 无需处理**。先前"可能仍含旧历史"的说法是未核实的推测，已撤回。
3. **本地其它分支**：本克隆里除 `master` 外的分支仍指向旧历史（其中
   `minimax-m31-a100` 有 45 个未推送提交）。它们要迁到新历史需逐个 rebase：
   `git rebase --onto origin/<branch> <old-base> <branch>`；在此之前**不要直接 push**，
   否则旧历史（含 key）会被推回远端。
4. **协作者**：所有人需要重新 clone，或 `git fetch && git reset --hard origin/<branch>`。

## 5. 关于本次使用的 admin key

注册模型（id=110）用的是 `gpustack_466140e9…`（id=249）。它**未出现在任何 git 历史**中，
但作为 admin key 已被 agent 使用过，**建议轮换**。
