# 最终状态（2026-12-09 晚，P1 复核后）

详细证据：`P1-recheck-20261209.md`。此前版本里"32K 以上被分块缺陷挡住"与
"GPUStack worker 无 GPU"两条结论均已撤回。

| 项 | 判定 | 依据 |
|---|---|---|
| 全模型 TP4×PP5 / 20 卡 / `experts_int8` / 64K | 可用 | KV 435,852；严格加载 `uncovered=0 truncated=0 expert_missing=0` |
| 长上下文检索（chat 接口） | **64K 内通过** | needle 24/24（7K–55K）；仓库镜像按 GPUStack 方式启动再测 15/15 + 9/9 |
| 分块 prefill"缺陷" | **撤回** | 同族 DeepSeek-V4-Flash 同法测得 0.064（同请求重复 0.060），判据对 MoE 无效 |
| reasoning / tool parser | 通过 | `ernie5` 解析器：思考与答案分离、工具调用、流式 |
| 镜像 | 已发布 | `arm64-sm80-ernie55-newbase-20261209-487635cc1c`（`../image/build.sh`）|
| GPUStack 部署 | 待执行 | 原失败是注册错误（错的后端版本/镜像、空 selector），不是 GPU 检测；按 §6 重新注册 |
| E8 性能 A/B | 未判定 | 拓扑不同 + 同配置 32K TTFT 4.65/5.735/8.08 s 波动，需同拓扑多次重测 |
| 2h 浸泡 | 未完成 | 原浸泡为每分钟 1 请求（近空载），需带负载重跑 |
| 64K 以上 | 不支持 | 20 卡 KV 预算不足；1M 约需 46–48 卡 |
| 老镜像对比 | 需重测 | 老镜像 needle 也是裸 prompt 测法，未用 chat 复测 |
