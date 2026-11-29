# LETTER Beauty A′ 正式启动

A′ 于 2026-11-29 11:18:44（America/New_York）在 new-server 启动。此记录对应启动阶段验收。正式结果、配对分析、实验后审核和审核 ZIP 依赖终态产物。

- 研究源码冻结在 `63682a62453219029f04919bac24a440baea1c0e`，服务器快照的 182 个成员均已核验。B 冻结版本为 `f35a06132c9a969b04b782f8d98f32de966da947`。两组训练配置只有 attention mode 不同，生成复用 native eager 及相同测试 replay。评价配置修正了 Beauty 用户轴描述。 [生效计划](plan.json) · [B 正式结果](../formal-results-20261129/README.md)
- 真实 7B 预跑完成 80 个 micro-batch、10 次更新及 4 次有界验证，严格重载并导出选中的第 10 步 adapter。首批 profiler 记录 64 次 BF16 efficient SDPA 前向与 32 次反向。生成覆盖五条件各 8 名用户、共 800 个原始候选，实际走原生 eager 的 causal mask 与 20 beam，完成 200 次 cache 重排。预跑训练和生成的峰值 reserved 分别为 17,892,900,864 和 21,437,087,744 字节。 [预跑回执](preflight-receipt.json) · [内部验证](preflight-internal-verification.json)
- 与 B 正式记录实际核对了 20 个训练 micro-batch 的张量哈希。A′ 预跑的 450 个初始可训练张量哈希与此前 B 模式的冷启动预跑逐项相同。B 正式作业未保存这组完整哈希。使用两套冻结源码和同一数据独立 CPU 重放的 44,726 条验证输入得到相同张量流哈希。 [非作者审核](nonauthor-preformal-review.json) · [CPU 验证重放](validation-replay-match.json)
- 启动时空闲的是物理 GPU 1，经 UUID 绑定为逻辑 CUDA 0。工作盘可用 2,573,890,428,928 字节。任务采用被固定的 LETTER 解释器和 Beauty runner，正式预算沿用 28 小时训练、30 小时生成、2 小时 CPU 评价及统计、64 小时累计。实测短窗口估计训练加验证约 19.7 小时、生成约 20.3 小时。 [启动核验](formal-gate-check-r1.json) · [预跑资源估算](bounded-resource-estimate.json)

## 原作业和接续入口

| 项目 | 身份 |
| --- | --- |
| Job / attempt | `letter-beauty-v2-history-attn-formal-a-prime-letter-beauty-20261129-r1` / 1 |
| Runner 原始状态 | `/home/bwwu/grid-audits/sid-extensions-p0/jobs/letter-beauty-v2-history-attn-formal-a-prime-letter-beauty-20261129-r1/` |
| 正式输出 | `/data/bwwu/lc-rec/beauty-history-attention-20261127/formal-a-prime-letter-beauty-20261129/` |
| 冻结快照 | `/data/bwwu/lc-rec/beauty-history-attention-20261127/aprime-releases/63682a62453219029f04919bac24a440baea1c0e/` |
| 计划与启动入口 | `/data/bwwu/lc-rec/beauty-history-attention-20261127/aprime-input-63682a62453219029f04919bac24a440baea1c0e/` |

已有服务器权限的复核者可在上述计划目录用 `bash formal-entry.sh 63682a62453219029f04919bac24a440baea1c0e observe 1` 只读查询原 attempt。重连回执核对了正式请求身份。 [重连原始查询](formal-reconnect-r1.json)

## 首个 30 分钟

截至 2026-11-29 11:49:00（America/New_York），原 attempt 持续运行，已记录第 250／8,214 次 optimizer update。第 15 至 30 分钟的实测区间速率约为 0.147 update/s，最新日志 loss 3.7584，gradient norm 2.9266。物理卡 1 使用 18,862 MiB，工作盘可用 2,573,889,138,688 字节。B 的初始化、数据流及评价对照依据见同目录技术说明。正式结果以原 job 终态为准。 [首次更新](formal-first-update-r1.json) · [15 分钟](formal-observe-T15-r1.json) · [30 分钟](formal-observe-T30-r1.json) · [方法](method-evidence.md)

阶段性审核的完整条件表、实际实现、连续进展、资源预测和断线证据见 [阶段审核报告](STAGE_REVIEW.md) 和 [非作者运行核查](NON_AUTHOR_OBSERVATION.md)。
