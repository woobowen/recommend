# GRID／LLaMA IPA 2026-12-12 验收

生产核查覆盖 72 个 GRID 和两项 LETTER Instruments LLaMA，统一 seed 42。截至 09:16:41 EST，71 个 GRID 和 PU 已完成，QU 正在全量测试，Instruments causal DO QF 已失败。其余六项 LLaMA 仍暂缓，均无 attempt。72 个完成格的 705 份正式测试预测、432 份验证预测已从候选与排名独立复算。Normal、Shuffle 与匹配 B0 的全量结果见下列入口。

- [最佳成绩和 B0 对照](results/overview.md) · [全量指标 CSV](results/final-results.csv) · [JSON](results/final-results.json)
- [80 格状态 CSV](results/completion-matrix.csv) · [JSON](results/completion-matrix.json) · [GPU、显存、QU 进度和预期收尾](live-report.md)
- [有效运行设置](results/effective-settings.json) · [实际数据、模型与 B0 身份](results/asset-bindings.json) · [B0 按条件来源](baseline/baseline.json)
- [完整预测审核汇总](results/audit-summary.json) · [逐预测文件核对](results/prediction-audit.json) · [运行回执](results/receipt-audit.json) · [结果表核验](results/delivery-verification.json)
- [非作者复核](review/independent-review.md) · [QF 失败原始日志片段](review/qf-worker-log-excerpt.txt)

71 个 GRID 完成格各执行 600 次更新和六次冻结 Normal 验证。最大 Recall@5 同分取最早，best 与 last 各做五个条件，权重相同的别名共享同一份预测。PU 执行 384 次更新和六次冻结 Normal 验证，best 为 step 64，BF16 beam 20 的五条件全部完成。其 Normal 条件回执来自 attempt-002，后四项来自 attempt-003，用户轴和候选分母已核对。Toys 普通 ED S2、S3b 尚缺匹配 B0，绝对成绩及组内 Shuffle 降幅照常保留。GRID loss 取原回执，复算涵盖从候选推导的推荐指标。

## 实际执行源码与复现材料

GRID 与 PU 的 [原始正式 worker 版本](https://github.com/woobowen/recommend/tree/e73fd021ef48fcf033692c18a43312c65c304713/experiments/ipa_eight)、QU 的 [扩展 worker 版本](https://github.com/woobowen/recommend/tree/242bb992b8a23805e0b3f64518c3d6a80ecda026/experiments/ipa_eight) 与新版 [scope 协调器](https://github.com/woobowen/recommend/tree/4ee3510ba191eb644c8c3a619d7e1cfe264745a9/experiments/ipa_eight) 均为实际服务器执行版本。三个部署 TAR、部署 manifest 和 Git blob 已逐文件比对。[生产源读回](review/source-server-readback.json) · [逐文件映射](review/source-version-map.json)

产物位于 `new-server:/data/bwwu/ipa-eight-20261209/formal-runs/ipa-72-grid-1-pu-20261210`。每个格使用 [完成矩阵](results/completion-matrix.json) 中的输出路径读取 `job.json`、`effective.json`、验证及测试回执。有效设置发布版保留运行参数和外置数据身份，固定验证用户历史和训练排程索引由原件 SHA／字段 SHA 绑定。原始预测、完整配置、阶段日志和必要的用户轴可在用户控制的单个审核 ZIP 中取得。大型数据和权重使用资产记录中的服务器路径、哈希和原始发布版本恢复。单独读取预测也可从 [本轮复算源码](tools/recompute.py) 和 [GRID 投影复算入口](tools/replay_grid_projection.py) 重建推荐指标。服务器本轮只运行 CPU 复算程序。

当前仅 QU 保持活动；QF 在第 555 步触发候选重放阈值，退出码 1。现有调度器含一格终态失败，预计在 QU 退出后返回 `BLOCKED`。失败格和运行中格的未完成测试留在状态表，正式结果表仅收入完整格。
