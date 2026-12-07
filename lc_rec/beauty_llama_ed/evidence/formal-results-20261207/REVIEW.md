# 正式实验后审核记录

执行冻结版为 `00693c7b793a5f2e6528159efe1617155bc36e50`，上轮 T30 材料版本为 `8c04ed283c04040214f4f79b576a8432c5a7e19e`。训练、选模、五条件生成、独立指标与历史配对分析各有直接结果，详细证据和限制见 [审核入口](INDEX.md)。

## 内部验收

| 审核范围 | 结论 | 直接证据 |
| --- | --- | --- |
| 训练和选模 | PASS | 两阶段跟踪和清收、训练事件、实际训练计划、完整验证、正式选中 checkpoint 的模型张量及推理严格重载指纹 |
| ED 生成和指标 | PASS | 699 个连续块与最终原始 JSONL 逐字节一致，完整可逆投影独立复算 1,789,040 值 |
| 历史对照 | PASS | 以同用户轴重新评分 A／A′／B 全量投影，并以上一步独立得到的 ED 指标重做 5,000 次配对抽样，复核 944 个正式效应 |
| 资源及预算 | PASS | 两个 runner 的实际墙钟时间、进程组清收、phase 时限及 PyTorch allocator 峰值。设备级全时段显存峰值缺持续采样 |

## 非作者复核

主控直接读取运行审核分工采集的两个 request、accepted、status、cleanup、两阶段工作日志、训练及整链完成文件，与执行冻结版核对 canonical 请求摘要、连续 8,214 个 update、四个选择记录、验证 loss 聚合、选中 checkpoint、handoff 时间及 699 个生成块。checkpoint 张量复核、训练 replay 重建及资源覆盖另有原始记录。[独立运行检查](checks/independent-runtime-check.json)

负责运行审核的代理直接用全量候选独立重算 ED 指标，也核对报告、正式统计与六个配对效应。负责 ED 指标的代理独立阅读和复跑历史对照统计，并直接以逐用户效应复核八个区间。两份复核均通过。[ED 与结论复核](NONAUTHOR_OUTCOMES.md) · [历史对照与统计复核](comparison/non-author-metrics-review.md)

## 异常与修正

此前正式启动 round 0 在外层脚本检查 `jq` 时退出，未触发训练提交。round 1 以已有 Python 校验同一 dry-run 才完成唯一正式启动。正式 train 与 evaluation 各接受一次，生成从第 0 个块开始，无正式计算恢复或重复 GPU 执行。早期 decoder self-cache 数值差异仍见正式前历史证据，正式使用经审核的固定前缀替代路径。收尾使用只读查询、原产物与 CPU 审计，继续保留全部原件。

## 证据与复算

核心 ZIP 的 `runtime/raw` 包含完整工作日志、有效配置、请求及终态，`source` 包含所审实际关键源码，`metrics/capture` 包含完整可逆候选、输入、目录和原评价。历史候选、完整逐用户数组、正式抽样和效应在 `comparison`，各复算入口见该目录和指标审核。体积优先保留五条件及历史对照的完整候选，原权重和 optimizer state 保持在服务器。Web 最终二次审核为 PENDING。
