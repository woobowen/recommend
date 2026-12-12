# IPA 正式运行

## Instruments Causal DO QF 单元恢复（2026-12-12）

[恢复、观察与正式结果](formal_evidence/qf-recovery-20261212/README.md)记录独立 attempt-002，承接下方旧矩阵的失败单元。该次恢复沿用 seed 42、B0 step 5300 和原选模协议，不改写历史队列。

## 当前执行范围

本轮继续 72 个 GRID 和 PU／QU 两项 LLaMA，共 74 格。其余六项 LLaMA 由用户暂缓，原 80 格矩阵和下文历史说明保留。[现行范围、生产控制与读回](formal_evidence/scope-20261211/README.md)提供当前 runner、验证和接续入口。

截至 2026-12-12 的 [正式运行和验收结果](formal_evidence/postrun-20261212/README.md) 收录逐格状态、已完成的五条件成绩、独立复算、失败追溯及现场 GPU 记录。

## 八方法正式扩展

2026-12-11 的授权将现行正式矩阵扩为 72 个 GRID 和 8 个 LETTER Instruments LLaMA-7B A0。GRID 保持原三框架、三域、seed 42、原 B0 和完整阶段门槛。LLaMA 在两张 RTX 4090 的可用槽位按 PU、QU、Beam-QU、Beam-PU、PF、QF、PLU、QLU 全局首次派发。PU 属于原有 73 格，每个新方法独立从 A0 step 8240 初始化。

[正式机器矩阵](formal_matrix.json)共 46,272 次训练更新、703,488 个训练窗口、7,157,760 个最终训练候选。新增七格共 2,688 次更新、42 次固定验证、35 个完整测试条件。新工作沿用正式 PU 实际部署的训练与评价配置，包括 Int8 训练、独立 BF16 原生评价、每 64 步验证 512 人、Hit@5 同分取早和 best 的五条件原生 beam-20。有效 LLaMA 配置的梯度裁剪阈值是 1.0。下方历史表的 0.2 对应目标函数 epsilon。训练路由从每格的方法标识读取候选方式和奖励。

新 runner 是 `ipa-formal-eight-20261211-01`。同一实验目录、原 job、旧 attempt 和服务器 canonical UUID 锁均可追溯。原协调器在 LLaMA 接近阶段边界时冻结领取。交接进程等到原 LLaMA 完成该阶段并进入新的未获准入关口，再让 GRID 在正常更新或评价边界保存。原 runner 核实进程组清空后，新协调器读取原 73 格并保存原矩阵、队列和切换回执。PU 和 GRID 从原固定源码恢复，新增七种 LLaMA 使用本轮固定快照。

每卡最多一个完整生命周期的 LLaMA 和两个 GRID。训练、验证、五条件评价和子进程收尾均占用同一 LLaMA 槽。阶段准入使用实测显存预算与主机内存余量。需要暂退时，GRID 在可恢复边界退出，资源允许即补位。技术回执通过或失败终态已安全收尾后，服务器自动派发下一项。

查询用本轮证据页的完整执行 commit。

```bash
python3 -B -m experiments.ipa_eight.formal_server query <execution-commit> ipa-formal-eight-20261211-01
python3 -B -m experiments.ipa_eight.formal_server observe <execution-commit> ipa-formal-eight-20261211-01 --active-only
```

前一续行 runner 的状态必须证实退出且进程组已清空。已建立 80 格队列时用 `recover <execution-commit> <new-runner-id> <previous-runner-id>`。仍处于原 73 格交接时用 `resume-handoff <execution-commit> <new-runner-id> <previous-runner-id>`。两者保留前一请求与原始终态。

## 第一轮正式运行（历史）

本轮延续八种 IPA 方法的预跑和单卡 benchmark。以 2026-12-10 的用户批准任务为准，正式运行 72 个 GRID 和 1 个 PU-LLaMA，全部 seed 42。历史矩阵和预跑原件保留在原位置。

## 研究协议

| 路线 | 初始化 | 训练预算 | 验证与选模 | 正式测试 |
|---|---|---|---|---|
| GRID ED、token-causal ED、decoder-only | 每个数据集和框架各自原始 B0，共九个单元。八方法分别重新初始化 | Adam FP32，600 updates，16 × 10，candidate chunk 10，9,600 个 Normal 窗口，LR 5e-5，warmup 30，NTP 0.025，KL 0.04，clip 0.2 | 100 至 600 步，每 100 步使用冻结的 512 个本域 Normal 记录。最大 Recall@5，同分取最早 | 原生 beam 10。best 和 step 600 各完成 Normal/S2/S3a/S3b/S4。权重相同时复用一次测试 |
| LETTER Instruments PU-LLaMA | 原始 LLaMA-7B A0 best step 8240，绑定 LETTER 作者数据与 SID | AdamW，384 updates，4 × 20，candidate chunk 5，1,536 个 Normal 窗口，LR 1e-5，warmup 24，NTP 0.1，KL 0.04，clip 0.2。六段各 64 步 | 每段结束进程退出并释放训练模型。独立 BF16 进程在冻结的 512 个 Normal 用户上验证。最大 Hit@5，同分取最早 | BF16 原生 beam 20、LETTER V2 置换与碰撞评价。best 完整五条件，step 384 作为训练终点保留 |

[第一轮机器矩阵](https://github.com/woobowen/recommend/blob/e73fd021ef48fcf033692c18a43312c65c304713/experiments/ipa_eight/formal_matrix.json)从旧矩阵的 VERIFIED_PREPROBE 记录逐格构建，登记 43,584 次更新、692,736 个窗口、6,942,720 条最终训练候选。GRID 在每个框架内按 PU、QU、Beam-QU、Beam-PU、PF、QF、PLU、QLU 派发，每个方法依次领取 Beauty、Instruments、Toys。完整技术验收后自动切换框架。矩阵只有一条 LLaMA 实验。

正式入口复用 E 的优化器、学习率、checkpoint 和原生评价基础设施，以及 IPA 已审核的候选、奖励与系数路径。GRID 冻结三套验证轴与完整训练排程，独立记录 native test 分母、逐用户预测和聚合。PU 继承 E 正式配置覆盖、LETTER 原生提示词和验证／测试 Target 偏移。一条 formal 更新记录真实的 ratio/replay、KL、NTP、梯度、候选有效率、重复、奖励分布和非零系数，首步记录参数变化和 reference 或冻结检查。奖励、模型和 evaluation 细节见正式入口及其调用链。

## 调度与资源

服务器执行身份为 `ipa-formal-20261210-01`。队列与结果位于 `/data/bwwu/ipa-eight-20261209/formal-runs/ipa-72-grid-1-pu-20261210`。已有 detached runner 使用固定请求、防重 claim 和基于 pidfd 的进程身份与回收。新 runner 快照只为 IPA formal 前缀放宽外层上限至 21 天。调度器每 20 秒轻量观测物理 GPU、整卡计算进程、队列、CPU、RAM、I/O、磁盘与 inode。它对活跃卡使用 E 和 IPA benchmark 已有的同一 UUID 文件与 inode，在实际准入前持锁再采样。启动前预留 256 GiB，自由空间低于 64 GiB 时暂停新增并请求运行中 GRID 在安全点保存。GPU 等待受外层上限管理，单 GRID 尝试上限 16 小时。PU 单段训练、验证及单条件测试上限分别为 12、3、30 小时。

GPU0 只有在实验室共用许可已记录时可以和已核定 UID 的其他 GPU 工作共享最多两个 GRID。对现有 GPU0 计算进程记录可核实的 launcher 身份，跟踪 PID 变化与阶段间空档。PU 须等待 GPU0 的其他计算进程及已跟踪的 launcher 退出、连续空档至少 90 秒并通过显存准入。GPU1 沿用现有 E UUID 锁，E 安全释放后自动领取 GRID。现场无资源时先保留完整待运行队列。

每卡以两个 GRID 位置为目标。每个 GRID 的初始空间估值是 1,472 MiB，基于已测单实例 908–1,168 MiB 峰值并留余量。PU 每个 train／validation／evaluation 进程请求阶段显存，协调器用本次观察值、并发 GRID 余量及启动缓冲做准入。BF16 起步依据历史 E 和 benchmark，后续生产阶段有原始预测增长且连续稳定采样时再依据实测保留余量。需要降低并发时，GRID 在更新或条件边界保存并退出，释放后按冻结排程恢复。普通可识别瞬态错误有界重试，异常和失败尝试保留。框架存在缺格时该框架的其他可派发项继续，后续框架等待完整性门槛。

一次额外的限界 GPU 回归在首张符合条件的卡上自动执行，覆盖两次真实更新、恢复、512 条验证及五条件小样本输出。其独立输出位于 `preflight/`，验收后才允许 GRID 正式领取。模拟、CPU 真实计算、历史 GPU 证据和本轮新增正式 GPU 进展各有独立范围。

## 查询和接续

使用完整执行 commit 从 WSL 运行以下命令。保留原 job ID。

```bash
python3 -B -m experiments.ipa_eight.formal_server query <execution-commit> ipa-formal-20261210-01
python3 -B -m experiments.ipa_eight.formal_server observe <execution-commit> ipa-formal-20261210-01
```

查看 `queue.json` 的 `grid_preflight`、每卡 `gpu_admission`、单元尝试路径与 `events.jsonl`。worker 已启动后，用原始 `updates.jsonl`、验证／评价回执与预测验证真实进展。调度器释放后续槽位不依赖 SSH 或本地用户会话。同一 campaign 输出目录和 runner request ID 都有防重。若 runner 报告控制进程丢失，应先查询原 workgroup、checkpoint 与结果，保留旧现场；GPU 普通失败的自动接续以队列记录为准。

本轮启动授权只覆盖矩阵中的配置与限界工程回归。安装依赖和环境配置改动按实际证据记录。
