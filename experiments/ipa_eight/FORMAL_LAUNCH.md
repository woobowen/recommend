# IPA 第一轮正式运行

本轮延续八种 IPA 方法的预跑和单卡 benchmark。以 2026-12-10 的用户批准任务为准，正式运行 72 个 GRID 和 1 个 PU-LLaMA，全部 seed 42。历史矩阵和预跑原件保留在原位置。

## 研究协议

| 路线 | 初始化 | 训练预算 | 验证与选模 | 正式测试 |
|---|---|---|---|---|
| GRID ED、token-causal ED、decoder-only | 每个数据集和框架各自原始 B0，共九个单元。八方法分别重新初始化 | Adam FP32，600 updates，16 × 10，candidate chunk 10，9,600 个 Normal 窗口，LR 5e-5，warmup 30，NTP 0.025，KL 0.04，clip 0.2 | 100 至 600 步，每 100 步使用冻结的 512 个本域 Normal 记录。最大 Recall@5，同分取最早 | 原生 beam 10。best 和 step 600 各完成 Normal/S2/S3a/S3b/S4。权重相同时复用一次测试 |
| LETTER Instruments PU-LLaMA | 原始 LLaMA-7B A0 best step 8240，绑定 LETTER 作者数据与 SID | AdamW，384 updates，4 × 20，candidate chunk 5，1,536 个 Normal 窗口，LR 1e-5，warmup 24，NTP 0.1，KL 0.04，clip 0.2。六段各 64 步 | 每段结束进程退出并释放训练模型。独立 BF16 进程在冻结的 512 个 Normal 用户上验证。最大 Hit@5，同分取最早 | BF16 原生 beam 20、LETTER V2 置换与碰撞评价。best 完整五条件，step 384 作为训练终点保留 |

[机器矩阵](formal_matrix.json)从旧矩阵的 VERIFIED_PREPROBE 记录逐格构建，登记 43,584 次更新、692,736 个窗口、6,942,720 条最终训练候选。GRID 在每个框架内按 PU、QU、Beam-QU、Beam-PU、PF、QF、PLU、QLU 派发，每个方法依次领取 Beauty、Instruments、Toys。完整技术验收后自动切换框架。矩阵只有一条 LLaMA 实验。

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
