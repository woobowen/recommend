# IPA 正式 GPU 启动与持续监视独立复核

正式 job 保持 `ipa-formal-20261210-01`，实际执行 commit 为 `e73fd021ef48fcf033692c18a43312c65c304713`。我重新通过 Windows OpenSSH 只读查询原 runner、GPU、已接受队列、原始训练和评价文件。正式开始、重连后首次观察，以及验证与测试阶段单独按服务器证据计时。

## 首次独立观察

2026-12-10 03:34:53 EST／16:34:53 北京时间，GPU0 上实际共驻 PU-LLaMA、普通 ED Beauty PU、普通 ED Instruments PU。GPU0 board used 21,704 MiB、free 2,380 MiB，PU CUDA PID 使用 19,636 MiB、两个 GRID 各 1,024 MiB。三个进程的 marker 均对应原 formal runner workgroup。GPU1 保持原 E evaluator 和 canonical FLOCK，board free 1,768 MiB。原 E 已写 69,858／123,860 条五条件预测。首次监视样本的原始回读位于 `continuation-independent-initial.json`，完整原始训练与阶段回执位于 `continuation-independent-raw-initial.json`。

真实事件顺序为 GPU0 最后一个外部 launcher 于 02:21:51 EST 结束，PU 在确认空档后于 02:23:32 自动领到原队列唯一身份，02:23:52 获准加载第一训练段。原 job 的 GRID GPU 回归随后通过，保留可核对的两条实际更新、512 条 Normal 验证、CUDA RNG、参数及 optimizer 恢复和五条件各 8 行原生输出。GRID Beauty PU 于 02:24:52 派发，Instruments PU 于 02:25:12 派发。设备已形成 1 个我方 PU 加 2 个我方 GRID 的共驻。03:34:52 EST 写入限定原 job、GPU0 和 GRID 的外部共卡许可，后续快照显示调度器已采纳。当前 GPU0 上三个进程均属于本轮，许可范围外的共卡判断依实际进程证据。

## 优化更新、选模与评价

03:35:50 EST 抽取的整段原始 log 有 1,216 条正式更新。Beauty、Instruments 两个 GRID 各 600 步和 9,600 个不同窗口，PU 已 16 步和 64 个不同窗口。逐行复核了预算、seed 42 的全部 GRID 采样索引、学习率、loss、replay、候选分母、奖励区间、梯度和冻结检查。Beauty、Instruments 首步各 127 个可训练张量变化，PU 首步 448 个可训练 LoRA 张量变化。

实际 PU worker 的 `identity.json` 记录原始 B0 step 8240，`adapter_model.bin` 的 SHA-256 与历史冻结二进制相同。其 131,837 个源窗口中抽取的 1,536 个索引均不同，完整排程 SHA-256 与旧 E 签收的同域 seed-42 排程一致。我用实际 worker 排程逐条核对了此次可见的 PU 更新索引。见 `continuation-independent-pu-identity.json`。

| 实验 | 已核步数 | 稳定更新中位数 | 最大 replay 偏差 | 梯度范数范围 | 裁剪次数 | Valid 候选 | 非零系数 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Beauty ED PU | 600 | 4.60 s | 0.002018 | 0.261–0.728 | 0 | 93.88% | 88.23% |
| Instruments ED PU | 600 | 4.40 s | 0.002046 | 0.237–0.760 | 0 | 94.43% | 81.68% |
| LETTER Instruments PU-LLaMA | 16 | 251.82 s | 0 | 0.591–1.136 | 3 | 92.11% | 65.63% |

Beauty 的 Normal Recall@5 最优步为 200，Recall@5 为 0.119140625，NDCG@5 为 0.0811681063。Instruments 六次 Normal Recall@5 均为 0.115234375，同分按规则选择最早的 step 100，其 NDCG@5 为 0.1001208699。两者最佳步与 600 不重合。PU 首段边界为 step 64，初次独立观察尚未到达其第一个正式验证。

我在服务器上直接读取由上述两次运行实际写出的 12 份 Normal 验证逐用户预测和两套 best/Normal 全量测试逐用户预测。逐行核对候选得分的 FP32 原始位、记录排名、目标 SID、用户轴和文件 SHA-256，从记录排名与实际候选重新计算 Recall@5/10 和 NDCG@5/10。Beauty 和 Instruments 的全量分母分别为 22,363 和 27,530，复算与原生聚合一致。见 `continuation-independent-native-initial.json` 和只读检查程序 `check_live_native_grid.py`。

训练原件与复算摘要分别为 `continuation-independent-raw-initial.json`、`continuation-independent-full-health-initial.json`，复核程序为 `summarize_full_formal_logs.py`。监视时长、完成后的正式接续和最新产物以本轮最终时间截面为准。

## 实际完成和自动接续

03:59:11.880 EST，Beauty ED PU 第一次正式尝试以退出码 0 完成，原 runner 记录进程收尾正常。03:59:12.173 EST，同一张 GPU 的空槽自动领取 Toys ED PU，间隔约 0.293 秒。我逐一读取 Beauty 的 best step 200 和 last step 600 各五条件正式结果，流式复核所有 10 个原始预测文件的 SHA-256、字节数和逐用户行数。每个条件为 22,363 行，共 223,630 行，两个 checkpoint 的身份及当前文件大小与记录一致。真实队列事件和文件复核分别见 `continuation-independent-at-first-refill.json`、`continuation-independent-beauty-committed.json`。预测原件保留在服务器结果目录。

04:06:31.884 EST，Instruments ED PU 第一次正式尝试以退出码 0 完成，原 runner 记录进程收尾正常。04:06:32.191 EST，同一张 GPU 自动派发 Beauty ED QU，间隔约 0.307 秒。Instruments 的 best step 100 和 last step 600 的 10 份正式预测全部通过流式 SHA-256、字节数和行数复核，每个条件为 27,530 行，共 275,300 行。两次实际完成合计核对 20 份、498,930 行原始预测。记录见 `continuation-independent-at-second-refill.json`、`continuation-independent-instruments-committed.json`，复核程序为 `check_completed_grid_receipts.py`。

## 实际监视时长与资源安全

重连 T00 为 03:34:44.921 EST，当时已观测到新增正式优化器更新。04:05:13.799 EST 的独立 T30 观测跨过 30 分 28.878 秒。Beauty 已完成，Toys 已在自动领取后实际推进至 75 步，Instruments 处于 last/S4，PU 从初始 16 步推进至 23 步，仍在首次正式验证之前。第 23 步实际用时 251.943 秒，loss 0.149040、KL 0.007585、gold NTP 1.487367、梯度范数 0.974569，replay 偏差为 0。原 E 的评价推进至 72,911／123,860 条。

T00 至 T30 范围内的原始资源记录含 92 个完整样本，最大相邻采样间隔约 20.07 秒。GPU0 有 91 个样本持续观察到三个本轮 GPU compute 进程，另一次是 GRID 释放接续时的两进程过渡。板级监视峰值 21,704 MiB、最低 free 2,380 MiB。GPU1 的 92 个样本一直是同一个原 E evaluator，板级 22,316 MiB、free 1,768 MiB，原锁持续有效。主机非空闲 CPU 约 5.65%，最低可用 RAM 约 230.47 GiB，最低输出盘空闲约 2.09 TiB，swap 和内核 OOM 计数无增量。见 `continuation-independent-T30.json`、`continuation-independent-health-T30.json` 和 `continuation-independent-telemetry-T30.json`。

我延长观察至 04:07:10 EST／17:07:10 北京时间，累计约 32 分 26 秒。此时 2 个 GRID 已完成，Toys ED PU 已有 100 个完整更新，Beauty ED QU 已有 4 个完整更新，PU-LLaMA 已有 24 个完整更新，另外 68 项待派发。五个实验的全部观察期原始日志共核验 1,328 个完整更新，核对了实际训练排程、损失、梯度、replay、奖励及候选分母。原 E 当时写出 73,108／123,860 条，GPU1 仍受到原设备锁保护。PU 尚未到首次验证，剩余 GRID 阶段切换及 GPU1 释放后的自动补位仍由后续服务器执行验证。最终切片见 `continuation-independent-raw-final.json`、`continuation-independent-full-health-final.json`、`continuation-independent-final-observation.json` 和 `continuation-independent-health-final.json`。
