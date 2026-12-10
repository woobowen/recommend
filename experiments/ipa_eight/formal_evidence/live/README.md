# IPA 72 GRID + 1 PU-LLaMA 正式启动续行与实测监视

**正式启动阶段已通过。** 原 job `ipa-formal-20261210-01` 自主接续。12-10 03:34:44 EST／12-10 16:34:44 北京时间回读真实 optimizer update 后开始本轮人工监视，截止 12-10 04:07:07 EST／12-10 17:07:07 北京时间，历时 32.38 分钟。该窗口内有 10 次详细人工取样及 97 次服务器资源记录。此前 detach 期间产生的正式更新另保留运行时间证据。

本轮用户确认 GPU0 实验室共卡许可。我将其写入既有调度器，并在真实事件中确认作用域为 GPU0 的 GRID 准入。重连前 GPU0 的原外部作业已释放资源，调度器已自主启动 PU-LLaMA 和两个 GRID，三条训练身份全部使用原 job、原 attempt 和原执行快照。人工监视截止时队列累计 2 格完成、3 格活动、68 格待派发、0 格失败。

## 1. 矩阵与现场

| 正式路线 | 已纳入服务器 | 训练或装载 | 验证或评价 | 完成 | 待派发 | 等待恢复 | 失败 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 普通 ED | 24 | 1 | 1 | 2 | 20 | 0 | 0 |
| Token-causal ED | 24 | 0 | 0 | 0 | 24 | 0 | 0 |
| Decoder-only | 24 | 0 | 0 | 0 | 24 | 0 | 0 |
| PU-LLaMA | 1 | 1 | 0 | 0 | 0 | 0 | 0 |

全部 seed 42，仍按普通 ED、单向 ED、Decoder-only 三阶段顺序。PU-LLaMA 从 LETTER Instruments A0 B0 step 8240 独立初始化。总预算仍是 43,584 optimizer updates、692,736 窗口、6,942,720 个最终训练候选。QU-LLaMA 可执行队列数为 0。

GPU0 `GPU-dfff0e95-1db6-e2f4-3431-55bb852fa0ae` 有 95 次实际采样确认同一工作组两个 GRID 与一个 PU-LLaMA 并行，人工窗口中峰值已用 21,704 MiB、最低空闲 2,380 MiB。GPU1 `GPU-59cac3bd-3645-668b-79c8-839e0d878893` 原 E 最终评价仍持有 canonical UUID 锁，累计输出 73,103／123,860 条预测。GPU1 释放后自动回到 GRID 派发循环。现有 E 进程和运行快照保持原任务身份。

监视窗口主机 CPU 非空闲占比 5.65%，最低可用 RAM 230.5 GiB，最低输出盘可用 2.09 TiB，最低空闲 inode 242,012,392 个。原始 I/O 场景与计数器保留在监控文件和机器回执中。

- 12-10 02:23:32 EST／12-10 15:23:32 北京时间 派发 LETTER PU-LLaMA，attempt 1。
- 12-10 02:24:52 EST／12-10 15:24:52 北京时间 派发 beauty-ed-42-pu，attempt 1。
- 12-10 02:25:12 EST／12-10 15:25:12 北京时间 派发 instruments-ed-42-pu，attempt 1。
- 12-10 03:59:12 EST／12-10 16:59:12 北京时间 派发 toys-ed-42-pu，attempt 1。
- 12-10 04:06:32 EST／12-10 17:06:32 北京时间 派发 beauty-ed-42-qu，attempt 1。
- 12-10 03:59:11 EST／12-10 16:59:11 北京时间 beauty-ed-42-pu 完成，worker 退出码 0。
- 12-10 04:06:31 EST／12-10 17:06:31 北京时间 instruments-ed-42-pu 完成，worker 退出码 0。
- beauty-ed-42-pu 退出后的 0.293 秒内，服务器自动补位 toys-ed-42-pu。
- instruments-ed-42-pu 退出后的 0.307 秒内，服务器自动补位 beauty-ed-42-qu。

## 2. 真实监视

| EST | 北京时间 | 工作状态 | GPU0 used/free MiB | GPU1 free MiB | E 累计预测 |
|---|---|---|---:|---:|---:|
| 12-10 03:34:44 EST | 12-10 16:34:44 北京时间 | beauty-ed-42-pu 600步/evaluation/S4，instruments-ed-42-pu 600步/evaluation/S4，LETTER PU-LLaMA 16步/train | 21,704／2,380 | 1,768 | 69,844 |
| 12-10 03:36:23 EST | 12-10 16:36:23 北京时间 | beauty-ed-42-pu 600步/evaluation/Normal，instruments-ed-42-pu 600步/evaluation/S4，LETTER PU-LLaMA 17步/train | 21,704／2,380 | 1,768 | 70,010 |
| 12-10 03:36:40 EST | 12-10 16:36:40 北京时间 | beauty-ed-42-pu 600步/evaluation/Normal，instruments-ed-42-pu 600步/evaluation/S4，LETTER PU-LLaMA 17步/train | 21,704／2,380 | 1,768 | 70,038 |
| 12-10 03:39:06 EST | 12-10 16:39:06 北京时间 | beauty-ed-42-pu 600步/evaluation/Normal，instruments-ed-42-pu 600步/evaluation/Normal，LETTER PU-LLaMA 17步/train | 21,704／2,380 | 1,768 | 70,282 |
| 12-10 03:44:53 EST | 12-10 16:44:53 北京时间 | beauty-ed-42-pu 600步/evaluation/S3a，instruments-ed-42-pu 600步/evaluation/S2，LETTER PU-LLaMA 19步/train | 21,704／2,380 | 1,768 | 70,859 |
| 12-10 03:49:53 EST | 12-10 16:49:53 北京时间 | beauty-ed-42-pu 600步/evaluation/S3b，instruments-ed-42-pu 600步/evaluation/S3a，LETTER PU-LLaMA 20步/train | 21,704／2,380 | 1,768 | 71,362 |
| 12-10 03:54:55 EST | 12-10 16:54:55 北京时间 | beauty-ed-42-pu 600步/evaluation/S4，instruments-ed-42-pu 600步/evaluation/S3a，LETTER PU-LLaMA 21步/train | 21,704／2,380 | 1,768 | 71,871 |
| 12-10 03:59:50 EST | 12-10 16:59:50 北京时间 | beauty-ed-42-pu 600步/COMPLETE，instruments-ed-42-pu 600步/evaluation/S3b，toys-ed-42-pu 4步/training，LETTER PU-LLaMA 22步/train | 21,578／2,506 | 1,768 | 72,370 |
| 12-10 04:05:13 EST | 12-10 17:05:13 北京时间 | beauty-ed-42-pu 600步/COMPLETE，instruments-ed-42-pu 600步/evaluation/S4，toys-ed-42-pu 75步/training，LETTER PU-LLaMA 23步/train | 21,578／2,506 | 1,768 | 72,910 |
| 12-10 04:07:07 EST | 12-10 17:07:07 北京时间 | beauty-ed-42-pu 600步/COMPLETE，instruments-ed-42-pu 600步/COMPLETE，toys-ed-42-pu 100步/validation，beauty-ed-42-qu 3步/training，LETTER PU-LLaMA 24步/train | 21,578／2,506 | 1,768 | 73,103 |

| 正式实验 | attempt | 实际更新 | 稳态秒/步 | 最新 loss | actor | KL | NTP | grad norm | 最大 replay delta | 已验证测试条件 | Normal best step / Recall@5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| beauty-ed-42-pu | attempt-001 | 600 | 4.62 | 0.145204 | -1.695e-07 | 0.0195787 | 5.77686 | 0.33474 | 0.0020176 | 10 | step 200 / 0.11914062 |
| beauty-ed-42-qu | attempt-001 | 4 | 4.71 | 0.202232 | -1.092e-07 | 4.07287e-07 | 8.08927 | 0.29649 | 0.00065899 | 0 | 首验待第 100 步 |
| instruments-ed-42-pu | attempt-001 | 600 | 4.40 | 0.212179 | -1.406e-08 | 0.01761 | 8.45897 | 0.30739 | 0.0020464 | 10 | step 100 / 0.11523438 |
| toys-ed-42-pu | attempt-001 | 100 | 4.58 | 0.178639 | 2.607e-07 | 0.00591634 | 7.13607 | 0.56207 | 0.0018342 | 0 | step 100 验证待回执 |
| LETTER PU-LLaMA | attempt-001 | 24 | 252.87 | 0.121817 | 3.725e-10 | 0.00878954 | 1.21466 | 0.85244 | 0 | 0 | 首验待第 64 步 |

完整日志收集到 12-10 04:07:10 EST／12-10 17:07:10 北京时间，各文件使用各自留存的读取边界。复算了 optimizer step 连续性、冻结排程索引、候选和奖励分母、loss 分项、warmup/LR、梯度裁剪、replay 上限及实际生效配置身份。逐用户复算已收录 GRID 验证文件的 Recall/NDCG。额外测试条件的原始预测留在服务器，条件回执提供精确分母、指标和文件 SHA-256。测试逐用户独立抽取与全量复算范围见非作者材料。首步实际张量改动、checkpoint 和训练／验证阶段状态均有原始记录。PU 当前训练段的 BF16 验证与段间恢复证据按到达时点记录。

## 3. ETA

从 12-10 04:07:07 EST／12-10 17:07:07 北京时间 起算。GRID 用实测 optimizer 时长校正训练预算，用已通过的两个全量评价序列的实测速率与历史中点共同估计评价中心值。偏快和偏慢情景沿用历史区间，尚未运行的条件及 best／last 数量仍有不确定性。下表单位为小时。

| 调度情景 | 普通 ED | 单向 ED | 72 格训练完成 | Decoder-only 及整批技术就绪 | 偏快–偏慢 |
|---|---:|---:|---:|---:|---:|
| 先两槽，E 结束后按三槽 | 15.2 | 28.7 | 40.7 | 41.5 | 29.2–57.5 |
| 先两槽，E 结束后按四槽 | 13.6 | 23.9 | 32.8 | 33.6 | 24.1–46.1 |
| 立即四槽的对照估算 | 9.9 | 20.3 | 29.2 | 30.0 | 20.2–42.1 |
| 持续两槽 | 18.4 | 38.4 | 56.6 | 57.4 | 38.9–80.5 |

原 E 预计于 2026-12-10T12:31-05:00／2026-12-11T01:31+08:00 附近释放 GPU1。主情景采用实际两槽到 E 释放、随后按三槽估算，涵盖后续 PU 独立 BF16 阶段可能暂时减少 GPU0 的 GRID 并发。普通 ED 预计 2026-12-10T19:19-05:00／2026-12-11T08:19+08:00，单向 ED 预计 2026-12-11T08:46-05:00／2026-12-11T21:46+08:00，72 格训练预计 2026-12-11T20:48-05:00／2026-12-12T09:48+08:00，全批技术就绪预计 2026-12-11T21:36-05:00／2026-12-12T10:36+08:00。

PU 首次 Normal 验证预计 2026-12-10T07:06-05:00／2026-12-10T20:06+08:00，384 步预计 2026-12-11T06:21-05:00／2026-12-11T19:21+08:00，六次验证与选模预计 2026-12-11T06:30-05:00／2026-12-11T19:30+08:00。五条件 BF16 评价暂用原 E 同路实测作为速度先验。PU 技术就绪中心估计 2026-12-12T03:11-05:00／2026-12-12T16:11+08:00，剩余 47.1 小时，范围 43.7–65.2 小时。

## 4. 交付和后续

固定执行 commit `e73fd021ef48fcf033692c18a43312c65c304713`。本轮没有更改已部署训练或调度源码。新增已获授权的 GPU0 GRID 共卡运行许可、真实运行记录、审查材料和 ETA。服务器源码逐文件回读、GitHub 发布内容回读、独立复核及 ZIP 校验保留对应证据。只读监视辅助程序曾遇到原生评价 metrics 路径取错，已对照冻结实现修正并重新采集，未涉及正式 worker。系统包、语言依赖、工具链及用户环境配置新增数为零。

结果目录为 `/data/bwwu/ipa-eight-20261209/formal-runs/ipa-72-grid-1-pu-20261210`。使用 `python3 -B -m experiments.ipa_eight.formal_server query e73fd021ef48fcf033692c18a43312c65c304713 ipa-formal-20261210-01` 回读原 job，`observe` 查看正式 worker 和 GPU。停止本地人工监视后，原 runner 按研究矩阵持续独立执行。
