# LETTER Instruments＋LLaMA 历史 SID 双向注意力 B 正式运行审核

**`FORMAL_STARTED_T30_OBSERVATION_PASS`**。原正式作业 attempt 1 在服务器独立执行。从首次真实更新到窗口结束记录覆盖 30.35 分钟。采集截止 12-01 19:52:51 EST。此次交付覆盖到运行中审核，最终结果仍待整条流水线完成。

## 正式启动和运行身份

- `letter-instruments-history-b-formal-20261201-r1`，attempt 1。Runner 接受时间 12-01 19:20:48 EST，worker 启动时间 12-01 19:20:48 EST。进入训练 12-01 19:22:08 EST，首个 optimizer update 12-01 19:22:16 EST。Request Canonical SHA-256 `a35f1e0f2d9c4b510f190503a3e4eaf2c1afb65fb36c02f32fb8edef7760f620`。
- 固定执行提交 `6a80a381b867ccfc1faada494edb01af48bedbc2`，源码清单 SHA-256 `6467fb12cb68bcf0dbd3f277f6a1f6cf6e72b66b5b1dd429c5ed1ce26d570143`。实际计划 `aa730d107b9c273d133cc06977f953ef3fb52950eb9b0e6477c66cbb8c2601ea`。Gate 返回 `AUTHORIZATION_BOUND`，submit 按冻结入口再检查正式输入资产和历史参考后登记请求。网页审核原文、独立用户授权及两个绑定 JSON 随本轮原始证据保存。
- 固定 RTX 4090 物理 GPU 1 `GPU-59cac3bd-3645-668b-79c8-839e0d878893`，进程逻辑 `cuda:0`。启动时无冲突计算、无该 GPU 锁占用、可用磁盘超过 72 GiB。服务器未发现可见预约调度命令，预约状态未独立核实。上一轮生成续跑的 23.03 GiB allocator 峰值继续作为 GPU 独占的风险依据。
- 已实际结束提交连接并重新连接。Supervisor、worker 和训练进程拥有独立于 SSH 的会话关系。stdin 为 `/dev/null`，worker/训练输出写入 `work.log`，监督写入 `supervisor.log`。服务器本地持有所有输入和依赖，固定 worker 依序执行训练、四次验证存档、严格选模加载、五条件生成、CPU 评价及对照比较。

## 训练与观察

本次实际是 seed 42、无 adapter 继续点的单卡 B 训练，`Normal`、BF16、Int8 基座、efficient SDPA。运行报告核实 450 个可训练张量和 289,652,736 个参数的 optimizer membership，8×8 有效 batch 64，训练/验证 131,837／49,544 行，1 epoch 的实际样本位置 131,840。真实 first-update 报告记录了 512 次 BF16 QKV attention layer call。独立复核另核对前 20 个有共同记录的实际 micro-batch 的输入、标签及历史 SID mask，均与已审真实预跑一致。

观察时间使用 `America/New_York`。Epoch 为第一轮的连续进度。完成微批按记录的 optimizer step×8 给出下界。正式记录每 10 步打印一次 loss、裁剪前梯度范数和 LR。

| 观察 | 查询时间 | 已记录更新 / 8240 | Epoch | 完成微批下界 | Loss | 裁剪前梯度范数 | LR | GPU 用量 | GPU 利用率 | 数据卷可用 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 首次更新记录 | 12-01 19:23:11 EST | 1 | 0.00049 | 8 | — | — | — | 18850 / 24564 MiB | 28% | 2.267 TiB |
| 约 T+15 分钟 | 12-01 19:37:18 EST | 130 | 0.06311 | 1,040 | 3.9288 | 6.5055566 | 0.00019998362 | 18850 / 24564 MiB | 45% | 2.267 TiB |
| T30 窗口结束 | 12-01 19:52:48 EST | 270 | 0.13107 | 2,160 | 3.2896 | 3.60394 | 0.00019974076 | 18850 / 24564 MiB | 37% | 2.267 TiB |

窗口内 27 组正式标量均为有限值。记录 loss 范围 3.1967–13.195，裁剪前梯度范数 2.9266791–88.948524。DeepSpeed 以裁剪前全局范数记录，实际 clip 为 1.0。LR 与 83 步 warmup、后续 cosine 和每次更新的位置匹配。步间日志最大间隔 68.87 秒，每组跨 10 个更新。冻结代码每次检查实际 micro-batch loss、有值的梯度范数和 scheduler step。连续原始日志无 OOM、非有限值、异常退出或重试证据。第一轮完整验证边界在 2,060 步，窗口内仍处于训练。

启动日志保留 NCCL 初始 rank 设备提示、旧 tokenizer 行为、PEFT API deprecation、Torch checkpoint `use_reentrant` 和 BnB 内部量化转换警告。实际 UUID、步进和 BF16 attention 已核实。无正式失败或恢复，本轮新增集中修正 0，累计沿用 2 轮。未安装软件或修改系统配置。

## 预计完成时间

本轮第 10 更新至窗口末实测速率 6.770 秒/更新，即 0.1477 更新/秒、1.182 micro-batch/秒。按采集时第 270 步估算，剩余 optimizer 训练约 14.99 小时。四次完整验证约 2.10 小时、保存约 0.11 小时，五条件生成约 21.99 小时，CPU 评价及对照比较合计约 0.1–1.0 小时。这些后续阶段来自既有预跑和历史参考。按当前速率外推完成时间约 12-03 11:09:55 EST 至 12-03 12:03:55 EST，实际观察还未到首个完整验证边界，长序列、持久化、生成和 CPU 资源会影响外推。正式系列硬上限为累计 66 小时。

## 原作业接续入口

```bash
ssh.exe -o BatchMode=yes -o ConnectTimeout=12 new-server 'cd /data/bwwu/lc-rec/instruments-history-attention-20261201/releases/6a80a381b867ccfc1faada494edb01af48bedbc2 && /data/bwwu/envs/letter-20261110/bin/python -B -m lc_rec.instruments_history_attention.formal observe --attempt 1'
```

运行日志位于 `/home/bwwu/grid-audits/sid-extensions-p0/jobs/letter-instruments-history-b-formal-20261201-r1/work.log`。原始训练 JSONL、进程身份和有限时点的监控快照随完整审核包交付。生成结果、最终 Recall/NDCG 及跨数据集比较留待实验结束后审核。
