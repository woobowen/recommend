# LETTER Instruments＋LLaMA 历史 SID 双向注意力 B 正式结果验收

**COMPLETED_AUDITED**。原作业 `letter-instruments-history-b-formal-20261201-r1` attempt 1 于纽约时间 2026-12-01 19:20:48 启动，2026-12-03 11:57:23 成功退出，耗时 40 小时 36 分 35.694 秒。Exit code 0，runner、worker 与已记录的工作组均已清收。正式训练与五条件评估证据、全量从原始候选复算以及独立用户配对统计均通过。详情见 [研究分析](RESEARCH_ANALYSIS.md) 和 [独立复核](NONAUTHOR_FINAL.md)。

## 执行身份及实际完成

- 正式执行提交为 `6a80a381b867ccfc1faada494edb01af48bedbc2`，源清单 SHA-256 为 `6467fb12cb68bcf0dbd3f277f6a1f6cf6e72b66b5b1dd429c5ed1ce26d570143`，计划 SHA-256 为 `aa730d107b9c273d133cc06977f953ef3fb52950eb9b0e6477c66cbb8c2601ea`。此前审核与授权沿用。原请求的 canonical SHA-256 为 `a35f1e0f2d9c4b510f190503a3e4eaf2c1afb65fb36c02f32fb8edef7760f620`。
- 使用 LETTER Instruments 原始 24,772 用户、9,922 物品、206,153 交互及 9,897 个完整 SID。Seed 42，原始 LLaMA-7B revision `4782ad278652c7c71b72204d462d6d01eaaf7549`，Int8 固定基座独立初始化。Normal 训练、Normal 验证，BF16 efficient SDPA，固定 RoPE 与位置处理。历史 SID 双向可见，目标自回归。Optimizer 仅覆盖 450 个张量、289,652,736 个参数，8×8 累积的等效 batch 为 64。
- 4 轮全量训练、8,240 次 optimizer update，527,360 次计划样本呈现。四轮都实际呈现 131,840 个位置，含 131,837 个不同训练行与 3 个尾部重复。四个实际完整顺序及两逻辑 rank 的 SHA-256 与独立预审重建一致。历史 A 两 rank 共 312 个原始输入和 label 窗口与正式 B 312 个可配对窗口已直接逐一核对，全部 token 和 label 哈希、形状一致。B 的历史 SID mask 哈希随日志保留。A 的旧日志缺少同类 mask 字段。
- 按最低完整验证 loss 选择 6,180 步，严格重载并导出同一正式 adapter。正式导出与选中 checkpoint 的 adapter 文件在服务器重新哈希一致，SHA-256 为 `6ada4a30eaf4e715a06829d561528165b3c4cfe6a35e9c7cd3906d0543c649df`。生成实际严格核对 450 个张量、LoRA 与 embedding/head，使用原生 Transformers eager。5 条件各 24,772 用户 × 20 候选，775 个提交分块，共 123,860 条用户—条件记录、2,477,200 个原始候选。全部 16 项指标共 1,981,760 个 B 逐用户指标值。

| Optimizer step | Epoch | 实际验证输入 | 正式验证 loss |
|---:|---:|---:|---:|
| 2,060 | 1 | 49,544 | 1.825213074684143 |
| 4,120 | 2 | 49,544 | 1.6213090419769287 |
| 6,180 | 3 | 49,544 | 1.5399553775787354 |
| 8,240 | 4 | 49,544 | 1.5474269390106201 |

**记录缺陷。** 四份 checkpoint receipt 的 `validation_records` 都写成 44,726。冻结共享回执函数沿用 Beauty 的默认值和硬校验。实际训练 rank 记录 `valid_rows=49544` 且 `validation_subset_preflight_only=false`，冻结代码将该全量数据集传给原生验证。四次 `eval_runtime`、`eval_samples_per_second`、`eval_steps_per_second` 的舍入区间与 49,544 条及每次 6,193 个 batches 一致，交集仅允许 49,544。回执在验证后写入，四次验证 loss 与 trainer state、回执、选模交接逐项相同。原回执原样保留。前两个 checkpoint 的权重文件已由正式保留策略轮换，四份原始回执和两个保留 checkpoint 的清单完整。

训练子程序实测 17 小时 13 分 53 秒（含验证及选模导出），生成程序实测 23 小时 14 分 36 秒。按正式阶段执行记录，CPU 评价约 4 分 10 秒，比较约 1 分 31 秒。正式 attempt 无失败、续训或重新生成。预审两轮已有修正，正式执行和本轮的研究实现修正数为 0。另行执行的都是读取正式资产的 CPU 审核。CUDA、依赖、冻结源码和正式输出未改动。

## 全量复算和统计

- 从历史 A 已核验的全量候选无损结构化投影和 B 封存的全部候选原文复算。每模型五组 24772×20 候选及 24772×16 指标单元，合计 4,954,400 个候选及 3,963,520 个逐用户指标。单独运行封存 CPU raw scorer，点表、区间表、跨域表、NPZ 数组均与正式原件字节一致。另用独立程序调用作者 CCE 核对两组所有 16 项 per-user 单元，最大绝对误差 0。
- A/B 的五条件输入 token、V2 排列、目标及 canonical 用户轴逐项一致。候选分数、排序、无效及重复候选、SID 碰撞按原评价协议核对。恒等扰动行 Shuffle2／3a／3b／4 分别为 714／6／6／0，两组各自对应 Normal 的候选及分数均通过精确比较。诊断计数与候选原件同包。
- 独立用户配对 bootstrap 重建 5,000 组 PCG64 seed 20261113 的共同索引，复核两组五条件 ×16 个指标的点估计、全部 304 个区间效果及 800,000 个条件均值抽样。抽样均值最大绝对差约 2.78e-17，效果区间约 4.16e-17。95% 为线性百分位、未作多重比较校正，表示固定训练模型和固定 Shuffle V2 下的用户抽样不确定性。完整包含 B−A、各自 Shuffle−Normal 及损失差中差 D。

## 结论及边界

Instruments 的 Shuffle3a 和 Shuffle4 中，B 的 16 项指标绝对值均更高，其边际用户配对区间均高于零。Shuffle4 的 CCE ItemHit@20 和 ItemNDCG@20 绝对增益分别为 +1.1343、+1.4339 个百分点，损失差中差分别为 +1.5461、+1.5086 个百分点。Normal 的 ItemHit@20 下降 0.4118 个百分点，ItemNDCG@20 的变化区间覆盖零。Shuffle2 下有两项 @5 损失差中差点估计略负，区间均覆盖零。按 CCE @20，Shuffle3b 对两个模型的破坏小于 Shuffle3a，差距在 B 下缩小。B 的 SID Hit@1 在 3b 略低于 3a。

Beauty A′/B 的匹配实现对照与 Instruments 的强扰动保持率改善方向相同，幅度存在数据集差异。Instruments 历史 A/B 涉及双卡 deterministic FA2 与单卡 efficient SDPA、浮点执行次序等差异，适合跨数据集现象验证。当前对照无法将所有 A/B 差异严格归因到 attention mask。历史 A 初始参数哈希和上游清洗过程证据仍存在已知缺口。没有训练 Instruments A′，单次 seed 对照也未估计跨训练变异。

## 原始工件与复核入口

正式输出位于 new-server 的 `/data/bwwu/lc-rec/instruments-history-attention-20261201/formal-b-letter-instruments-20261201`。Runner 原件位于 `/home/bwwu/grid-audits/sid-extensions-p0/jobs/letter-instruments-history-b-formal-20261201-r1`。生成原件在 `generation/final/<condition>/predictions.rank0.jsonl`，正式逐用户原件在 `attempt-r1/metrics/<condition>/primary/`。历史 A 投影在 `/data/bwwu/lc-rec/letter-shuffle-v2-20261120/cpu-review-export-r0`，其源路径、哈希、行映射和候选分数均记录在 export manifest。完整审核 ZIP 收录这些结果及其来源和复算程序。冻结源码和方案见 [固定执行快照](https://github.com/woobowen/recommend/tree/6a80a381b867ccfc1faada494edb01af48bedbc2/lc_rec/instruments_history_attention)；启动记录见 [固定 T30 审核](https://github.com/woobowen/recommend/tree/e6ff00122a10538b17b77f090609434dcab5d660/lc_rec/instruments_history_attention/evidence/formal-t30-20261201)。

## 2026-12-07 取回终态原件

[服务器原件字节清单](terminal-originals/MANIFEST.json)将本目录新增的历史作业终态和执行记录关联到服务器原路径、文件 SHA-256 与本分支已有同字节材料。日志为历史作业输出，本次读取与发布发生于 2026-12-07。
