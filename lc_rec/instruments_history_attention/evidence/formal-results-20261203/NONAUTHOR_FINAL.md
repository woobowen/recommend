# Instruments B 实验后非作者复核

**NONAUTHOR_FINAL_REVIEW: PASS**

审核者 `/root/nonauthor`。2026-12-03 独立读取 new-server 原作业与原始产物，核对冻结 Git 源码 `6a80a381b867ccfc1faada494edb01af48bedbc2`，并复核本轮全量 CPU 复算、统计脚本与正式报告。正式执行及研究原件保持原样。

## 终态、训练、验证及权重

- 直接运行冻结入口 `formal observe --attempt 1`。原作业 `letter-instruments-history-b-formal-20261201-r1`，canonical request `a35f1e0f2d9c4b510f190503a3e4eaf2c1afb65fb36c02f32fb8edef7760f620`，2026-12-02 00:20:48.173698 UTC 开始，2026-12-03 16:57:23.867552 UTC 退出 0。终态 `SUCCEEDED`，阶段 `complete`，无存活 supervisor、worker 或任务组成员，runner 的清收记录通过。重新哈希 `complete.json` 引用的训练、生成、评价与比较四份回执，均一致。
- 原 `rank0.json`、`events.rank0.jsonl`、`trainer_state.json` 共同确认独立初始化、seed 42、Normal 数据、bidirectional、BF16 efficient SDPA、原始基座 revision、450 个可训练张量、289,652,736 个参数及 batch 64。独立解析全长 2,005 条事件，确认 824 对每 10 步记录的 loss、梯度及 LR 均为有限值，并逐项与 83 步 warmup 及 cosine 调度相符。4 个 epoch 原始行序各为 131,840 个位置、131,837 个不同训练行及 3 个重复位置，合计 527,360。验证交替 8 行微批复原的两个逻辑 rank 与归档完全一致，四个行序摘要逐一重算一致。
- 直接对历史 A 两 rank 和正式 B 原始事件按逻辑 rank、全局步与 rank 内 loader 序号配对。全部 312 个可配对窗口均匹配输入 token SHA-256、label SHA-256 与形状，各 epoch 为 96／72／72／72。B 记录的 2,496 个样本的历史 SID mask token 计数位于 4–80，均为四的倍数。历史 A 的窗口没有历史 SID mask 对应字段。
- 四个边界 2,060、4,120、6,180、8,240 的正式验证 loss 分别为 1.825213074684143、1.6213090419769287、1.5399553775787354、1.5474269390106201。原训练状态、四份回执及选模交接一致。最佳第 6,180 步。实际读回并重新哈希选中 checkpoint 和正式导出的两个 579,461,138 字节 adapter，SHA-256 同为 `6ada4a30eaf4e715a06829d561528165b3c4cfe6a35e9c7cd3906d0543c649df`。两个保留 checkpoint 的清单各有 18 个实际文件，逐个核对尺寸。生成原记录实际覆盖 450 个张量及 289,652,736 个参数的严格重载，全部有限，重载在明确 dtype 转换后精确。775 个生产分块均来自 attempt 1。

### 四份验证记录的元数据偏差

原 checkpoint receipts 均记录 `validation_records=44726`。冻结的 `lc_rec/a0_beauty/checkpoint_receipt.py` 第 18 行默认值和第 58 行校验固定该 Beauty 计数，运行时训练调用点在共享 `train.py` 第 722–730 行，执行顺序位于 native 评价与保存之后。冻结 `train.py` 第 262–271、603–629 行的全量验证路径和正式 rank 记录共同确认实际 `valid_rows=49544`、每批 8、无 preflight 子集。已安装的 Transformers 4.31.0 `trainer.py` 第 2952、3202 行使用真实 eval dataset 长度及向上取整的步数，`trainer_utils.py` 第 332 行的吞吐函数将速率保留三位小数、时间保留四位小数。用四次记录的舍入区间独立推导，共同的样本数区间为 [49,543.427626925, 49,544.575972775]，批数区间为 [6,192.959216625, 6,193.229793525]，各只含整数 49,544 和 6,193。该字段偏差定位在回执写入，对已计算的验证 loss、选模、正式生成及测试评价无影响。原错误值与原日志均保留。

## 五条件原始数据、指标与配对统计

- 直接流式检查 B 五个原始 JSONL 的 123,860 行与 2,477,200 个候选，重算文件 SHA-256，逐行确认物品目标、canonical SID、beam=20、prompt 0、最终 token 与 A 投影一致、每个候选的位置词表与 EOS、分数有限、稳定排序及 relevance。全量检查 A 投影的 2,477,200 候选索引、分数排序和目标 relevance，直接按原始用户轴核对。B 无重复候选；Normal／Shuffle2／3a／3b／4 的无效候选分别为 144／81／39／39／13，碰撞候选为 3,479／3,485／2,319／3,066／2,167，与正式记录一致。
- 独立读取所有 775 个 chunk receipt，检查分配的 24,772 用户、五条件文件尺寸汇总及固定 spec。对 chunk 0、1、386、773、774 直接抽取并重哈希 660 个用户—条件行的 13,200 个候选，逐字节对应正式合并偏移。本轮独立 chunk 复算另覆盖全部 3,875 个原 chunk，读回结论为 2,041,562,212 字节精确合并。
- 直接读独立全量 CPU scorer、命令、已固定作者 CCE 源码指纹、正式产物及复算回执。生效原始 V2 replay、A 投影与 B 原始候选完整覆盖。两模型各 1,981,760 个逐用户 metric 值，其中各 743,160 个 CCE 值，逐条件 max abs 为 0。自然恒等的 Shuffle2／3a／3b／4 用户分别为 714／6／6／0。所有现有恒等用户在各自模型中逐项匹配 Normal 的候选、分数和顺序。原比较与冻结入口重新执行产出的 `metrics.csv`、`effects.csv`、`cross_dataset.csv`、`arrays.npz` 在服务器上逐字节回读一致。
- 独立重哈希 CPU 评价与比较的 58 和 5 个完成清单项，核对 5 组 B 逐用户矩阵、两模型 160 个点估计和 304 个配对效果、原跨域表的 160 行。重生 5,000 个共享 PCG64 配对抽样的索引摘要，独立直接对索引抽取的 7 个固定复算样本检查条件均值，最大误差 7.78e-16。另查全量统计程序和执行回执，800,000 个条件均值的最大误差 2.78e-17，304 个边际区间复算最大端点误差 4.16e-17。区间为固定模型、固定 V2 实例的用户级配对区间，未作多重比较校正。

## 分析结论及范围

- Instruments 的 B 在 Shuffle3a 与 Shuffle4 的 16 项绝对表现和对应差中差均同方向，边际区间均高于零。Shuffle4 的绝对增益 ItemHit@20 为 +1.1343 pp，ItemNDCG@20 为 +1.4339 pp。Normal 的 ItemHit@20 为 −0.4118 pp，ItemNDCG@20 的区间跨零。Shuffle2 的 SID Hit@5 与 ItemHit@5 各出现略负的差中差点估计，两区间均跨零。
- ItemHit@20、ItemNDCG@20 的 3b−3a 差在 Instruments 及 Beauty 两域均缩小，Instruments B 仍保留 +1.0940、+0.3650 pp。该结论依指标而定，Instruments B 的 SID Hit@1 出现 −0.04844 pp 反向点估计。两域强扰动保持率及绝对指标收益方向相符，幅度有异，最轻 Shuffle2 也存在跨域指标差异。
- Beauty A′／B 提供执行实现匹配的对照。Instruments 历史 A 使用双卡 deterministic FA2，B 使用单卡 efficient SDPA 和串行逻辑 rank，浮点顺序亦有差异。当前证据支持跨域现象复核，attention mask 的单独因果效应、跨 seed 变异与跨域交互仍未识别。历史 A 初始参数哈希和数据上游清洗链的既有证据缺口保留。保存结果复核覆盖原始候选与计算链，生成时逐 token logits 和模型重新计算属于不同的验证范围。
