# GRID／LETTER IPA 非作者复核

复核者 `/root/independent`。运行与资产检查直接读取 `new-server` 的原始 runner、queue 和活动进程，采集时间为 2026-12-12 09:17:00–09:17:01 EST。随后在 WSL 将服务器端计算的 30 份必要源码、冻结配置和样本轴文件的 SHA-256 与各自固定 Git 对象逐份核对，全部一致。本复核不依赖主控的评分脚本输出。命令和机读收据为 `independent-check.py`、`independent-readback.json` 和 `independent-source-readback.json`。

## 现场和边界

- 生产协调器是 `ipa-formal-scope-20261211-01`，PID 91572，`/proc` 启动计数 `759936133` 与队列匹配，工作目录解析到 `4ee3510ba191eb644c8c3a619d7e1cfe264745a9`，持有 campaign 排他锁。两个前序 runner 的原始状态均为 `INTERRUPTED`、退出 `-9`，其清理回执确认工作组已清空。新版 runner 于 2026-12-11 08:00:24 EST 启动等待，实际交接回执为 10:28:55 EST。交接时三格 GRID 自然退出，PU 和 QU 在已提交阶段边界接续。
- 六项暂缓均为 `PENDING` 且派发资格 `DEFERRED`，尝试数为零。六个权限 `0500` 的实际围栏目录为空，device、inode、uid 和权限与安装记录一致，运行账户检查无写权限。队列、交接回执和持久 policy revision 1 均允许 LLaMA PU、QU。
- 授权范围为 72 格 `COMPLETE`（71 GRID、1 LETTER）、1 格 `FAILED`（Instruments causal DO QF）、1 格 `ACTIVE`（LETTER QU）。Instruments causal DO QF 的 attempt 001 在第 554 步后失败，下一步的 row 124774 旧／当前候选 replay 差 `0.010052144527435303` 越过有效阈值 `0.01`，真实退出 1。验证回执至 step 500，没有测试结果。QU 已完成 384 次训练更新及 6 次验证，Normal 在运行，snapshot 为 selected step 64。当前 QU 若成功，协调器仍会因 QF 状态 `FAILED` 收尾为 `BLOCKED`、退出 2，六项继续暂缓。该预期源自实际 `formal_dispatch.py` 的 `terminal()` 和退出逻辑。

## 已完成实验

- 71 个 GRID 完成单元的 attempt 终态、job、effective config、实际 cwd、已保留 B0 本地载荷大小和运行记录的 SHA-256 均与冻结单元对应。各 GRID 格为 seed 42，独立原 B0、冻结参考、600 步和 9,600 个 Normal 训练窗口。逐格核对训练步数、六个各 512 用户的验证回执、Recall@5 最大及同分取早的选模结果、原生 beam-10 的五条件 receipt 和预测字节数。验证与测试可共享用户，冻结轴记录的完整验证行与测试行交集为零。两格 `best=last` 共用同一权重及五条件回执。独立读回计 140 组不同物理 GRID checkpoint 预测，组内均有五条件。
- 已完成的 LLaMA PU 与上述 GRID 的 worker 快照均为 `e73fd021ef48fcf033692c18a43312c65c304713`。PU 从 LETTER Instruments A0 step 8240 接续，六次 Int8 训练段 checkpoint 和 BF16 Normal 验证回执的配置、样本轴及 1,536 个训练窗口一致。PU 最佳 step 64，Hit@5 为 0.109375，六个验证分数依次为 0.109375、0.107421875、0.107421875、0.103515625、0.1015625、0.10546875。所选 checkpoint 源自 attempt 001，Normal 的 24,772 行源自 attempt 002，S2、S3a、S3b、S4 各 24,772 行源自 attempt 003。pipeline 对已有完整 stage 去重计数。PU 正式评估为单卡 canonical 次序。历史 B0 Normal 原始运行双 rank，各 12,386 用户，四个 B0 Shuffle 为单 rank，沿用此前已独立核对的全量合并与碰撞修正证据。
- 另写 `independent-ranking.py` 直接从两个完整预测文件复算。GRID Beauty token-causal ED Beam-PU 选中 checkpoint 的 Normal 覆盖 22,363 名用户，39 个 out-of-catalog 候选，零重复候选、零分数 ties。校验原始 float32 score 比特、每个 K 的排名、目录合法性及每行指标，均值与原记录最大差 `4.82e-10`。合成重复目标边界行仅作评分公式校验，配对目标在第 2 和第 7 位时原生 Recall@5 为 0.5、Recall@10 为 1。真实这份文件没有重复目标。
- LETTER PU Normal 覆盖 24,772 名用户且 row index 全部连续，核对 stable descending 排序、934 个并分用户、1,059 个无效 SID、4,871 个碰撞候选、122 个碰撞目标及零重复候选。16 项指标的均值与原记录最大差 `3.89e-16`。真实第 418 行的目标组有两个 item、SID 在首位，ItemNDCG@5 的组内均值为 `0.8154648767857288`，SID NDCG@5 为 1。完整数字见 `independent-ranking.json`。

## 五条件 B0 对照与投影

- `baseline.json` 提供 50 个数据域／模型／协议条件中的 48 个匹配值。使用的 GRID 检查点 hash、完整测试标志及可取得的用户分母均从固定 Git 原件读回并比对。Beauty 和 Instruments 普通 ED 的 S2/S3b 源自 Seed 42 Shuffle Supplement G1/G3。六个 token-causal ED／causal DO 的 S2/S3b 取自固定的 `grid-decoder-only` 分支历史 Follow-up 正式回执。Toys 普通 ED 的 S2 和 S3b 未查到同一 B0 hash 的正式结果，没有借用另一架构或 seed。其余条件的历史原始阶段记录保留。LETTER 五条件沿用已审的 A0 B0 精度、样本轴和 CCE。`extract-baselines.py` 与 `baseline-originals/source-manifest.json` 给出原文、源位置、绑定和 SHA-256。历史原件上缺显式用户数的普通 ED 条件标记使用同域已匹配的 full split 轴。
- GRID 的 S2 按归档 `keep2_shuffle_suffix` 固定前两槽，S3a 按 `shuffle_3` 固定末槽，S3b 按 `keep1_shuffle_suffix` 固定首槽，S4 按 `shuffle_4` 作用于四槽。Normal 没有 Shuffle。置换允许恒等，seed 2026 的散列输入含 dataset、用户、历史位置及条件标签。同一个用户或历史位置便于跨格复核真实置换。
- 直接读取 Beauty token-causal ED Beam-PU 选中 checkpoint 的五份完整预测。按冻结协议重新生成四个 Shuffle 条件各 159,966 个历史 item 置换，逐条与原文一致，五份预测 SHA-256 均与各自运行回执一致。五条件的 22,363 用户／历史／目标顺序轴完全相同。`independent-shuffle-check.py` 和 `independent-shuffle-check.json` 保存复核入口和结果。仅检查固定位置可以接受条件内的其他置换，本检查逐行重算实际散列选择。
- 压缩候选投影保留每用户历史与目标、每个候选 SID、原生 K=5 和 K=10 排名，保存并分和非默认排名例外的精确 score。严格排名的普通行省略 score 数值，所有原始录入分数的有限性、float32 字节及排名一致性已在投影前读取源记录校验。绝对分数与 loss 来自原件或运行回执。历史 B0 归档指标的可复算范围以已取得的原候选及前一轮的非作者材料为准。

本次为现有产物技术验收。B0 和大模型分片的全文件重哈希沿用冻结收据，未重复读取所有模型载荷。本次独立排名检测范围为两个完整条件，全部条件的独立复算和投影覆盖见同包主审核记录。
