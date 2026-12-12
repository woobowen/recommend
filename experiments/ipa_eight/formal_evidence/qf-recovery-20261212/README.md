# GRID Instruments · Causal DO · QF · seed 42

**恢复训练 600/600，观察 1873.777 秒。** 截至 2026-12-12T18:51:16.244143+00:00，独立 runner 为 RUNNING。已核对 5/10 份正式测试回执，每份 27,530 人。
**正式测试尚未全部完成，QF 单元未作最终验收。**
另存 2026-12-12T18:51:18.970510+00:00 的现场快照。正在计算 last / Normal，已保存 568 行完整预测的前缀，只作持续写入证据。

[失败复现、数值控制、恢复和复核方法](METHODS.md) · [逐次观察与自审结果](evidence/self-audit.json) · [非作者源码复核](independent/replay-review.md) · [非作者结果复核](independent/outcome.md)

## 训练和运行身份

- 原 attempt-001 保留退出 1 及第 555 步失败。原 550 步 checkpoint 严格恢复后重建 551–554，再从该状态正式执行第 555–600 步。诊断没有重复计入。总共 9,600 个窗口。
- 失败行 124774 的最大概率比偏差从 0.010052144527435303 降至 0，保留 0.01 检查。新 46 步最大偏差为 0.0，末步 loss 为 0.21637273488007489。原阈值下负控达到 0.019801318645477295。
- 原 B0 是 Instruments decoder-only step 5300，验证选模 best 为 step 300，last 为 600。best 来自修复前的有效验证 checkpoint，last 含本次 46 步更新。best 指标不能解释为本次修复带来的增益。
- 实际运行提交 [`618acea26328a3b4555c1d536a72ab47ca9dd186`](https://github.com/woobowen/recommend/tree/618acea26328a3b4555c1d536a72ab47ca9dd186/experiments/ipa_eight)，固定 job_id 为 `ipa-formal-instruments-do-qf-42-20261212-02`，尝试为 `attempt-002`。
- 服务器输出在 `/data/bwwu/ipa-eight-20261209/qf-recovery-20261212/grid-instruments-decoder-42-qf/attempt-002`。runner 的 request、work.log 和 status.json 在 `/home/bwwu/grid-audits/sid-extensions-p0/jobs/ipa-formal-instruments-do-qf-42-20261212-02`。旧 campaign 的 FAILED 是保留的历史状态。

## 已核验的正式结果

采用原生 beam-10。下表显示比例及相对同条件历史 B0 的 Recall@5 百分点差。保留全精度的单次结果见 self-audit.json 和各条件 result.json。

| 权重 | 条件 | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | ΔR@5（百分点） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| best 300 | Normal | 0.08932074 | 0.10428623 | 0.07611312 | 0.08096227 | +0.094443 |
| best 300 | S2 | 0.08953869 | 0.10457683 | 0.07617437 | 0.08102820 | +0.101707 |
| best 300 | S3a | 0.08478024 | 0.10021794 | 0.07081518 | 0.07579297 | +0.087178 |
| best 300 | S3b | 0.08830367 | 0.10334181 | 0.07438205 | 0.07925859 | +0.069015 |
| best 300 | S4 | 0.08467127 | 0.10094442 | 0.07083275 | 0.07611060 | +0.050853 |

待完成或待完整回执的条件包括 last/Normal、last/S2、last/S3a、last/S3b、last/S4。不将部分文件结算为全量指标。

## 观察记录

以首个正式更新的服务器单调时钟为起点，折算 UTC 为 2026-12-12T18:20:02.467100+00:00。runner 接收与加载时间未计入。supervisor、launcher、worker 的 PID 依次为 127480、127482、127490。日志和设备占用按快照记录，显存单位为 MiB。测试期 loss 沿用最后一个已记录的训练 loss。

| UTC | 已过秒 | 阶段 | step | 训练 loss | 卡 0 显存 / 利用率 | 卡 1 显存 / 利用率 | 已有测试回执 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 18:20:30 | 27.7 | training | 558 | 0.18257610 | 1974 / 5% | 22316 / 100% | 0 |
| 18:22:36 | 154.5 | training | 576 | 0.18887894 | 2016 / 5% | 22316 / 32% | 0 |
| 18:25:06 | 304.3 | training | 598 | 0.17972615 | 2016 / 9% | 22316 / 14% | 0 |
| 18:25:21 | 319.2 | checkpoint | 600 | 0.21637273 | 2016 / 0% | 22316 / 31% | 0 |
| 18:26:11 | 369.3 | evaluation best Normal | 600 | 0.21637273 | 2016 / 9% | 22316 / 100% | 0 |
| 18:30:07 | 605.0 | evaluation best Normal | 600 | 0.21637273 | 2016 / 8% | 22316 / 35% | 0 |
| 18:35:07 | 905.3 | evaluation best S2 | 600 | 0.21637273 | 2016 / 8% | 22316 / 29% | 1 |
| 18:40:08 | 1205.7 | evaluation best S3a | 600 | 0.21637273 | 2016 / 8% | 22316 / 32% | 2 |
| 18:45:07 | 1505.1 | evaluation best S3b | 600 | 0.21637273 | 2016 / 8% | 22316 / 88% | 3 |
| 18:50:13 | 1811.0 | evaluation best S4 | 600 | 0.21637273 | 12459 / 28% | 22316 / 18% | 4 |
| 18:50:38 | 1835.8 | evaluation best S4 | 600 | 0.21637273 | 12459 / 71% | 22316 / 100% | 4 |
| 18:51:16 | 1873.8 | evaluation last Normal | 600 | 0.21637273 | 3173 / 74% | 22316 / 42% | 5 |

采样窗口内未见阻断性异常。GPU 1 的其他任务保持运行。GPU 0 在 18:50:13 UTC 的采样中新增同账号独立进程 PID 129233（10,438 MiB）。QF 保持 2,006 MiB，尚余 11,625 MiB。项目文件锁仍由本任务持有，不能排除不使用该锁的外部进程。该进程与 QF 分属不同会话，未干预它。S4 从 18:50:26 的 23,666 行增至 18:50:55 的 26,231 行，未出现停滞。共卡时段的吞吐不可作为独占性能。日志中可见 TensorFlow 旧读取接口的 deprecation warning。单次 GPU 利用率是瞬时值。设备独立性依据为标准输入 /dev/null、独立进程会话、GPU 锁、服务器文件描述符、重连查询及持续写入。未主动切断校园 VPN。

## 审核与交付范围

GitHub 发布代码、切分后的单元证据、监视和完整条件的回执。完整审核 ZIP 另含实际生效配置、原始配置轴、候选输入、全量已完成逐用户预测、活动文件前缀及原始进程采样。包内 source/mapping.json 标识两版源码及共享依赖，publication/ 对应实际回读。大型资产保留在服务器。

GitHub 版 effective-settings.json 对冻结验证行直接引用已发布的 instruments.json。用 tools/effective.py 依次传入该设置文件与 experiments/ipa_eight/formal_grid_axes/instruments.json 即可按原字节恢复，程序会验证 SHA-256。GitHub 的 failure-replay.json 省略单个用户的原始历史，进程 stat 仅保留身份字段。原始资料在用户 ZIP 中。

审核 ZIP 解压后可以在根目录用 Python 3.12 运行以下只读检查。自审核对原始记录、哈希和训练统计。非作者脚本另从候选、原始分数、排序和逐位置 Shuffle 复算，不加载任何模型。

```bash
python3 -B tools/verify_run.py evidence --full-window
python3 -B independent/verify_qf.py evidence evidence/instruments.json --require-30min
```
