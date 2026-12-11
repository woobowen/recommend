# IPA 八方法正式扩展与 QU 监视

**调度与正式启动阶段完成。** 80 格队列已独立运行，QU-LLaMA 已从原始 LETTER A0 B0 启动并完成 30 分钟正式监视。PU-LLaMA 和 GRID 在原结果目录接续。后续六种 LLaMA 已进入服务器自动队列。

## 交接和正式启动

- 初始读取为 2026-12-11 04:58:40 EST／17:58:40 北京时间。当时两个 encoder–decoder 框架各完成 24 格，decoder-only 完成 3 格、活动 4 格、待派发 17 格。PU 在最后一段达到 377/384 步。原 E runner 已成功退出。[初始现场](run/initial-observation.json)
- 新 runner 于 05:11:12 EST／18:11:12 北京时间经新连接核实存活。原协调器于 05:13:12 EST 停止领取新格，已启动 worker 继续。PU 在 05:24:49 EST／18:24:49 北京时间完成第 384 次更新，并于 05:25:30 EST 提交该训练段。新调度器保留其 1,536 个窗口和前五次完整验证，从第六次验证关口接续。四个活动 GRID 分别在 581、545、482、381 步保存并退出 0。[受理读回](run/acceptance_readback.json) · [原始交接记录](run/raw/cutover/)
- 原 runner 原样保留 `INTERRUPTED`、控制进程退出码 -9 和空工作组证明。清理信号仅涉及已停止的协调器和等待新阶段编号的空闲 PU wrapper。切换完成于 05:25:44 EST／18:25:44 北京时间，继承 52 格完成和 5 格可恢复状态。新协调器以原 canonical UUID 文件和 inode 管理两张卡。[旧 runner 清场](run/raw/runner/ipa-formal-20261210-01/status.json) · [80 格读回](run/cutover_readback.json) · [UUID 锁](run/canonical_locks.txt)
- QU 的独立 attempt-001 于 05:27:45 EST／18:27:45 北京时间启动实际训练子进程，PID 86706。其正式配置使用 seed 42、原始 A0 step 8240 和固定 Normal 排程。新连接在监视结束后仍能读回活跃 runner 和工作组。[实际启动](run/raw/attempts/llama-letter-instruments-a0-42-qu/attempt-001/stages/train-000064/launch.json) · [会话独立性](run/final_runner_query.json)

## 30 分钟正式监视

| 观察 | EST | 北京时间 | QU 已完成步／窗口 |
|---|---|---|---:|
| 起点 | 05:33:26 | 18:33:26 | 1／4 |
| 约 15 分钟 | 05:48:27 | 18:48:27 | 4／16 |
| 截点 | 06:03:27 | 19:03:27 | 8／32 |

区间 1,801.066334 秒，保留 90 条真实资源样本。QU 的 8 步中位耗时 252.97 秒。loss 为 0.08844–0.17704，KL 为 0–0.01330，gold NTP 为 0.88436–1.76655，裁剪前梯度范数为 0.59981–1.04621。最大 replay ratio 偏差为 0。首步 448/448 个 LoRA 张量实际变化，冻结版本计数保持一致，8 步的冻结张量梯度列表均为空。初始 reference 摘要与原 PU 冷启动一致。640 个候选中 587 个有效、8 个重复、6 个完全命中。32 组中 20 组零奖励并且零系数。该窗口尚未到 QU 第 64 步，QU 的首次固定验证、段末 reference 摘要、五条件测试与本卡后续方法自然接续仍待正式产生。[观察 T00](run/T00.json) · [T15](run/T15.json) · [T30](run/T30.json) · [窗口复算](run/window_summary.json)

| GPU | 截点任务 | 采样峰值已用／最低空闲 |
|---|---|---:|
| 0 | PU 正在跑 Normal，1,961/24,772。Beauty decoder-only Beam-QU 在评价 S3b | 23,397／687 MiB |
| 1 | QU 训练 8/384。Instruments decoder-only QU 评价 S2，Toys decoder-only QU 评价 S3a | 21,808／2,276 MiB |

PU 已完成六次固定验证，best step 64，Hit@5 为 56/512。第六次验证后于 05:36:25 EST 启动 Normal 全量测试。Beauty decoder-only Beam-QU 在第 532 步保存并安全暂退，随后于 05:40:44 EST 从该 checkpoint 恢复，完成剩余 68 次更新至第 600 步，再继续正式评价。监视中 GPU0 有 14 个样本为 0 GRID、76 个为 1 GRID，GPU1 全部 90 个样本为 2 GRID。主机最低可用 RAM 229.0 GiB，最低磁盘余量 2.00 TiB，CPU 非空闲且非 I/O wait 约 6.33%，I/O wait 约 0.013%。未发现 OOM、非有限更新、异常退出或主机资源准入阻塞。[事件原始行](run/raw/campaign/events.jsonl) · [资源原始行](run/raw/campaign/resources.jsonl)

截点 GRID 共 52/72 完成。普通 ED 24/24，token-causal ED 24/24，decoder-only 为 4 完成、3 评价、1 已存档等待恢复、16 待派发。等待的是 Instruments decoder-only Beam-QU 的 step 381。LLaMA 的 PU 在评价，QU 在训练，Beam-QU、Beam-PU、PF、QF、PLU、QLU 均已登记等待槽位。活动队列没有失败或阻塞格。[80 格状态](run/T30.json)

## 时间估算

普通 ED 实际完成于 12-10 17:40:12 EST／12-11 06:40:12 北京时间。Token-causal ED 实际完成于 12-11 03:28:52 EST／16:28:52 北京时间。PU 末次训练更新实际完成于 12-11 05:24:49 EST／18:24:49 北京时间。

| 项目 | 中心 EST | 中心北京时间 | 快慢情景 EST | 快慢情景北京时间 |
|---|---|---|---|---|
| PU 五条件技术产物 | 12-12 04:09 | 12-12 17:09 | 12-12 02:44–09:07 | 12-12 15:44–22:07 |
| QU 384 更新 | 12-12 09:42 | 12-12 22:42 | 12-12 07:54–13:19 | 12-12 20:54–12-13 02:19 |
| QU 完整评价开始 | 12-12 10:02 | 12-12 23:02 | 12-12 08:10–13:46 | 12-12 21:10–12-13 02:46 |
| QU 五条件技术产物 | 12-13 08:00 | 12-13 21:00 | 12-13 04:43–16:40 | 12-13 17:43–12-14 05:40 |
| 全部 LLaMA | 12-19 09:39 | 12-19 22:39 | 12-18 20:47–12-20 19:54 | 12-19 09:47–12-21 08:54 |
| Decoder-only 与全部 72 GRID | 12-11 15:03 | 12-12 04:03 | 12-11 12:23–21:23 | 12-12 01:23–10:23 |

计算使用 QU 实测更新速度、PU 实测 Normal 推进 1,191 人／900.11 秒、既有 E 同一路径五条件 BF16 时长、既有各方法实测更新、已完成 decoder-only 的正式阶段记录和当前 GRID 阶段。PU 当前条件的中心耗时对实际并行速度和历史原生速度取平均，后续条件沿历史数据。GRID 中心以三个有效槽位估算，快慢情景为四／两个，包含尾部等待及 BF16 阶段准入。情景区间依赖持续可用资源与正常收尾。事件和预测分别记录。技术产物与科研验收有各自的状态。[估算输入、条件和结果](run/eta.json) · [复算程序](estimate.py)

## 执行条件与证据边界

| 范围 | 生效条件 |
|---|---|
| GRID | 普通 ED、token-causal ED、decoder-only，各含 Beauty、Instruments、Toys，每个组合 8 方法，seed 42。各域和框架沿用配对 SID、权重与原 B0。每格 600 updates、B=16、G=10、chunk 10、6 次 512 条 Normal 验证。Recall@5 取最大，同分取早。原生 beam-10 对 best 与 last 进行五条件测试，同权重复用。 |
| LLaMA | LETTER Instruments、LLaMA-7B A0、seed 42、独立 A0 B0 step 8240。每格 384 updates、B=4、G=20、chunk 5、6 次 512 条 Normal 验证。Int8 训练、独立 BF16 验证和评价。Hit@5 取最大，同分取早。best 执行原生 beam-20 的 Normal、S2、S3a、S3b、S4 完整测试，last 保留。 |
| 方法 | PU 和 QU 使用位置命中和连续前缀命中。Beam-QU 和 Beam-PU 使用当前 actor 的 beam 候选和逐 token 条件概率。PF 和 QF 只对奖励施加 0.40／0.30／0.20／0.10。PLU 和 QLU 在各自分量上按逐位置中心化的 4×δ 赋值。原生 gold NTP、KL、原始候选处理和评价范围沿已审核方法。 |
| 派发 | 顺序为 PU → QU → Beam-QU → Beam-PU → PF → QF → PLU → QLU。每卡保留一个完整生命周期的 LLaMA 槽和至多两个 GRID 槽。阶段资源由 canonical UUID 锁、当前 GPU 观测、实际占用、历史阶段峰值和主机可用内存共同控制。GRID 三框架顺序和框架完成门槛沿旧正式协议。 |

80 格固定矩阵的前 73 行与第一轮正式矩阵一致。历史 104 格、88 格预跑和原 73 格冻结记录可沿原提交审读。旧源码 `e73fd021ef48fcf033692c18a43312c65c304713` 继续执行原 PU 和所有 GRID，新增七格使用 `242bb992b8a23805e0b3f64518c3d6a80ecda026`。新、旧部署的 210／209 个文件均经过服务器逐一核对。原 E 作业 `e-formal-20261208-01` 已在旧正式队列接管 GPU1 前成功结束。

## 工程验证

- [方法和恢复 fixture](verification/llama-fixture.json)覆盖八项配置、实际子进程退出码、精确阶段接续和跨方法恢复拒绝。
- [派发和防重 fixture](verification/dispatch-fixture.json)覆盖 UUID flock、两个物理槽位的准入逻辑、同卡 GRID 安全暂退与补位、原 73 格继承及丢失协调器后的 checkpoint 路径。
- [旧组进程 fixture](verification/handoff-proc-fixture.json)使用实际 Linux 进程、pidfd 和 runner 清理。GRID 用假 checkpoint 到达可恢复点，旧协调器的僵尸子进程状态返回真实退出码 0。仅停止 fixture 内的旧协调器和等候下一阶段的 wrapper，清理最终为空。
- [服务器 CPU 定向验证](verification/remote-cpu-check.jsonl)在真实 LETTER 原始 A0 资产和验证轴上运行绑定检查，以小张量进行八方法训练路径核验。脚本、依赖模式和输出可回读。历史 GPU benchmark 和 TorchInductor 生命周期报告继续作为已测资源与收尾先验。首次 CPU harness 的 CUDA 环境继承、CPU accelerator 选择，以及本地 runner fixture 的部署描述文件已修正。这些修正仅涉及限界工程验证，正式源码和环境有固定发布与部署身份。
- [独立非作者复核](verification/independent/NON_AUTHOR_REVIEW.md)包含源码字节、方法和恢复检查、真实独立 Linux 进程 fixture 及正式证据复核。测试使用温和规模，保持正式训练、验证和测试预算。

## 查询、恢复和交付

服务器输出仍使用原逻辑 campaign `/data/bwwu/ipa-eight-20261209/formal-runs/ipa-72-grid-1-pu-20261210`。新 runner 的目录是 `/home/bwwu/grid-audits/sid-extensions-p0/jobs/ipa-formal-eight-20261211-01`。新 SSH 会话能够查询已受理的作业。恢复前应读取相同 job 与 `cutover/` 记录。前一 runner 已验证退出且工作组清空时，沿[正式入口说明](../../FORMAL_LAUNCH.md)中的接续命令执行。

当前窗口和交接所需的原始行、进程及关键配置公开在本目录。统一 ZIP 同时收录其余实际所需的服务器文件、读取边界、两套固定源码、完整非作者证据和既有只读初始抓取。输出采集保留文件级时间、原始字节与截取范围。模型、数据集和 checkpoint 张量继续在服务器对应资产路径保存，由配置与身份文件指认。系统软件包、语言依赖、工具链和环境配置无新增。
