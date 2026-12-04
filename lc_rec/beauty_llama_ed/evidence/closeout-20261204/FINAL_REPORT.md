# LETTER Beauty LLaMA ED 正式前收尾

执行版本 `00693c7b793a5f2e6528159efe1617155bc36e50` 在 new-server 的 `/data/bwwu/lc-rec/beauty-llama-ed-20261203/releases/00693c7b793a5f2e6528159efe1617155bc36e50` 完成只读部署。服务器逐成员回读 331 个文件，SOURCE 清单 SHA-256 为 `d138b79c03f424215be46cfe7808cbe0b44e7b1140f8c8a05ca5334806dfe2a5`。正式作业未启动。已验证的实现进入最终网页二审和后续正式启动指令之前的阶段。

## 上一轮发现与实测处理

| 发现 | 本轮处理与核验 |
| --- | --- |
| 正式资源限额与修复路径的保守外推冲突 | 训练/生成内部 60/48 h，训练/评价 runner 分别 61/49 h，链累计 110 h。真实部署打印 `219600`、`176400` 秒 runner 请求。内部分别为训练 `216000` 秒、生成 `172800` 秒，两项 CPU 各 `600` 秒。旧 58/46、59/47、106 h 留在历史报告。现在按真实 attempt 墙钟及每项子阶段的已耗时累计。硬超时留下完整 checkpoint，部分写入不登记为恢复点。各阶段独立扣减，CPU 用时计入评价 runner 及整链一次。 |
| 原行以位置索引误取，修正包缺 10 名 final | 从实际 assignment、generation-spec、五预测轴和 numerical_policy 得到三 cohort 的并集。按源文件字节选出 20 行，对照 12×5 实际条件及 48 次独立重推 Shuffle。旧包同为 20 行的反例按集合和样本比对被拒绝。 [V2 原件说明](v2/README.md) |
| 修复预跑 commit 与新执行门禁失配 | 旧 7B 运行、原始 generation.json、完整回执和哈希保留 `d372569b26a377db598d5e6cdc9b57b195e1ca71`。现场新旧 export 相比有 322 个控制范围之外的成员逐字节一致。改变的是控制代码、预算与说明。最终部署用既有 LETTER 解释器、实际数据及 V2、A/A′/B 和 evaluator 的归档身份通过核验。符号链接、清单漏项、字节漂移、不匹配原证据、缺真实最终审核或授权的门禁反例均拒绝。 [新版源码差异](closeout-vs-prior-execution.diff) |
| 两个 runner 缺自主接续 | 同一外部授权固定源、输出根和实际 GPU UUID。新服务器 controller 在训练成功、进程组清收、四个 Normal 验证和选中状态与资产核验后自动接评价。8 组隔离实跑使用原字节 Beauty runner。覆盖回执丢失、重入、控制进程失联、恢复 attempt、失败/缺选模/清收不明、GPU/锁占用、硬超时、停止后续提交。 |
| 新旧选模口径不同 | ED 的 44,726 条真验证输入保留尾批 6 条真样本、2 条填充的执行形状，分母与 loss 仅含真样本。历史 Beauty A′/B 保存旧口径，缺相应逐行 loss，无法确定最优 epoch 是否受影响。无重跑。 |

## 预算及运行边界

磁盘首启预留 28 GiB（30,064,771,072 字节），运行保护 8 GiB（8,589,934,592 字节），观察周期 900 秒。一个阶段的旧 attempt 通过 runner 原 ID 与清收终态入账，子阶段 journal 写出启动时间和真实退出；硬杀缺尾记时以原阶段启动到 runner 终态记账。各 attempt 先计算剩余 runner 和各内部阶段额度。评价前额外保留后续 CPU 子阶段预算。等待 GPU 和操作员显式暂停时没有活跃 runner，由服务器状态独立记录。正式 runner 单次上限 96 h。

既有修复路径工程外推约 **75.7713 h**。保守预估训练约 59.3275 h，生成加原 CPU 余量约 47.7181 h。新控制层只增加 CPU 预检和接续验证。最终部署下，前置文件、环境、清单和完整历史选中状态 SHA 核验合计约 4.19 s，其中读取 1.294 GB 选中状态约 3.67 s。该量级不改变 75.77 h 估计精度。实际等待空卡时间由现场决定。 [历史外推及计时口径](../repair-20261204/FINAL_REPORT.md)

复核字节一致的 train、Data、state、模型、固定五位置 FP32 decoder、生成入口和评价器，未开新 7B 预跑。设计保持共享冻结 32 层 LLaMA 和同一 LoRA，源双向、目标因果，四处 512 维 cross-attention。训练整个 embedding 和 head，旧词表行也可更新。正式生成固定单用户 20 beam、五物理位置，复用 encoder memory 和 projected cross K/V，已退役 decoder self-cache。Prompt0、逐位 SID、EOS、20 候选及 CCE 由字节相同的入口继续执行。参数、训练轮数、数据规模、数值阈值与推荐指标协议沿用修复快照。

历史原件的界限继续适用。40 个 native 对照没有成对完整输出矩阵，cursor20 完整状态被后续状态覆盖。20 套同 logits 重放覆盖固定 logits 下的 beam 算法，自由生成的一般等价性待实际研究范围。真实预跑仅 5 次更新且零命中。正式结果按 Normal、各模型 Shuffle 相对自身 Normal 变化、模型间对照的顺序解释。

## 控制证据与修正轮次

- Round 0 读取旧预算与阶段通路，复现旧 V2 同计数漏集，核原 job 和原证据来源。在隔离范围完成控制实现、提取和初次验证。
- Round 1 进行集成和非作者复核，统一整链完成回执的 comparison 哈希格式，加入 GPU 共享锁等待、真实资产交接检查和端到端 dispatcher 验证，修复 pipeline 的阶段限额导入冲突。
- Round 2 现场确认系统 Python 缺运行依赖，控制进程改用冻结 LETTER 解释器。worker 校验真实接受请求、固定 cwd/recipe、GPU 环境、链计划和选模摘要。最新代码重跑定向测试和服务器隔离演练。
- 形式验证包括 9 项作者控制测试、独立预算和门禁反例、真实子进程超时/退出/磁盘阈值、实际 pipeline dispatcher CPU fixture、两份完整 dry-run runner payload、生产门禁负例和 8 个服务器隔离 runner 情形。真实正式模型训练与全量评价留待后续。 [服务器原始证据](server/) [非作者复核记录](nonauthor/)

历史预跑 job `letter-beauty-v2-ed-repair-final-r3` 在本轮回读时为 `SUCCEEDED`、退出码 0、进程组清收。该 runner 的旧 `capture_version` 是控制标签 `07b591e87d542701766448d6155336752eb1c36e`。原研究执行 commit 由当时 cwd、SOURCE、调用 argv、训练和生成绑定确定。runner 计算 canonical 请求摘要 `e5490cb4be988df2b5685a5722a06a6fafbe1d60235538a68f11ca25ad3bbbfb`，磁盘原 JSON 文件的哈希使用原字节并保留原样。

用户收尾授权原文按当前会话的 user message 字段原样保存。指定的上一轮网页二审独立文件未在任务附件和相关本地材料中发现。本轮采纳用户消息内给出的上一轮发现，历史 GitHub 修复和整理报告保留原文。未创建最终网页 PASS 或正式授权记录。正式 `chain start` 的一次性入口和只读 `query` 在[执行说明](../../FORMAL.md)；届时由执行方登记两份真实原文、绑定当次 run，再核接收和接续。

本轮没有安装依赖或修改系统配置。历史快照和旧包保留。两个中间控制候选的只读部署分别为 `a62154a4`、`991ecde0`，最终执行入口使用本报告指定版本。

## 固定补充与单包

执行源码和本轮 GitHub 证据发布可分别固定到执行提交和证据发布提交。单个核心 ZIP 的 GitHub Release、实际下载回读和本地交付身份见最终回执。已审大权重和完整原始档案保留在已有位置。旧 13 MiB 核心包由本轮新包替代作为当前网页上传入口。 [最终执行提交](https://github.com/woobowen/recommend/tree/00693c7b793a5f2e6528159efe1617155bc36e50/lc_rec/beauty_llama_ed) [历史修复报告](https://github.com/woobowen/recommend/blob/840cae25aa930603e89d30a2793c53e0a74b344d/lc_rec/beauty_llama_ed/evidence/repair-20261204/FINAL_REPORT.md) [原核心包](https://github.com/woobowen/recommend/releases/tag/letter-beauty-llama-ed-core-review-20261204)
