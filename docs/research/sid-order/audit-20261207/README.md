# GRID／Semantic ID 既有实验材料审核

核查日期为 2026-12-07（America/New_York）。范围覆盖 GRID/LETTER 的正式下游运行、历史约定范围的 Shuffle/MLP/attention、与后续诊断有关的上游资产，以及当时未完成或停止的相关路线。四个我方分支分别补发布或修正导航，其他分支的结果见[只读整改清单](JUNIOR_READONLY.md)。本轮只读核查与已保存输出的 CPU 复核，研究模型训练、重评、诊断采集和 IPA 实现均未启动。

## 实验身份与覆盖

- [LLM 逐运行表](llm-runs.tsv)登记 9 个独立训练。A0/A1 Instruments、Beauty A/G3/A′/B、Instruments B 和 Beauty ED 为我方的 8 个 seed 42 模型，各自完成五条件。共享 main 的 Beauty 单任务由 Jingchen Yin 独立训练，seed 42、8,212 updates，选 step 6160，完成 N/S3a/S4；我方原 A 为 8,214 updates。二者共用三件 Beauty LETTER 数据原字节，各自的 adapter SHA、训练调用和权重选择不同。A′、B 和 G3 也各有自己的权重身份。
- Beauty B 与 Instruments B 修改 Decoder-only 主体中历史 SID 的可见信息，历史 SID 双向，目标仍按因果序列预测。Beauty ED 则同时有双向编码和因果解码，复用 LLaMA 主干和 LoRA，包含四个独立 cross-attention 模块。正式训练 seed 42，cross-attention 初始化 seed 314159，选 epoch 4 / step 8214，独立初始化 seed 未增加训练数。Beauty ED 真正执行版本为 `00693c7b793a5f2e6528159efe1617155bc36e50`，其结果原发布为 `59e5973fff6ab36bf482e8b85eb2f5caec5ea13a`。 [ED 固定执行代码](https://github.com/woobowen/recommend/tree/00693c7b793a5f2e6528159efe1617155bc36e50/lc_rec/beauty_llama_ed)
- [GRID 逐 checkpoint/run 和评价矩阵](grid-runs-and-evaluations.json)登记 45 条唯一训练/历史 checkpoint 身份、126 条保存评价观察。个别早期 A 路线只有继承 checkpoint 和后续评价的身份。普通 Qwen GRID 三域 baseline、同权重复评价、旧 A 路线及后来的架构实验各自登记。Beauty 最新架构对照目录的普通 ED seed 42 与五 seed 普通 ED 的 stage_result 原字节相同、best 6500；旧 Beauty baseline best 12500 另列。Instruments 普通 ED 和架构目录的双向普通控制复用同一 checkpoint，控制另列评价。 [GRID 架构运行目录](https://github.com/woobowen/recommend/tree/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order)
- GRID 因果 Encoder＋Decoder 与 Decoder-only 各结构分别有 Beauty seed 42、Instruments seeds 42/43、Toys seed 42，共 8 次训练和 40 条正式评价，12 条首发、28 条补评/后续。Beauty/Toys 普通 ED 和 MLP 各自每域有 42–46 五个种子，共 20 次独立训练；原三域 MLP 另有 3 次训练。小型 LETTER GRID/TIGER 的 Beauty、Instruments、Yelp 各有一次 seed 42 训练。该历史 Instruments 训练 best 5400，我方用同固定 SID 的训练 best 5200，也是 seed 42。共同目录的 GRID RQ-KMeans 重新拟合并训练 best 5700，一次 seed 42，完成 N/S3a/S4。
- 原六任务全参、offload、LoRA 和 Qwen 预跑各保留实际阶段。旧三任务 LLaMA 到 2950 step 停止。旧 V1、A800 学长 Shuffle、预跑、恢复、CPU 收尾、bootstrap 和重复发布按原角色保留。已知真实历史 Parallel 正文未恢复。Instruments LLM ED 当前无安排，缺少它的配置、权重和结果符合本轮范围。

## 数据、训练与评价接口

| 证据族 | 数据和运行绑定 | 指标及限制 |
| --- | --- | --- |
| LETTER Instruments A0／A1／B | 三个模型共用原 LETTER index、inter、item，24,772 个测试用户。9,922 物品对应 9,897 个完整 SID、23 个碰撞组、48 件物品；122 个测试目标落在组内。LLaMA 基座 revision `4782ad278652c7c71b72204d462d6d01eaaf7549`，Qwen3 为 `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`。A1 保存 tied input/head 的身份和参数范围。 | Prompt0、最多 20 件历史、response-only 目标。既有 LLM 正式评价记录 beam20/return20、位置码约束和 CCE，具体精度、模板覆盖、分片、结束符、无效候选和选模以各运行冻结记录为准。 |
| Beauty A／A′／B／ED／G3 与 main | 22,363 个测试用户，Beauty LETTER 12,101 物品、12,088 个完整 SID、11 个碰撞组。G3 与 LETTER inter/item 同字节，G3 的 12,101 个完整 SID 各自唯一，index SHA 不同。A/A′/B、G3、ED 与 main 的代码、训练/选模和 adapter/selection 见逐运行表。 | ED 记录原候选序、合法位置和实际解码约束，正式保存的是最终 Top-20 及序列分数。其全量指标和四模型 paired 以固定用户轴核算。main 从自己的 checkpoint 和自己的评价实现出发。 |
| GRID 原普通 ED、因果 ED／Decoder-only、历史 MLP | 原 GRID Instruments 商品轴为 10,611，测试分母 27,530。Beauty/Toys/Sports 的历史数据、模型、上游归属和复用关系见 GRID 矩阵及运行清单。Beauty/Toys 某些历史 MLP 使用外部 RQ-VAE SID，其中 Toys 唯一 producer 仍受历史配置冲突影响。 | 原 GRID 架构比较用原 beam10、合法前缀限制关闭、完整 SID 首次命中。普通 GRID 的 native Recall/NDCG 和后来统一 SID/CCE 各沿原 evaluator。Toys／Sports 后补路线是否有全量候选以各自 run 证据为准。 |
| 固定 LETTER 下游 Normal | `390df9f508b7…` 运行采用同 LETTER 输入、9,922 物品、24,772 用户、206,153 交互。训练、验证、测试分别依原有 S[:-2]、S[:-1][-21:]、S[-21:]。原 causal collator 假设、TFRecord shuffle 未设置显式 TF seed。随机初始化，T5 风格四层 ED、共享 SID embedding，验证 Recall@5 最大值选模。 | Beam10 保留原顺序、FP32 分数位模式和 native top-k。原生 Recall/NDCG 与统一 SID/CCE 的分母、重复候选及排序分别保留。 |
| 共同目录 GRID 重新拟合 | 实际运行 `b08c63940f5351dce63dc4cb8a0f9c6f1d8ac86e`。按 ASIN 对齐历史 Qwen 向量到同一 9,922 商品，重拟合 RQ-KMeans，原规则增加碰撞编号得到唯一完整 SID。真实权重最佳步 5700。 | 同权三评，各 24,772 用户。独立新增 CPU 复算覆盖候选、原生值、排序、统一指标和逐用户结果。Title＋Categories 的旧 GRID SID 筛选/重排属于另一件资产。 |

标准四活动槽为 S2 位 3/4，S3a 位 1/2/3，S3b 位 2/3/4，S4 四位。LETTER V2 保存完整 token ID，按 protocol、随机种子、全局用户行、可见历史物品序号和拒绝计数经 SHA-256 取模，包含恒等排列；原 V1 S3 和 S4 分别只抽 5、23 种非恒等排列。GRID 架构实验使用自己的 eval seed 2026 和哈希键，GRID 共同目录的 V2 使用其实际输入桥与键，不能仅按活动槽推定跨实现抽样相同。干预处理每件可见历史物品当前的四码，保留物品时间次序、目标、padding 和完整 token 身份；模型实际读取的位置和上下文随实验定义变化。每项条件是否按同用户和同 checkpoint 配对以对应记录为准。 [LETTER V2 源码](https://github.com/woobowen/recommend/blob/029bf12d9746a04d0d108cc4d70a0a3289368f64/lc_rec/shuffle_v2/core.py)

## 复用起点

| 起点 | 可直接使用的材料和本轮验证 | 剩余条件 |
| --- | --- | --- |
| A · 从已保存输出复算 | legacy 27 条 GRID 候选全量恢复和复算 706,641 个用户条件；LETTER/G3 V1 12 条条件 8 组配对；GRID fixed32 attention 26 组、9,984 条旧口径数值；LETTER V2 A Beauty、G3、A0/A1 Instruments 的 320 个均值和全量声明比较差值；ED 五条件全量候选和四模型 944 行统计；固定 LETTER Normal 和共同目录重拟合的全量候选按各自原评价复算。学弟的 40 份五 seed 保存测试重聚合，12 条分类纯度指标用原标签重算。 | GRID 架构 40 条和五 seed、部分原普通基线无现成全量逐用户候选，已发布的汇总或固定样本分别可用。DPO/GRPO、模型前向、新 logits 等没有通过离线检查验证。 |
| B · 从固定 checkpoint 前向或重评 | 我方 LETTER 基座、tokenizer、SID、划分、选中 adapter/selection、正式运行和恢复路径按逐行映射。服务器本轮定向检查了对应选择记录、文件存在/大小与 ED 小型完成记录的哈希。GRID 正式权重及部分外置 Release 有各自内容身份。 | 模型访问依权限和实际环境。未重载权重、未批量复验大型哈希、未调用模型。普通 baseline Beauty 以前存在的资产与近期使用的 G3 按语义配对分别引用。 |
| C · 从原初始状态重跑 | 近期开源主要配置、真实请求、冻结脚本和实际启动日志较完整。GRID Instruments TFRecord 未显式设置 TF seed，老实验生产者绑定有限。 | 大型 base、外部源码和原运行环境取得后才能实际验证。有 seed 的缺失初始权重只能据源码重新构造，前置配置无法证明原初值逐字节。 |
| D · 从中间点续训 | 部分 LLM 作业目录保留 trainer_state、rng_state 和 scheduler，历史恢复诊断在对应运行目录。 | 零散状态和 LoRA adapter 不足以证明 optimizer／scheduler／RNG／数据游标闭合。原 six-task 和 FA2 的续训证据按各自专门记录处理，普遍精确续训仍无结论。 |
| E · 重建上游 | 共同目录可定位既有 FP32 Qwen 向量、行映射和重拟合量化代码、seed、内部 residual 归一化。Beauty G3 获得原 item/ASIN 和有效 SID。 | 历史 Qwen 完整权重 revision 的唯一性、Sports/Toys 部分外部 ASIN、外部 LETTER 量化原中间态及授权模型需分别确定。旧资产筛选和重新拟合有独立来源。 |

## 后续诊断的材料

- 对目录熵、频率基线、分码位身份和同前缀分组，先绑定原 index、inter/item 或 TFRecord 与 checkpoint 的真实 item 轴。共同目录和 LETTER 的训练目标计数可从原交互、原切分恢复，现成频率表逐实验核对。Toys/Sports 最初 Amazon ASIN 到内部编号的历史桥仍需补证。后缀应依据实际量化/冲突流程，去重编号与量化 codebook 的含义不同。
- 对模型预测熵、逐位 NLL、真实码概率和排名，完整逐步 logits、归一化前后、gold-prefix 与束内实际前缀均需要按设计采集。最终 Top-k 包含候选顺序和部分序列分数，可以分析其覆盖范围内的候选、排名和合法性。旧诊断 fixture、图像和汇总范围小。
- 对静态 embedding、秩和相似性，现存上游向量、量化器状态、最终 SID 输入/输出头和 tied 权重记录按资产取得。原量化 latent、residual、重建、初始或 grounding 早期矩阵的保存依运行；本轮未从模型读取权重或计算秩。对动态 hidden state 仍需按模型/层、历史和 query、取值点、原位置/物理位置、生成前缀、mask、dtype 与 cache 新采集。
- 对 attention，已有固定样本原逐头或聚合数组、样本轴、两类 beam 路径和代码。26 组复算使用归档允许的聚合范围，八组正式 fixed32、历史 MLP fixed32 与学弟五 seed 的 4,000 条固定样本分别引用。注意力修改代码或边界诊断不证明全测试 attention 已输出。 [上游和注意力核查](UPSTREAM_AND_ATTENTION.md)
- 对 beam 路径与同前缀评分，完整候选表可复核最终排序、目标和分数，可使用的 fixed32 祖先链只覆盖原采集样本；全量父索引、步内淘汰以及完整合法同前缀评分仍需新采集。
- IPA 可从已绑定的模型、训练划分及训练入口继续讨论。既有正式测试候选不进入训练用途，未见同时经训练划分、生成来源和概率覆盖验收的正式训练候选池。奖励与 reference、位置级信用分配、候选数及算法留给下一轮设计。本期已退出的 LC-Rec 消融、宽范围 SID 连续比较、额外固定顺序、B-E16/B-E17、SOTA、迁移和其他优化保留现行状态；mask/NTP 属学弟后续授权。

[本轮非作者审读记录](NONAUTHOR.md)列出直接检查的原件、代码与验证范围。

## 实际补齐与验收

| 分支和对象 | 整改前 | 本轮整改、验证与剩余 |
| --- | --- | --- |
| wbw-grid 两次 Instruments | 根 README 仍称正式前。共同目录正式报告有结果和原档案，Git 导航缺少一处可复核的完整候选对应。 | 修正 README 和原结果入口，公开保存当前完整复算回执、原 ZIP SHA、候选与逐用户原字节标识、服务器取得路径。三个正式候选原文件逐个从用户原 ZIP 核对收入此次用户包，new-server 定向确认同名文件尺寸。大 checkpoint 与 raw 向量留原位置。 |
| wbw-lc-rec 历史入口 | V1 历史范围清楚，已完成 V2、A′/B/ED 分散。 | 追加现行版本导航，沿固定来源复算原候选。原 V1 运行、评价和指标原件保留。 |
| wbw-lc-rec-shuffle-v2 | 三个 A′/B 终态目录缺一部分原 argv、事件或阶段终态。正式结果入口分散。 | 从服务器恢复 23 件原件及 3 份来源说明，8 件同字节材料复用。核 JSON/JSONL 解析、应按角色计算的事件、Git 对照及提交后回读。已发布方案、失败记录与当前选择分别保留。ED 实际正式完成并连接正式结果。 |
| wbw-sid-order | 原 21 条条件及后续补证仍是较早归档入口。 | 补当前全范围两份矩阵、复用与诊断、协作者清单、当前复算工具。归档索引原有 21 条和历史授权身份保留。 |
| main、其他负责人和冻结历史 | 分支或 Release 附件与真正源码版本偶有时间错位。 | 完成只读核查及逐项验收建议。对已有补件更新判断。历史缺件或新研究需采集材料仍带各自状态。 |

现行规则从 `/home/addaswsw/recommend/{AGENTS.md,PROJECT_RULES.md,REMOTE_EXECUTION.md}` 实读，三份均 v1.5。目录扫描发现该路径无 Git 元数据，实际工作副本是 `/home/addaswsw/recommend-worktrees/sid-extensions-p0`。按 Windows OpenSSH `new-server` 定向确认主机 `zwlab-01` 的两张 RTX 4090 均 1 MiB、0% ，GPU compute-apps 无记录；定向项目进程未命中。正式运行均沿既有记录收尾。本轮无安装、无系统设置改动、无 GPU 计算和模型载入。Git 发布只在四个已确认分支向前推进，使用独立暂存索引。

内部修正 R1 处置了 V2 审计工具的数组轴错读，按历史 `comparison` 字段配对后四份全过，历史数组和统计保持原身份。独立审核由 GRID、LLM、归属/上游三名非作者实际读取源文件和运行材料完成。用户包保存校验、分支公开内容归属、历史与现行 SHA、逐文件来源、差异、非作者记录及发布回读。网页二审仍需用户提供该 ZIP。

## 二审勘误

用户于 2026-12-07 确认二审通过。以下三项用于解读已交付的审核包。

- 原包《LLM_NONAUTHOR》里的 7 个已存在原件应为 **8 个**，其中 Beauty B 4 个、Instruments B 4 个。两个清单中标记为已发布的路径均按冻结比较提交核对过 SHA-256。 [Beauty B 原件清单](https://github.com/woobowen/recommend/blob/47eb914f3e03cb727cb8d88a3a648faaa5eb7254/lc_rec/beauty_history_attention/evidence/formal-results-20261129/terminal-originals/MANIFEST.json) · [Instruments B 原件清单](https://github.com/woobowen/recommend/blob/47eb914f3e03cb727cb8d88a3a648faaa5eb7254/lc_rec/instruments_history_attention/evidence/formal-results-20261203/terminal-originals/MANIFEST.json)
- 原包《GRID_REVIEW》中的五 seed launcher／audit 待补项已闭合。5 组已发布源码快照中，21 条 launcher／audit 路径逐条匹配对应原运行 manifest 的 SHA-256。LETTER TIGER 已有三域 best 权重入口、源码快照、正式日志、失败记录和碰撞说明。历史未保存的全测试逐候选仍是已注明的范围限制。 [五 seed 源码快照](https://github.com/woobowen/recommend/tree/74911e3ce668e265a8c3e7bc9a3929ae9247f11a/5seed%20Results/delivery/source_snapshots) · [五 seed 原运行清单](https://github.com/woobowen/recommend/tree/74911e3ce668e265a8c3e7bc9a3929ae9247f11a/5seed%20Results/delivery/runtime_records) · [LETTER TIGER 运行与碰撞说明](https://github.com/woobowen/recommend/blob/74911e3ce668e265a8c3e7bc9a3929ae9247f11a/LETTER%20SID%20%2B%20TIGER/README.md) · [权重资产清单](https://github.com/woobowen/recommend/blob/74911e3ce668e265a8c3e7bc9a3929ae9247f11a/LETTER%20SID%20%2B%20TIGER/assets.json)
- 五 seed attention 采用 Beauty、Toys 各 100 名固定用户，共 **200 个数据集内用户身份**。跨五个 seed 为 **1,000 个用户 × seed 案例**，四模式共 **4,000 条记录**。 [固定样本目录](https://github.com/woobowen/recommend/blob/74911e3ce668e265a8c3e7bc9a3929ae9247f11a/5seed%20Results/attention/catalog.json) · [导出核验](https://github.com/woobowen/recommend/blob/74911e3ce668e265a8c3e7bc9a3929ae9247f11a/5seed%20Results/attention/export_verified.json)
