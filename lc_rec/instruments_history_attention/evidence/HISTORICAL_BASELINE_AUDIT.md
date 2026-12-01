# Instruments LETTER-LC-Rec 历史 A 核查

历史 A 取自团队已完成的 LETTER 作者 SID＋huggyllama/llama-7b SeqRec。正式训练与 Normal 生成共用 RUN `4c6a83d9ba42dc2fe737792759e410ef1874da76`，作业 `letter-a0-20261112-normal-det-seed42-r0`。Normal 最终评估发布 `55a1371da28a45a2ec81ceee7bd82fd42b7192d5`。同一 adapter 的 Shuffle V2 生成 RUN `e2f54ebd2d7709821de1071693f91644f5ed9a30`，完成结果发布 `457c1c60853582693633cdae741e883f2bf2d643`。在 `wbw-lc-rec-shuffle-v2` 可取得完整方法、历史发布和正式结果入口。GRID SID、交集数据和 Qwen 路线各自独立。 [历史 A 固定发布](https://github.com/woobowen/recommend/blob/55a1371da28a45a2ec81ceee7bd82fd42b7192d5/lc_rec/letter/A0_NORMAL_FINAL_REVIEW_ENTRY.md) [V2 固定发布](https://github.com/woobowen/recommend/tree/457c1c60853582693633cdae741e883f2bf2d643/lc_rec/shuffle/results/v2-a0-instruments/final-20261121)

## 数据和模型

- 通过 GitHub API 读取作者仓库固定树 `8d0154e28de37dbb6e24871c508ad8ddb1921cda`。本地 vendor 的 index、inter、item Git blob 分别为 `aacb28a8d908a4432c9eba9792b466436497da98`、`89733901ab247616059e03c620bf3edff59bc549`、`e1b565483dc55f63dc260aab13d0b3e1d73420fd`，与作者记录的 blob 一致。历史 A 运行直接记录了对应 SHA-256 `33c87e28c52ae367985bdf494cb49d676d181e13a39497b4ad035f46111546dd`、`0a11d47791d90483005da93c36d826679e20e4592d1d2b86518d5f56f218e743`、`1d9938e576a8d964e6b977a2b63aa56402840a788eaa6685f26f0d910a7133f2`。上游原始评论清洗、过滤及编号的逐次执行记录未得到，仅能核验作者发布的最终数据字节和作者下游留二划分。 [作者固定资产](https://github.com/HonghuiBao2000/LETTER/tree/8d0154e28de37dbb6e24871c508ad8ddb1921cda/data/Instruments)
- 24,772 个用户、9,922 个连续 item ID、206,153 次交互。历史固定顺序由 `inter.json` 的键和各用户历史数组给出。基线的 `SeqRecDataset` 用每个用户除末两次之外的序列构造前缀到下一项的 131,837 条训练样本，留倒数第二次作验证目标并以每用户两种固定随机模板形成 49,544 条验证样本，留最后一次作测试目标（24,772 行）。历史最多看 20 个物品，分隔符为逗号加空格，不加编号前缀。历史顺序和 canonical 目标 SID 按用户索引、位置和词表配对。
- 四位置共 918 个注册 SID token，词表从 32,000 扩到 32,918。23 个全 SID 碰撞组涉及 48 个物品，21 个二元组及 2 个三元组。合法 token 集按位置约束生成，允许产生目录外四 token 组合。历史词表摘要 `7a2f1620a30b53a21addbcf9a0d8827c66fc91e4820cd9679ccc387ea106f22b`，用户轴摘要 `1daf63ce4c77b0265777a46b61939006aafab0276b9106c742de602c8c7e867a`。
- 模型为 `huggyllama/llama-7b@4782ad278652c7c71b72204d462d6d01eaaf7549`。历史 BNB int8 训练原始基座，生成切回 BF16 基座并严格载入所选 LoRA 和完整 embedding/head。历史 A 的 adapter SHA-256 为 `f4651c5c6e6ed841cd3384c0c8ebfab30880e94597e515ffa21916b876001ed5`，该身份支持历史推理配对。新 B 从同一原始预训练基座初始化。历史存档缺少完整初始参数张量 hash，无法凭存档主张逐张量的初始字节等价。 [基础模型固定修订](https://huggingface.co/huggyllama/llama-7b/tree/4782ad278652c7c71b72204d462d6d01eaaf7549)

## 训练与评价的生效条件

| 项目 | 历史 A 生效值 | 本轮移植控制 |
| --- | --- | --- |
| 源配置 | `formal_instruments_seed42.json` SHA-256 `133e0e88f4158ab2806ebaa973eb87a0d98c68c98690bcc5cab62e8d126ae9b7`，同时核对两个实际 rank 报告、DeepSpeed 最终值和完整训练状态 | 基于该固定文件。数据、词表、原始基座、初始化流程、任务和损失沿用 |
| seed 与 prompt | seed 42。17 种 SeqRec 训练模板，每次抽一个。验证 NumPy seed42 每用户两种不放回。Prompt0 测试 | 保留每逻辑 rank Python RNG，保存完整 sampler 重放以及档案抽样哈希比较 |
| Collator / Loss | 原生 LETTER ，训练及验证右 padding，推理左 padding，pad ID 0，max2048，目标和 EOS 有监督，padding 和 prompt 忽略。自回归交叉熵 temperature .8 | 保留 LETTER 单批 loss，B 增加历史 SID mask |
| 参数与精度 | Int8 基座、BF16、GC、LoRA r8 alpha16 dropout.05，q/k/v/o/gate/up/down，附 active embed_tokens 和 lm_head，450 个 trainable 张量 / 289,652,736 元素。旧 PEFT 0.5 调整 LoRA-A BF16 输入，原 embedding/head 冻结副本保持冻结 | 参数结构和 optimizer membership 范围沿用。不同训练 kernel、CUDA dropout 调度和归约顺序可带来数值差 |
| 训练与选模 | AdamW lr 2e-4，wd .01，betas (.9, .999)，eps 1e-8，grad clip 1.0，cosine，83 warmup updates。2×4090 执行微批 8，GAS4。四次完整验证及 checkpoint 保存。历史选中 step8240 eval_loss 1.5409067869186401 | 单卡按逻辑两 rank 序列执行，微批8、GAS8。每轮 131,840 scheduled rows，末尾补 3 条，16480 serial microbatches，2060 updates。选模依据四次 B 实际 eval_loss |
| 注意力与拓扑 | FA2 2.7.4.post1 deterministic backward，DeepSpeed ZeRO-2 双卡，LETTER label shift 和 temperature 沿固定模型源码执行 | BF16 efficient SDPA，采用 Beauty B 加边和训练集/验证集同一 mask，单卡 ZeRO-2。A／B 对照同时包含后端和执行拓扑变化 |
| 生成 | 原生 Transformers 4.31.0 eager，正常原件 rank0/1 各 12,386 行，V2 各条件单 rank 24,772 行，均为 batch1、beam20、返回20、max_new_tokens10、early_stopping=True、原 position-wise allowed-token callback、EOS、cache | 用同一正式 B adapter 及同批与约束，B 的完整历史 prefill 建立了新增双向边对应的 KV |
| 评价 | 按原 sequence_score 稳定降序，分数并列保留 generation_order，不滤历史、不去重、不删除非法 SID。Hit@1/5/10/20，NDCG/MRR@5/10/20，CCE ItemHit/ItemNDCG@5/10/20，共16项。遇到无效前缀候选的 CCE 组大小为1，前缀重复出现按各次展开，目标只取第一次 | 保留候选和分数原值，使用同一行轴、同一 canonical 目标和 V2；5000 次 PCG64 seed20261113 user bootstrap 用于可配对的固定模型比较 |

历史验证 loss 自 step2060 起分别为 1.840831995010376、1.6257708072662354、1.5417826175689697 和 1.5409067869186401。只在对应训练轨迹已完整的前提下复用所选取并严格重载的 A adapter。

## 历史 A 正式结果

全量五条件各 24,772 用户。这里列出两个原指标，其余同一报告的 `comparison/metrics.csv` 含完整 16 项。

| 条件 | SID Hit@10 | SID NDCG@10 |
| --- | ---: | ---: |
| Normal | 0.11335378653318262 | 0.08508113200832922 |
| Shuffle2 | 0.11032617471338609 | 0.07983190285292058 |
| Shuffle3a | 0.09070725012110448 | 0.06358120512824991 |
| Shuffle3b | 0.10257548845470693 | 0.07064486764751984 |
| Shuffle4 | 0.08243177781366058 | 0.055327777580005455 |

原 Normal 预测存于 `/data/bwwu/lc-rec/a0-normal-20261111/letter-a0-20261112-normal-det-seed42-r0/test/`，历史 V2 预测存于 `/data/bwwu/lc-rec/letter-shuffle-v2-20261120/gpu-formal-{shuffle2,shuffle3a,shuffle3b,shuffle4}-r0/test/`。 `remote/cpu-review-export-r0` 是从 6 个已封存 JSONL shard 创建的无损数值投影，保留全体候选生成顺序、精确二进制64分数、原候选输出 token、原 Response 后缀、排序、目标关联及输入/预填证据，省去 JSONL 各行重复 prompt 前缀。来源路径、覆盖、数组类型与 SHA-256 在该目录 `review_export_manifest.json`。对应生成原件仍保留服务器。该投影整包通过固定来源 `source/export_review_data.py` 离线验证，全体 1,981,760 个逐用户指标按原打分排序和碰撞语义复算到历史矩阵，最大差为 0。复算报告 `comparison/offline-full-verification.json`。

历史 V2 保持原 172,929 组可见历史物品（每条件），含恒等排列。S2、S3a、S3b、S4 分别有 86,483、28,935、28,935、7,147 个恒等历史组及 714、6、6、0 个完全未改变输入的用户。S3a 和 S3b 的相对排列逐组配对。原 replay `inputs.jsonl` SHA-256 为 `3acc7910efbbdc86b2676d0c7f383272bd062bbb12a207f09f5b8a73cd00238d`。该历史数据能用于 A／B 用户级配对。由于 A 与 B 在注意力 kernel、设备拓扑及浮点随机轨迹上存在差异，固定模型的用户区间只描述当前条件，无法隔离训练后端影响。

作者给出的补充参数曾记录 micro8 与 GAS2，正式团队运行的双卡 micro8×GAS4 来自本次历史作业已保存的实际 rank 配置。源文件的两个 Instruments 行保存在 `source/author-parameters-Instruments.extract.txt`，作者文档在论文历史各次运行的 world size、实际 argv 及模型字节未绑定。data_process 工具能核对作者发布与下游的接口。原始 Amazon 评论、ASIN 到内部编号的独立映射和上游实际全流程日志没有作为本次历史 A 输入保存。

## 本轮真实 CPU 审计

CPU 记录为 `cpu-result/audit.json`，2026-12-01 16:32:23–16:38:37 UTC，服务器解释器为 `/data/bwwu/envs/letter-20261110/bin/python`，CUDA 设备显式隐藏，退出码 0。脚本及本轮日志在同目录，来源 staging 的成员摘要及服务器部署逐文件验收分别见 `cpu-source-r0.sha256` 和 `cpu-deployment-r0.log`。仓库 `lc_rec/instruments_history_attention/cpu_audit.py` 与实际跑的源码 SHA-256 相同，均为 `ead89f80a61caabcaceecf35dd71cf0970b917dafaa540172d7b507f8854f7e9`。本轮只用服务器 CPU，模型权重未加载。

- `test_flow` 以基座 tokenizer 新注册 Instruments 词表，从原 SeqRecDataset 重构所有五条件 123,860 条历史输入。对实际历史生成记录逐用户比较最终 token ID，并核对原 history group、mask、canonical 目标、V2 排列及 S3a/3b 配对。
- `validation_flow` 核对实际 49,544 条验证输入、17 个模板的种子抽样、四目标 token 与 EOS 标签。历史双 rank 最后一步保留 rank0 的最后 8 条真样本并裁掉 rank1 补齐的起始 8 条，单卡最后批本身正好包含这 8 条真样本。
- `sample_flow` 验证实际历史 rank sampler 和 B 序列化 sampler 的四轮顺序、每轮 3 尾部重复和完整 527,360 次训练模板抽样。第一轮对 131,840 条实际串行样本逐条验证标签、右 padding、历史位和 target。其余三轮对历史档案原有的全部 hash 窗口重做逐位核对。合计历史双 rank 312 个批次的输入、标签和张量形状完全匹配。在最后两次 checkpoint 对两个 rank 各自复算 Python 与 sampler 的 epoch 首尾 RNG 快照，全部一致。验证时机为 2060、4120、6180、8240，warmup 83。
- 真实历史最长 20 物品样本具有 80 个历史 SID 位置。CPU mask 核验确认 3,160 条新增边均连接历史 SID。强制右截断到 133 token 后保留 78 个历史 SID 位置，目标全部忽略。实际 CUDA 每层 kernel 与 cache 检查归入 7B GPU 预验收。
