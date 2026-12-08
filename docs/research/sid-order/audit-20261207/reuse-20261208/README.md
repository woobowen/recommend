# GRID／Semantic ID 现有材料可复用性检查

2026-12-08（America/New_York）。本轮核查形成了可用于后续研究的复用边界。现有仓库和外置资产已能支撑保存结果复算、固定数据轴上的目录/交互与 SID 分组分析、若干上游静态分析、最终候选复核和固定模型复用的工程准备。逐位完整概率、动态 hidden state、全量 beam 过程、精确历史续训和 IPA 启动各有独立依赖。此次没有创建模型实例或进行新前向、训练、生成、研究诊断采集、依赖安装。本报告只评价当前可用材料，保留 [2026-12-07 联合历史审核](../README.md) 及后续补件的原身份。

- **主矩阵 26 次独立训练、100 个评价条件。** GRID 18/60，含相对联合审核新增发布的原 GRID Instruments 普通 ED seed 43、44 两次训练和各一项 Normal。我方 LLM 为 8/40。共享 main 的 Beauty LETTER＋LLaMA 另计 1/3。计数键为独立训练身份及其最终 checkpoint × 已保存条件，重复参考、补评、预跑和停止的作业均按其原角色使用。Beauty A 与 A′ 各自保留，两个固定 LETTER Instruments seed 42 分别为独立训练。详见 [矩阵独立复核](matrix-review.md) 和 [逐项复核输出](matrix-check.txt)。
- **优先 A，LETTER SID＋Instruments＋LLaMA。** A0 和历史 SID 双向 B 均有完整五条件的保存候选及复算链，A0 的实际选中 step 8240，B 有选中 step 6180、严格恢复收据和完整训练态清单；A0 和 B 的适配器、tokenizer 及冻结 LLaMA 基座两分片用既有服务器账号实查可读。数据、词表、加载和训练入口足以准备下一阶段。A0 与 B 的训练后端及硬件过程有差异，比较无法把差异单独归因于历史 SID mask。当前保持 LLaMA 默认取向，保留 Qwen A1 历史记录。固定权重的新前向和从最终模型开始新阶段各待专项验证。 [Instruments B 正式原件索引](https://github.com/woobowen/recommend/tree/47eb914f3e03cb727cb8d88a3a648faaa5eb7254/lc_rec/instruments_history_attention/evidence/formal-results-20261203) · [A0 保存投影及 B 五条件原候选 Release](https://github.com/woobowen/recommend/releases/tag/letter-instruments-llama-b-final-results-review-20261203)
- **优先 B，GRID SID＋Beauty＋GRID。** 已有 12,101 商品完整 P5→ASIN→GRID 编号→embedding/SID 列映射、22,363 用户的输入绑定、Asset/Frozen source，以及普通 ED seed 42 best 6500 和四个独立 seed、因果 ED、Decoder-only 入口。现成输出支持指标对照、固定样本注意力和已有候选的末态分析。以 best 6500 重评时要绑定五 seed 普通 ED 的资产和实现。早期 Beauty best 12500 另有训练身份，后续 G3 LLM 也保留独立模型。 [Beauty GRID 资产绑定](https://github.com/woobowen/recommend/tree/52e922210442d2c0f42a086081e8751e704522bd/GRID%20baseline/codex/beauty_g3_identity) · [GRID 源码与运行独立复核](grid-review.md)
- **14 项补评有 6 项明确的输入交付依赖。** 我方 best 5200 缺四条件，best 5700 缺两条件。两个确切 checkpoint 用既有 SSH 账号读取并现场重核 SHA-256，每个为 0600。未验证学弟有同一账号权限或既有独立可访问的同 SHA 副本。按现有证据安排我方转交；详细必需原件在下方。其余四个模型所缺的八项有实查可访问的公开载荷入口，学弟实际环境中的取得与执行尚待该轮验证。

[机器可读能力检查表](capabilities.tsv) · [验证方法、证据与修正](VERIFICATION.md) · [LLM 源码与运行独立复核](llm-review.md) · [GRID 源码与运行独立复核](grid-review.md)

## 证据边界与固定版本

Git 版本以 `ls-remote --heads` 和实际对象读取为准。以下是核查时发布版本，不代替实验启动文件内的源码身份。运行代码按各 job 的 argv、有效配置、冻结源码目录或快照、原记录中的 commit 或 manifest 锁定。归档缺失启动 commit 的条目按作业目录和已核 manifest 定位。具体版本和路径亦见 [验证记录](VERIFICATION.md)。

| 分支 | 固定发布版本 |
| --- | --- |
| wbw-sid-order | [fbce511aac32acbda11d0243a98644cc88f87236](https://github.com/woobowen/recommend/tree/fbce511aac32acbda11d0243a98644cc88f87236) |
| wbw-grid | [db776a06859852d8a4508a48656b551f3cf2ee8a](https://github.com/woobowen/recommend/tree/db776a06859852d8a4508a48656b551f3cf2ee8a/experiments) |
| wbw-lc-rec | [6ee1896a65af360478b5d7a0b82cd046b2f7d6c3](https://github.com/woobowen/recommend/tree/6ee1896a65af360478b5d7a0b82cd046b2f7d6c3/lc_rec) |
| wbw-lc-rec-shuffle-v2 | [47eb914f3e03cb727cb8d88a3a648faaa5eb7254](https://github.com/woobowen/recommend/tree/47eb914f3e03cb727cb8d88a3a648faaa5eb7254/lc_rec) |
| SID-Order-Invariance | [a614d9f13871a90c7f4629bf1bf1f7cecfecdee2](https://github.com/woobowen/recommend/tree/a614d9f13871a90c7f4629bf1bf1f7cecfecdee2) |
| grid-decoder-only | [cdd8d1b63da95978cfee26d6f52cc251b91adc1c](https://github.com/woobowen/recommend/tree/cdd8d1b63da95978cfee26d6f52cc251b91adc1c) |
| yjc-grid | [52e922210442d2c0f42a086081e8751e704522bd](https://github.com/woobowen/recommend/tree/52e922210442d2c0f42a086081e8751e704522bd) |
| sid-semantic-hierarchy | [20b14b7b0506923000e1e71e12d106ad542bb1c2](https://github.com/woobowen/recommend/tree/20b14b7b0506923000e1e71e12d106ad542bb1c2/semantic-hierarchy) |
| main | [3632b0524ebf6ac09b87b53945025bf4334aaff1](https://github.com/woobowen/recommend/tree/3632b0524ebf6ac09b87b53945025bf4334aaff1) |

### 数据、表示与调用链

| 运行族 | 实际入口及数据映射 |
| --- | --- |
| 原 GRID／Beauty G3 | `GRID baseline/_运行/generate_qwen_embeddings.py` 读取文本和显式 item ID，按数字 ID 保存 Qwen 向量行。原输入含 Title、Brand、Categories、Price，右 padding、长度 128，保存 FP32 3584 维，使用 WMH MeanAggregation。三层 `ResidualQuantization` 与 MiniBatchKMeans 各 256 码字、残差归一化，`src/utils/inference_utils.py` 合并原带键 PKL，`src/utils/tensor_utils.py` 按 item 放入矩阵、追加碰撞编号和转置。最终 SID 第四位为去重号。Beauty 补件以 P5 映射与原三划分全量读回恢复 12,101 件商品的 ASIN，依据见 549 个 TFRecord 与三划分实测。更早 Amazon/P5 转换和确切下载版本仍有缺口。当前检查实际读全部映射 CSV 并核完整列、ASIN 双射和唯一四码；向量、SID 与量化 checkpoint 的公开 LFS 载荷做了单字节 Range，历史全件校验在固定原入口。 |
| 原 GRID／Instruments | `Baseline Results/Instruments GRID Qwen` 与其 `historical_preparation/` 保存原交互→ID/ASIN、TFRecord、Qwen 向量、三层 RQ-KMeans SID、运行源码及三个初始种子的正式记录。10,611 商品／27,530 测试用户。seed 42、43、44 best 6100、6300、6400。27,530 也是相应原 GRID 因果 ED／Decoder-only 分母；共用训练域的实际权重与评价条件仍按各自目录核实。main 新增两份运行 argv 含绝对路径，恢复时按已发布快照及 assets manifest 改为对应取得位置。 |
| 固定 LETTER／Instruments | 原 LETTER `index/inter/item` 可从冻结 vendor 或原上游 8d0154e 取得。直接解析 9,922 item 和 24,772 用户、206,153 交互，9,897 完整 SID、23 组、48 件碰撞商品、122 名碰撞测试目标。GRID 训练为 `S[:-2]`、验证 `S[:-1][-21:]`、测试 `S[-21:]`，三份 TFRecord 各全量重放并与运行输入哈希一致。LLM 历史至多 20 件，训练构成与 validation 通过各 run loader 追溯。序列本身不附 ASIN 字段，外部 `item2id` 桥和 `title_categories_20261127/alignment` 的正式对应关系可连接 ASIN。通用 LC-Rec 目录中另一个 Instruments index 有 9,922 个不同数字码项，虽碰撞数相同也不能替换。 |
| Instruments／共同目录 | `assets.py:bind_catalog` 以 ASIN 将 9,922 行历史 Qwen 向量投影到 LETTER 共轴，`upstream.py:fit`、`generate_sids` 以该输入真实重拟合、生成。量化 seed 42，30 次计步更新，每层 10 次，完整 SID 唯一；正式 `downstream.py:prepare/check_binding` 绑定 SID、交互、目录和用户轴。旧 Title＋Categories 对照是保留原码、从 10,611 删除 689 件并改排序。本轮逐行核对 ASIN、LETTER 编号，并比对两个完整码表，9,922 个商品码均改变；两者分别保存各自输入和清单。 |
| Beauty／LETTER、G3 | Beauty LETTER 12,101 商品、22,363 用户、12,088 完整 SID、11 碰撞组及 46 个碰撞目标。LLM 组 G3 对照与 Beauty LETTER 的 item/inter 同字节，G3 index 为各自固定身份，12,101 四码唯一，第四位为去重号。跨家族应沿冻结 G3 转换和 P5→ASIN 记录核对轴。外部 LETTER SID 是既有资产。原上游 codebook、latent、训练早期量化态未在本轮取得，不能从四位 token 值恢复。 |

GRID 下游的调用链从 Hydra argv 和 `effective_config.yaml` 可跟到 `TFRecordIterator`、`UnboundedSequenceIterable`、`map_sparse_id_to_semantic_id`、`NextKTokenMasking` 及对应 collator，再到 `SemanticIDEncoderDecoder`、因果 ED 或 Decoder-only。普通 ED 由 encoder/decoder 共享一张 SID embedding 表，四个层级各占独立行段，再使用层级 offset、可学习 BOS/SEP、四个预测头和四步 loss。Decoder-only 使用单张层级表和 SEP/PRED，具体组件尺寸和 mask 以生效配置为准。原始作者 GRID 中的官方代码目录以 Flan-T5-XL 为默认；本轮实际 GRID 研究走 Qwen/SID 及其正式冻结源码。TFRecord、旧软链接、运行时根目录、Hydra 与 Lightning/TorchMetrics/Transformers 需要明确环境与版本；旧工作目录、runner export、模板 YAML 不足以还原执行。

- **我方固定 LETTER best 5200。** `390df9f508b7dc11eaa57b79a5a91fb5a7f99385` 执行 `run_normal.py:configure/train_and_test`，使用学弟冻结 native 路径及两个观测适配文件。原模型入口 `native/codex/sid_order_launch/sid_order_shuffle_model.py`，`ProtocolMixin.eval_step` 同时算 teacher-forcing loss 与自由生成，`candidates.py` 捕获原顺序、字节精度、原生 top-k、历史与目标，`evaluate.py` 复算。T5 风格各四层、宽 128、6 heads、FFN 1024、共享 SID embedding、独立预测头，四位 CE 求和。Adam 0.001、weight decay 0.0001、无 scheduler，单卡 FP32，从随机初始化 seed 42，Normal eval seed 2026，严格加载 best 5200，终点 6200，按验证 Recall@5 最大值选模。TFRecord 训练行 shuffle 无显式 TF seed。曾实际严格加载 177 个键；容器审查读出 127 个 optimizer 参数态及步数。 [固定原运行终态](https://github.com/woobowen/recommend/tree/db776a06859852d8a4508a48656b551f3cf2ee8a/experiments/letter_instruments_grid_normal/evidence/formal-final)
- **我方 refit best 5700。** 执行代码 `b08c63940f5351dce63dc4cb8a0f9c6f1d8ac86e`。由 `pipeline.py:run/command` 启动，`downstream.py:fit/evaluate_condition/EncoderV2.forward/replay_candidates` 链接冻结 native、读取回执并切换 Shuffle lookup。实际 Normal 训练 seed 42、FP32、best 5700、终点 6700，以验证 Recall@5 选模。普通 eval seed 2026，独立 V2 Shuffle seed 42，`shuffle.py:draw/source_positions` 依用户行和商品序号包含恒等项，适用历史可见 token，保持原标签。原程序只接入该运行的三种条件。现有三条件严格加载和 177 个 model 键、127 个 optimizer 参数态均有历史实证。 [实际执行源码](https://github.com/woobowen/recommend/tree/b08c63940f5351dce63dc4cb8a0f9c6f1d8ac86e/experiments/letter_instruments_grid_rerun) · [正式生效配置和终态](https://github.com/woobowen/recommend/tree/db776a06859852d8a4508a48656b551f3cf2ee8a/experiments/letter_instruments_grid_rerun/evidence/formal/grid-letter-rerun-20261125-formal-r0/completion)
- **LETTER LLM。** 固定版本的 vendor LETTER 数据处理、tokenization 与 LoRA 基线，连到实际运行的冻结训练、选模和 decoder-only 生成。必须同时恢复 base revision、适配器、SID 新词、特殊 token、输入 embedding 和输出 head，核 tied/untied、量化及 attention 实现。B 修改历史 SID 可见性，目标仍是因果生成；Beauty ED 加双向 encoder、因果 decoder、四个新增 cross-attention 模块，恢复还要该结构权重。A、A′、G3、A1 与 B/ED 的有效 argv、seed、参数、精度、runtime 和保存证据入口见独立审查。原 A0 的历史 FA2 续训诊断有数值分歧；B 的验证回执 44,726 是共享元数据写入缺陷，实际 49,544 条由原验证速度、batch、log 与 trainer state 闭合。 [LLM 固定审查](llm-review.md) · [Instruments B 原回执](https://github.com/woobowen/recommend/blob/47eb914f3e03cb727cb8d88a3a648faaa5eb7254/lc_rec/instruments_history_attention/evidence/formal-results-20261203/FORMAL_FINAL_REPORT.md)

### 模型复用的四个起点

| 起点 | 现有材料可支持的判断 |
| --- | --- |
| 用最终模型做固定权重推理 | 两条优先路线均有代码、固定输入和 checkpoint 证据。GRID 用各模型专属 SID 表、层级 offset、BOS/SEP、head 和原结构严格加载。LLM 用完整 tokenizer、已保存 embedding/head、匹配 base、LoRA 与结构扩展。已有严格加载与测试的历史证据按运行有效，本轮核到访问、身份和保存输出，新环境上的严格加载及前向待验证。 |
| 从最终模型开始新训练阶段 | A0/B、Beauty seed42 GRID、我方 5200/5700 已有采用固定模型权重、训练入口/切分、已知可训练参数与保存逻辑的技术起点。在新阶段可按后续方案新建优化器。其方法、具体权重、训练参数和更新范围待确认。 |
| 精确接续历史中断训练 | 按 checkpoint 逐一判断。5200/5700 有完整模型、部分/已知 optimizer 记录，缺精确数据流/RNG 和完整历史中断点闭环。Instruments B 6180 完整训练态清单覆盖 optimizer/scheduler/RNG/loader 与 ZeRO，实际访问、兼容与续训确定性仍须核对；best adapter 单独只支持恢复模型。A0 原 FA2 有失败的确定性恢复对照。学弟 Release 主要确认 best 权重与记录，续训态逐运行约束。 |
| 从原初始化重跑 | 近年运行的初始化、seed、参数、冻结入口和输入足以重构一份同类起点。无历史初始权重及 complete 初始 RNG 时无法核实逐字节起点。GRID TFRecord shuffle 与上游历史处理缺口、LLM attention/分布式/库版本、首批 forward 数值仍会影响历史精确重现。已有中间态只覆盖实际保存的步数。 |

## 保存输出和研究能力

这次 CPU 查验对 5200 N 以及 5700 N、S3a、S4 全量 99,088 人次／990,880 候选逐行核查 raw SHA、目标和历史、四码候选、分数 FP32 小端字节、原生 Top-k、共同轴，独立复算四个原生指标。5200 与运行日志最大绝对差约 2.65×10⁻⁹。5700 与旧离线复算差均小于 10⁻¹²，三份原始 per-user 文件解压后的 SHA 各自与历史登记值一致。A0 已保存投影另由非作者核覆盖、Float64 分数存储、稳定排序及 SID 标注。公开 B Release 中的 A0 投影逐成员与已核本地投影的 SHA 和大小对应；既有全量 CCE、四模型用户配对与 V2 均值审查按原证据沿用。三类口径中，GRID native 用原候选与 `torch.topk`，完整 SID 可有多个相关候选；统一 SID Hit 关注首次命中，统一 NDCG 的重复 gain 按冻结 scorer；CCE 用碰撞组对 item credit 折算，唯一完整 SID 的这三份 refit CCE 与对应统一 SID Hit/NDCG 相等。LLM beam/return 为 20，序列分数与 GRID 四步概率乘积的定义不同。保存的重排列表或投影和未经重排的原始生成需根据导出字段区分。 [GRID 本轮复算证据](saved-grid-check.json) · [LLM 本轮独立检查](llm-check.json)

五 seed 文件名 `full_test_reference` 每份实际只有固定 100 用户，Beauty 五 seed 的对应记录只支持固定样本或独立保存的点指标。GRID 架构历史全量候选及一些原普通 ED 候选历史未取得，小型 LETTER TIGER 历史未保存全量候选。另有 12 月 8 日发布的 LETTER Instruments LLM 候选附件和历史范围记录，各按其 runs/conditions 使用，不能充当 TIGER 或其他 checkpoint 的同条件原件。已有 GRID fixed32 历史 26 组观察和五 seed 的逐头样本，含样本、query/key、mask 与各自选中路径；五 seed 全归档 Beauty、Toys 各 100 名，跨 seed 1,000 个用户×seed、4,000 条模式记录。本轮范围使用 Beauty 及相关正式模式。对比若条件走不同 Top1/生成前缀，path-dependent attention 属描述性观察。精确头数值应回原张量，压缩展示或头均值只支持相应口径。 [保存样本与注意力证据](../UPSTREAM_AND_ATTENTION.md) · [后续补件边界](https://github.com/woobowen/recommend/blob/a614d9f13871a90c7f4629bf1bf1f7cecfecdee2/delivery_20261123/HISTORICAL_SUPPLEMENT_20261208.md)

- **可直接开展的离线工作。** 目录和训练交互频率、逐位/前缀/碰撞分组，前提是选对应 SID 和划分。已有原向量、行映射和量化 checkpoint 可定位的静态分析可从正确输入开始。下游最终 SID embedding/head 的矩阵分析先完成固定模型资产访问；初始与全训练过程的分析受各运行实际保存范围限制。现有候选可做末态同前缀、目标/排名、非法与重复候选统计，数据范围取决于该运行保存覆盖。
- **需新采集或验证的工作。** 正确前缀的 teacher-forcing 接口可定位，但四位完整 logits、合法集合/归一化、频率收益所需的标签与概率、逐步 beam 父指针和正确前缀存活轨迹需专项适配与采集。动态 hidden state 需记录层/头、query/key、mask、原始码位、物理位置、前缀和 cache；有限固定样本不能补出全量轨迹。固定候选最后的序列分数无法逆推出这些记录。
- **IPA。** 当前有训练划分、保存机制和可恢复模型的准备条件。未发现经训练划分、生成来源、用户轴和概率支持验收的正式训练候选池。测试候选留在测试用途。架构、checkpoint 选择、奖励、reference、算法和更新范围保持待议。

## 六模型十四项补评的输入清单

| Dataset / checkpoint（train seed 42） | 已有 | 尚缺 | 输入取得 |
| --- | --- | --- | --- |
| Beauty 原 GRID 普通 ED 6500 | N、S3a、S4 | S2、S3b | 五 seed checkpoint Release，Beauty G3 SID/TFRecord LFS 与 manifest |
| Beauty 固定 LETTER 小型 TIGER 5200 | N、S3a、S4 | S2、S3b | LETTER TIGER originals Release 及原运行配置 |
| Instruments 原 GRID 普通 ED 6100 | N、S3a、S4 | S2、S3b | 原 Instruments GRID baseline Release，10,611/27,530 绑定 |
| Instruments 学弟固定 LETTER 5400 | N、S3a、S4 | S2、S3b | LETTER TIGER originals Release 及原运行配置 |
| Instruments 我方固定 LETTER 5200 | N | S2、S3a、S3b、S4 | 我方原权重 0600；相同固定 LETTER 测试/SID 有公开 Release |
| Instruments 共目录重拟合 GRID 5700 | N、S3a、S4 | S2、S3b | 我方原权重与 refit SID 为 0600；测试分片与公开固定 LETTER 的同一字节 |

S2 活动位 3/4，S3a 位 1/2/3，S3b 位 2/3/4，S4 四位。下一轮仍需按实际实现验证两组新增模式和随机化语义。现有 GRID V2、GRID 架构、LETTER LLM V2 虽有同名条件，各自 key、种子、位置变换与生成不同。此处仅列已有及缺失评价与输入。

- **best 5200 必须转交的唯一私有模型原件**为 `new-server:/home/bwwu/grid-audits/sid-extensions-p0/jobs/grid-letter-instruments-normal-20261124-formal-r0/output/run/checkpoints/checkpoint_epoch=000_step=005200.ckpt`，159,007,534 B，SHA-256 `1bf78fe86100474887f1f5851b9e478cd772a7a45bff5997520946ed4da87a03`。同 SHA 既有用户交付副本可替代传输来源。配套 `semantic_ids.pt` SHA `271f7fb478540414b5d65f4424092ddf9537ad92fbcd68b8cb09b19c090921dd` 和 `data/testing/part-00000.tfrecord.gz` SHA `b96a5883cfb18358b39fbf4c5eaa5d04fb36de152b2e2a33d8e43515703b2d75` 均已实核与学弟公开 `letter-tiger-originals.zip` 对应项相同。配套冻结 source、有效配置和原 evaluator 已在 wbw-grid 固定链接。仅在学弟无法取到发行包时按上述 SHA 转交这两份输入。 [发布资产清单](https://github.com/woobowen/recommend/blob/a614d9f13871a90c7f4629bf1bf1f7cecfecdee2/LETTER%20SID%20%2B%20TIGER/assets.json)
- **best 5700 必须转交**作业 `grid-letter-rerun-20261125-formal-r0` 的 `output/run/training/checkpoints/checkpoint_epoch=000_step=005700.ckpt`，159,007,726 B，SHA-256 `64817119df777563fc8ca84f246099c96d35854d7de0620e38932d5221192087`，以及 `output/run/bound/codex/letter_official_downstream_20261116/inputs/instruments/semantic_ids.pt`，318,709 B，SHA `e1cc4d2b0fddb7a48d9a26f5e99d338965590657ddaa18ec90fa3814806e948e`。相同 bound 目录下的测试分片为上一条公开 SHA。复算/用户轴用原固定 LETTER inter、正式 binding、catalog 和带键 `item_sids.jsonl`；Git 已发布同 SHA 原件。配套冻结 stage/config/evaluator 的入口在上文。仅做这两项补评无需恢复 437,755,332 B 原量化 checkpoint、重拟合或使用旧筛选码。 [固定终态导出及绑定](https://github.com/woobowen/recommend/tree/db776a06859852d8a4508a48656b551f3cf2ee8a/experiments/letter_instruments_grid_rerun/evidence/formal/grid-letter-rerun-20261125-formal-r0/completion/terminal) · [文件探测与哈希](server-check.json)

## 发布范围与下一步边界

本轮发布位置为既有 `wbw-sid-order` 审计目录下的 `reuse-20261208/`。原实验源码、配置、旧报告、服务器原件及其他负责人分支保持原版本。本轮用两次执行方读取方式确认公开入口，服务器检查沿既有 Windows OpenSSH 对准确路径执行。公开版本提供主报告、机器表、脚本、原件引用、非作者记录和核验输出。网页审核补充 ZIP 提供 GitHub 无等价全量载荷的 5700 三组已有候选及逐用户原件和必要的配套材料。权重转交属于后续补评，审核包仅包含本轮审查所需证据。
