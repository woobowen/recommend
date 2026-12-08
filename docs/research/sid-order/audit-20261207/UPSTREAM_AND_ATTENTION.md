# 上游资产、已有观察与后续复用

统计对象随附固定 Git 文件和本轮核验输出。未重新编码、拟合、分类、推理或采集。

## 上游与商品轴

| 资产或观察 | 实际范围与证据 | 可用起点和仍需什么 |
| --- | --- | --- |
| GRID Beauty G3 | yjc-grid 的 GRID baseline/codex/beauty_g3_identity 证明原四位 G3 的 12,101 个商品完整 ASIN 键，第四位用于给量化前三码的碰撞组消歧。固定来源版本 84f200258ab66b33bcf1fe4104fa44ad43737e4a 保留，补件恢复身份。 | 可建立共商品轴的 G3/LETTER item↔SID 关联和前缀集合。Beauty LETTER 保留完整 SID 碰撞，两个资产第 4 位的生成机制不同。下游仍须按各 run 输入 manifest 验证对应。 |
| 原 GRID Instruments | 10,611 个物品的 Qwen GRID 目录，原测试轴 27,530 用户。LLM2Vec 六组中的两项 Instruments 在这一商品轴，原普通 ED 和两架构进展各按其有效配置。 | 可沿保存的映射、切分、SID 和上游日志，保持原 GRID 观察域。LETTER 官方有 9,922 商品及 24,772 用户。 |
| LETTER Instruments 与旧 GRID 筛选共同轴 | semantic-hierarchy/title_categories_20261127/alignment 有作者 item2id、user2id、ASIN 链和成对商品审计。原 GRID 筛掉 689 件，按 LETTER 9,922 重新排序，逐件 GRID 码值无差，完整 GRID SID 9,922 种，LETTER 原 9,897 种。作者数据 206,153 个交互对按原图实证。同时间戳保留作者序列，原行相同顺序仅覆盖 5,082 用户。 | 可用共 item 轴查完整碰撞和前缀组。建立训练频率时按相应运行冻结的交互切分保留数据集区别。 |
| LETTER Instruments 固定 SID 与共同目录 GRID 重拟合 | 我方固定 LETTER SID 的两次下游 seed42 训练共享外部 SID，每次有自己的 run。另一条共同目录上的 GRID 上游重拟合有自己的生成资产。原物品轴对齐后 Qwen 筛选版本只复用旧码。 | 用各自请求及输入清单取得实际资产。新拟合需要自己的码值、码本与量化状态，不能用旧筛选版替代。 |
| Beauty/Toys 分类与前缀树 | sid-semantic-hierarchy C1/C2 分别 12,101／11,924 商品。Llama 3.1 8B Instruct 自动标签读 Title+Brand+Categories+Price；分类时不读 SID。UNKNOWN 为 405／219，主统计排除 UNKNOWN。T1 含 Beauty 全部 17,980 前缀节点，展示根 215、199、179 是探索个案。 | 冻结最终标签与 taxonomy、SID 组和输出均已有。本轮复核实算 12 行主要指标和 6 个层级组。标签仍是模型输出，类别信息已在分类输入。 |
| LLM2Vec 六组 | Beauty 12,101、Toys 11,924、原 Instruments 10,611，各用 Title 和 Title+Brand。Meta-Llama-3-8B-Instruct 合并 MNTP 后加载 supervised，双向正文 mean pooling，float32 末端 L2。按冻结 SID 首三码评价；Beauty/Toys 复用原 Qwen，Instruments 用原 10,611 上游流程产物。 | 六组发布 N×4096 浮点矩阵、同序 ID 与预归一范数，可用于后续静态诊断。此次仅验向量历史回执。向量属于 LLM2Vec 文本空间，科学解释需维持其与下游 token 行、RQ latent 或 codebook 的不同角色。 |
| Title＋Categories 共轴 | 成功 20261127_014125，失败 20261127_014041 的准备阶段断言与源码保存。Beauty 共轴 12,101，主双字段有效 12,094；Instruments 共轴 9,922，主有效 9,661。t、c 分编码，各字段未预先 L2，合成 normalize((t+c)/2)。同文本、向量和掩码，分别在 Qwen 扫前三层与 LETTER 扫前三层。4 个主及 8 个补充，节点/边/路径/Gap/置换、全精度 CSV 与原日志已存。 | 可从已发布输入审查现行商品宇宙及统计。Qwen 上游使用过 Categories，Holm 比较为四个主结果各自对照。发布 tag 与正文提交分开，详见只读清单。 |
| Qwen 归一化 | qwen_normalization/audit_results.json 绑定 Beauty [12101,3584] 与 Toys [11924,3584] FP32 原 embedding，均有限，接近 unit norm 的行比例为 0。量化 checkpoint 记录 normalize_residuals=true。 | 追溯时分别看上游输出、量化残差和 LLM2Vec 末端归一化。纯消歧后缀不具有等价的量化层 codebook。 |

## Attention 与动态记录

- **学弟五 seed GRID**。四模式为普通 Normal/S3a/S4 与独立 MLP Normal。Beauty、Toys 各 100 名固定用户，共 200 个数据集内用户身份。跨五个 seed 为 1,000 个用户 × seed 案例，四模式共 4,000 条记录。源码 attention.py 获取该条件自己的 Top1，以其前三码重放四个 decoder query；保存 encoder_self、decoder_self、decoder_cross 的逐层逐头张量和 last-layer cross 的头均值。payload 还含前十 SID/分数、标签、query/key 标签、mask 与排列。不同条件 Top1 前缀可以不同，以这些张量观察的 cross 变化属于各自产生路径上的描述。
- **原张量与展示**。5seed Results/delivery/assets.json 关联原 .pt.gz 约 1.31 GB 及旧清单；5seed Results/attention/ 有分析、聚合、可视化和重组校验。既有离线收据记录 4,000 条展示记录、12,000 数组与量化行和误差 0.0003967345693157709。精确值需用原权重数组。本轮读真实生产源码、清单、分析和既有核验，没有重新下载全部原张量。
- **我方历史 GRID**。wbw-grid 的 docs/delivery/2026-11-20/attention-recheck.json 和原脚本关联 26 个 fixed32 job。历史核验 14 组比较逐对值，另 12 组 A 路线比较两条路径的四指标均值，总计 9,984 对审查行。消费原 observation 按各 job/source/export 获取样本、head、mask 与生成 path，以各自的路线和 N/S3a/S4 执行记录为准。
- **A0 的工程诊断**。wbw-lc-rec/lc_rec/letter/ATTENTION_BACKWARD_DIAGNOSIS_REVIEW_ENTRY.md 保存第 28 层 q/k/v、LSE、边界梯度等及 resume 比较，至多 4 次训练更新，确认局部 FlashAttention backward 非确定性，原配方恢复 gate 失败。诊断变体的测试有独立范围。该历史 checkpoint 与边界张量用于其机制问题，无法覆盖正式推荐五条件的 score、hidden、attention 和 beam。
- **逐位分数与 beam**。当前五 seed 与 GRID 架构的正式记录普遍只有已保存指标与置换计数。固定样本有最终排序和分数。主线 LETTER 单任务、V2、ED 的最终候选分别按各自真实导出范围。上述存量材料未证实 gold-prefix logits/概率、整个层词表的逐位分布、约束前后归一化或逐步 beam 父索引；末态 Top-k 无法恢复确切剪枝步骤。对共同前缀做新诊断需进一步确定现有原件或新 job。

## A–E 起点和诊断依赖

| 起点或方向 | 实际可用 | 限定与缺口 |
| --- | --- | --- |
| A 从保存输出复算 | 本轮由固定 Git 复算五 seed 全部 40 条保存点估计的聚合，原标签/SID 重核 12 行指标和 6 个分组。固定 source manifests 完整核各文件 hash。已发表 Title＋Categories 保存向量与原统计校验。 | 五 seed、GRID 架构的全测试候选不能由汇总重建。实际复算不改变初版口径。 |
| B 固定 checkpoint | 五 seed 20 模型、GRID 架构 8 模型、LETTER TIGER 3 模型、main Beauty adapter 与基座分别有载荷清单。运行各按数据、SID、tokenizer 和生成源码配对。 | 本轮未加载模型。大型载荷实测以各发布和历史收据范围为准，使用 Meta 基座需实际权利人授权。 |
| C 从初始重跑 | 五 seed、GRID 架构、LETTER TIGER、main Beauty 有训练/模型、有效配置、原命令、选模与实际运行快照。固定上游的下游可复用已有输入。 | 各域原 Amazon 转换依材料。跨硬件 RNG、本轮路径适配和新重评没有运行验证。 |
| D 中断恢复 | yjc-grid Beauty 普通 baseline 有真实全训练状态恢复证据。main Beauty Llama 的精确续训态按原说明存服务器，公开最优 adapter 和元数据；五 seed/架构下载主要定位 best 权重。 | Lightning checkpoint 的 optimizer/scheduler/RNG/数据位置内部载荷本轮未打开；新 IPA 从模型权重开始与原训练的精确恢复要求不同。 |
| E 重建上游 | GRID 固定 TFRecord→Qwen→RQ-KMeans 入口，Instruments 原与共轴映射，LETTER 原公开 SID 和两类 Llama 编码入口。 | Sports/Toys 原 ASIN 和 Amazon 转换、外部许可等见只读清单。外部固定 SID 仍可作为下游起点。 |
| 目录熵、频率与前缀组 | 固定 item→SID、原交互与划分是可用起点。Beauty 与两种 Instruments 资产可按各自 ID 做前缀组；原前缀目录统计有来源。 | 训练历史／训练目标频率需按实际训练数据恢复，不能从目录节点 item 拼出曝光频率。 |
| 静态矩阵、模型逐位分数、hidden、beam | 原上游向量、量化配置、已有候选和可定位的固定权重；已有固定用户 attention 支持历史对照。 | 未见全条件逐位 logits/hidden/beam 或全部初始化及中间 checkpoint。可按将来授权取得或新增；这些后续需求不改变历史验收。 |
| IPA | 历史模型、训练切分、tokenizer、可训练参数范围与保存重载逻辑可用于下一轮设计。 | 本轮没有核实能直接用于训练的偏好候选池，测试构造的候选保留测试用途。训练候选来源、算法和范围待后续设计。 |

固定原件及其 hash 见 fixed-git-manifest.json。前置、运行中和事后审核分别按原生成时点称述，既有独立审查和本轮复算分别给证据。
