# 原始资料如何约束本次判断

2026-12-12。先从实际快照提出问题。下列论文用于检验解释，官方实现用于核验算子与约定，运行事实另取自项目证据。读取范围给到章节、表或源代码行。附 [框架文件实读和指纹](framework.json) 与 [读取程序](framework_check.py)，只收录自行归纳、代码定位与必要项目原件。论文及外部依赖按原站许可获取。

## GRID 的三组差异能否解释为单个因素

**作者实验。** [Ju 等，GRID v1，§3、§4.2 表 4–8](https://arxiv.org/pdf/2507.22224v1#page=4) 与入口目录 GRID.pdf 的对应段落都比较了架构、用户 token、窗口和搜索。表 5 在 Beauty 的 Recall@5 为 ED 0.0396、DO 0.0300，Toys 0.0357、0.0286。作者讨论密集历史注意力的解释，但没有在该表里以同一因果历史另测 encoder，亦未把初始化、位置、预算和信息路径逐一隔离。本次 Toys seed 42 的原序排序相反，且同一个域在 S4 还会再变。两组数字各自对应本身的上游和实现，无法推出普遍结构排序。表 4 支持将无用户向量视为合理设置，无法据此断定 user_id 可从 Shuffle 协议删除。表 6 的实验说明输入窗口政策可能重要，实际抽样仍须检查代码。表 7 涉及消歧位，S3a 和 S3b 对第四位的处理不同，不能合并成一个“三位”结果。

**独立对照逻辑。** [Raffel 等，T5，§3.2.1–3.2.4、图 2–3 和表 2](https://www.jmlr.org/papers/volume21/20-074/20-074.pdf#page=17) 分开讨论可见性、共享、深度与估算 FLOPs，同时报告语言建模及去噪目标。其近似计算基于具体序列长度和网络，跨注意力参数在估算中被简化。GRID 中历史可长至 29 件、真实目标只有四码，8 层单栈每层处理联合序列，ED 的四层 decoder 只处理短目标并读历史。保留 8 个 self-attention 块是可理解的控制，不能据此认为等算力、等参数、等信息路径，亦不能转用 NLP 排名。本次可算的差额为 787,264 个参数，详见 [GRID §4](../grid/GRID.md)。

## 为何窗口数和排序结果必须以实现为准

[Snap Research 官方 GRID](https://github.com/snap-research/GRID/tree/2fe3475b2d369580234093f35d52b1a2f54d0472) 的 [collate 函数 20–116](https://github.com/snap-research/GRID/blob/2fe3475b2d369580234093f35d52b1a2f54d0472/src/data/loading/components/collate_functions.py#L20-L116) 和 [beam 更新 253–372](https://github.com/snap-research/GRID/blob/2fe3475b2d369580234093f35d52b1a2f54d0472/src/models/modules/semantic_id/tiger_generation_model.py#L253-L372) 与 34057c89 快照仅就这两个函数的 Python AST 直接相等，两个整文件都非逐字节一致。项目另有独立的 Shuffle 模型副本及覆盖，调用范围以本地快照为准。这一结果只佐证对应函数的实现方式，不能证明该上游 commit 就是作者当时训练的版本。

- 有放回抽 128 次再按成员资格取出窗口。若同批有 N>128 个不同索引，按均匀独立抽取推导，选出不同索引的期望数为 N×[1−(1−1/N)^128]。不同索引截尾后还能产生相同输入。表 6 的窗口概念不足以还原模型实际看过的序列或用户权重。
- [TIGER 原文，生成部分和附录图 6](https://arxiv.org/pdf/2305.05065#page=16) 记录了 beam 输出无效 ID 的现象。GRID 表 8 给出约束和自由搜索两种结果。表 8 的近似成绩无法说明约束在本项目不重要。此处的直接证据是 [本轮原始候选复算](../review/suffix.json)，四组共 997,860 个槽内 454 个目录外四码，保留原排名占位，未替换为新规则。无效占位不等于减少同样数量的命中，其他合法候选的位置和整条搜索路径都可能随约束改变。四组样本外的发生率未知。

## T5 的 mask 是否持续生效，位置和初始化是否一致

使用 [Transformers 4.47.0 的 T5Attention](https://github.com/huggingface/transformers/blob/v4.47.0/src/transformers/models/t5/modeling_t5.py#L397-L559)、[栈循环](https://github.com/huggingface/transformers/blob/v4.47.0/src/transformers/models/t5/modeling_t5.py#L1060-L1153)、[初始化](https://github.com/huggingface/transformers/blob/v4.47.0/src/transformers/models/t5/modeling_t5.py#L832-L852) 与 [缓存更新](https://github.com/huggingface/transformers/blob/v4.47.0/src/transformers/cache_utils.py#L1492-L1496)。首层计算相对偏置并合入加性 mask，后续层沿用该张量。项目因果 ED 的首层 hook 足以影响后层，仍有双向分桶、仅过去方向有效。自注意力是直接点积加偏置，不能擅加通用缩放假设。由构造顺序和显式 reset 推出初始化分布差异，具体见 GRID §4、§7。这支持“优化条件有差异”，没有给出差异对测试分的方向或量级。T5 的 batch 扩展和 reorder 支持项目所需操作，是否按正确 parent 使用要看 helper、调用方和旧检查，不能只靠框架声明。

## LLaMA 的历史集合、特殊位置与监督

[UniLM，§2.3、图 1、式 2](https://arxiv.org/pdf/1905.03197#page=4) 的序列到序列任务展示共享栈中可用可见性关系阻断源到目标的读取。原文含源侧特殊位，使用多种预训练目标和掩码重构。[T5 §3.2](https://www.jmlr.org/papers/volume21/20-074/20-074.pdf#page=17) 的全前缀也与此处条件不同。两者都是可见性推理的参照，未证明 LETTER 的 H-only 是唯一或最优选择。

本项目直接限定跨商品的历史 SID 之间增加反向边，提示及分隔符不加直连。以层为单位追踪依赖，某个早期 SID 可先读较晚的历史 SID，夹在二者间的标点下一层再读早期 SID，故“未新增直连”不等于标点永远没有后文信息。因所有历史位都在答案之前，每层历史与回答前的有效位置均不能读回答，答案位置可读取此前完整提示和历史，在答案区域内只读自身及先前答案，归纳可排除经多层绕回未知 gold 的路径。前提是历史标注正确且监督已移位。原项目 HistoryCollator、LETTER 的 modeling_letter.py:33–46、116–122 和既有未来后缀干预共同支撑该前提。训练实际为带温度的回答损失，不能仅引用原生 LLaMA loss。

[RoFormer §3.1–3.2、式 11–12](https://arxiv.org/pdf/2104.09864#page=4) 给出旋转内积的相对距离关系。[Transformers 4.31.0 LLaMA 180–188、309–345](https://github.com/huggingface/transformers/blob/v4.31.0/src/transformers/models/llama/modeling_llama.py#L309-L345) 先旋转 Q/K、拼接旧 K/V，再重复分组并缩放点积。按旧 token 坐标保留 RoPE 与历史边干预可以共存。交换 SID 会改变码与坐标的组合，开放双向边没有消除位置表达。RoPE 的数学关系不证明置换不变性。

## 训练与独立生成为什么能分阶段复用对照

对照 [PyTorch 2.6 SDPA](https://docs.pytorch.org/docs/2.6/generated/torch.nn.functional.scaled_dot_product_attention.html) 与 [v2.6.0 functional.py:5720–5840](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/nn/functional.py#L5720-L5840)。浮点 mask 为相加偏置，布尔真表示可参与，非方阵内置 causal 是左上对齐，dropout 由传入概率控制。此次源码索引中检索字串 `attn_bias +=` 无命中，实读第 5747 行为赋值加法。项目用显式有效边和 0/−∞，物理 query 从 K−Q 开始，SDPA dropout 为零。因此不能用非方阵左上角规则替代这里的缓存语义。训练、验证限定 efficient，独立生成走 native eager，dtype、量化与无效行细节有差异，保持的是有效边目标。

[4.31.0 的移位、生成坐标和 KV 父链](https://github.com/huggingface/transformers/blob/v4.31.0/src/transformers/models/llama/modeling_llama.py#L823-L889) 和 [beam 主循环](https://github.com/huggingface/transformers/blob/v4.31.0/src/transformers/generation/utils.py#L2976-L3008) 给出库级入口。上游 modeling_llama.py 的 SHA-256 与本项目 eager 安装检查固定的值相等。实际方法先整体处理历史，目标追加时不再增加历史位，缓存历史不需要因新目标更新。beam 重排要同步缓存和历史前缀身份。历史有界检查和本轮证据覆盖见 [LLaMA 报告](../llama/LLAMA.md)，不能据此声称不同后端的 logits 逐位相等。Beauty 两个条件按阶段匹配，Instruments 的旧 A0 没有相同训练后端，故不能沿用 Beauty 的因果归因范围。
