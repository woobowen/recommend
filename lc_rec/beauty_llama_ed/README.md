# LETTER-Beauty-LLaMA-ED

固定 Beauty 数据划分、LETTER SID 与 LLaMA revision `4782ad278652c7c71b72204d462d6d01eaaf7549`。在 Normal 上训练及选模，随后测量同一状态的 Normal、Shuffle2、Shuffle3a、Shuffle3b、Shuffle4。历史 A、执行条件更匹配的 A′ 和 H-only 双向的 B 保留原实验身份。见 [方法依据](method_basis.md)、[正式执行](FORMAL.md) 和 [历史预跑](evidence/README.md)。[历史修复报告](evidence/repair-20261204/FINAL_REPORT.md)保存有界真实 7B 闭环和旧限额下的 PARTIAL。预算、接续入口、V2 原件补齐、复核及部署对应见[正式前收尾报告](evidence/closeout-20261204/FINAL_REPORT.md)。

正式实验已于 2026-12-07 EST 完成。训练、选模、全量指标复算、历史对照、配对统计和核心审核包见[正式结果与验收](evidence/formal-results-20261207/INDEX.md)。

## 数据流

`data.py` 使用冻结 LETTER-LC-Rec Collator 得到旧拼接序列及监督 mask。把 mask 指出的 5 个监督位置依次拆为四个 SID 和 EOS，把前面的 BOS、指令、历史及回答边界全部交给 encoder。encoder 只收到历史时点可见信息，任意两处有效 token 都可以相互注意。batch 右侧 padding 不成为键，RoPE 的位置以有效 token 为坐标。decoder 位置从 0 起，用 BOS、SID1、SID2、SID3、SID4 分别预测 SID1、SID2、SID3、SID4、EOS。温度 0.8 只作用于训练和验证的 loss logits，使用一次目标交叉熵，直接对应同位置 label。

`model.py` 对同一组 32 个 LLaMA blocks 执行两次计算。第一个计算使用 source mask 产出逐 token 的最终 encoder memory。第二个计算使用因果 target mask，在第 8、16、24、32 个 block 后各用一个独立 cross-attention 读取这个 memory。四个模块内部为 512 维、8 heads × 64，包含可训练 query RMSNorm、Q/K/V/O。Q/K/V 使用独立 CPU RNG seed 314159 和 PyTorch Linear 的 fan-in 初始化，RMSNorm 缩放从 1 起，O 从 0 起。共享的 LoRA 和 embedding 由 source 和 target 两条反传路径更新，独立的原 LM head 仅用于 target 预测且和 embedding 不绑。全量 embedding/head 保持可训练。新模块计算数据依赖 target query 与 source K/V。训练每个微批重新编码，无跨 step memory。gradient checkpointing 显式传入各自 attention mask、位置及当前 memory。

`state.py` 从相同的只读预训练源和原 tokenizer 启动。复用现有 Transformers 4.31.0、PEFT 0.5.0、bitsandbytes 0.45.5 路径。共享 backbone 线性权重训练时 int8，采用 BF16 计算和 FP32 训练参数。生成从原资产加载 BF16 数值权重；source encoder 仍用原 BF16 路径，每个 source 独立计算以固定形状。decoder 将这些现存数值权重逐投影上转 FP32，LoRA、embedding/head 与 cross 使用 FP32；没有重新加载另一份高精度模型。该路径关闭 TF32，复用原 RoPE buffer，保留原位置与可见性语义。PEFT rank 8、alpha 16、dropout 0.05，目标为 Q/K/V/O 及 MLP 三类投影。正向使用旧项目已经审查的 PEFT int8 residual 兼容层。源和目标公用一个 adapter，checkpoint 重算无需切换 adapter。全量训练状态另包含 FP32 AdamW moments、cosine scheduler、CPU/CUDA/Python/NumPy RNG、由固定 replay plan 决定的下一微批 cursor、选模记录和待累积梯度。重载核对名称集合、张量形状和类型，预跑额外验证内容与恢复后的更新。

## 协议

`train.py` 使用按原 Accelerate 规则串行化的两个逻辑 rank，两个 seed 42 的 Python 数据随机流选择 17 个原模板。加载验证时用同样的 NumPy 流，每用户 2 个验证模板。8 行微批，每 8 微批累积到有效 batch 64。每轮 131,424 次训练呈现，4 轮 8,214 次更新。验证/选模边界为更新 2,053 / 4,107 / 6,160 / 8,214。第 1、3 个边界保留 4 个待累积微批。验证正常微批是 8 行目标 token-mean；尾批仍补齐 8 行 forward 来固定形状，但 loss 只计算真正的 6 行及其 30 个目标 token，填充的两行不进入选模损失。旧实现先求 8 行均值再乘真实行数，会计入补齐行。历史 Beauty A′/B 仍保留旧聚合。缺少历史逐行 loss，现存证据无法确定聚合差异是否影响它们选中的 checkpoint。选模取完整 Normal 验证损失严格最小的较早 epoch。保留 warmup 1%、AdamW 2e-4、weight decay 0.01、betas 0.9/0.999、epsilon 1e-8 和 cosine，同样的 max grad norm 1。训练在单卡上用原 recipe 对应的 FP32 AdamW 更新，存在相对于 A′/B 的 ZeRO BF16 运行路径和数值执行差异。

`generate.py` 使用原作者逐位置允许集合，四个 SID 位后强制 EOS。20 个 beam / 20 返回，沿用确定性 full-vocabulary log-softmax、在其后应用有约束的 top-k，保留目录外和重复候选。一个用户的历史只 encoder 一次，K/V 投影也只为该来源计算一次。正式生成路径是 `FixedPrefixInference`：每一步执行同样的 20 beams × 5 decoder 物理位置，未出现的未来位置填 0 并被 causal mask 屏蔽。只复用 encoder memory 与 projected cross K/V；decoder self-cache 已禁用，显式传入 cache/past 会报错。旧 BF16 cached/no-cache 及变长 FP32 self-cache 都不能作为已验收生产入口。beam 每一步保存父索引并检查用户归属。每条完整候选的 score 为含 EOS 的五个 log 概率之和除以 5，即 HF 4.31 的 EOS 前解码前缀长度（BOS + 四个 SID）。历史 decoder-only 的分母还包括 prompt；在各自用户内该定长分母保持排序。保存原 token、候选、分数、稳定排序、源身份与五条件分块回执。

`independent_metrics.py` 对每一条原候选按 frozen Beauty evaluator 和作者 CCE 三方逐项复算，不过滤目录外组合。保留全部 16 项与逐用户值。主表采用 item CCE Recall/NDCG@5/10/20。`comparisons.py` 顺次输出 Normal、各模型相对自身 Normal 的绝对/相对变化及保持率、强弱扰动差异与差中差。用户配对 bootstrap 采用同一用户轴及固定 PCG64 20261113、5,000 次抽样和线性百分位 95% 区间。区间未作多指标校正，描述固定 seed 模型与固定扰动实例的用户抽样变异。

结构、容量、训练路径及计算预算均不同于 A′ 和 B。保留 RoPE 的双向 source 仍可对排列敏感。既有 A 使用历史训练条件，是描述性参照。正式五条件结果才回答本轮研究问题。

## 有界证据的适用范围

真实 7B 预跑执行过 5 次更新并产生零命中，覆盖技术闭环。40 个 native 对照的成对完整输出矩阵在原运行中未保存，cursor20 完整状态已被后续状态覆盖。20 套同 logits 的 beam 重放验证 scorer 在固定 logits 下的实现；完整模型的自由生成跨实现一致性及正式推荐能力仍待正式结果。结果解释顺序为 Normal、各模型 Shuffle 相对自身 Normal 的变化、模型间对照。
