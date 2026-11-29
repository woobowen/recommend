# A′ 与 B 的控制变量与运行依据

## 研究对照

A 为历史双卡 FlashAttention 2 全因果训练。A′ 与 B 复用已经运行完成的 B 单卡训练实现。A′ 与 B 各自从原始 LLaMA-7B 基座独立训练，A′ 使用全因果可见关系，B 在因果图上额外开放有效历史 SID token 之间的全部边。两组的 response-only 监督继续预测目标 SID 和 EOS。

对有效 query 位置 i，有效 key 位置 j 在 A′ 中当且仅当 j ≤ i 可见。B 保留这些边并增加 H[i] 与 H[j] 同时成立的边。训练代码 `attention.py`、推理 mask 代码 `inference_attention.py`、输入和 padding 代码均与 B 冻结提交逐字节相同。训练沿用 BF16 efficient SDPA 的显式偏置，在同一 LLaMA stack 中保留 RoPE 和相同参数。生成沿用 Transformers 原生 eager。causal 模式在原生 padding 和 causal bias 上保留原值，B 修改有效历史相交项。两个模式沿用 decoder cache 所属检查及相同的 beam cache 重排。

工程改动位于正式模式和路径选择、审核运行门禁、A′ 有界 7B 检查、正式评价身份、训练流对齐和全量 CPU 复算。A′ 的 evaluator 元数据描述为实际使用的 Beauty.inter.json 插入顺序。原 B 记录、生成及评价原件留在旧命名空间。

## 基座、初始化与训练流

基座是 huggyllama/llama-7b revision `4782ad278652c7c71b72204d462d6d01eaaf7549` 的服务器固化资产。环境为 `/data/bwwu/envs/letter-20261110/bin/python`，固定 torch 2.6.0、Transformers 4.31.0、PEFT 0.5.0、Accelerate 0.21.0、DeepSpeed 0.16.9 和 bitsandbytes 0.45.5。两组共用 LETTER 官方 Beauty SID、源数据和 965 个新增词元。训练从 8-bit 基座构造嵌入、LM head 和 LoRA，r=8、alpha=16、dropout=0.05，训练 450 个张量、290,037,760 个参数。LoRA-B 以零初始化，seed 42。A′ 冷启动预跑与早期 B-mode 冷启动预跑 450 项 step-zero 摘要均相同，完整映射 SHA-256 为 `42a876f7d54cbd361e0db20d8de4ed4bf23550536217207397fcca7ea9dca008`。B 正式训练保留了共同构造配置、零初始化、基座和 tokenizer；完整 step-zero 张量哈希仅存于早期有界 B 运行。

四个 epoch 每轮 131,413 条不同样本、131,424 个实际样本位置、16,428 个 micro-batch。每八个 micro-batch 更新一次，沿用虚拟双 rank 每八行交替和各 rank 的 Python 模板 RNG。梯度累积跨越 epoch 边界，四个完整验证与 checkpoint 边界分别是 2053、4107、6160、8214。实际 B 四轮 525,696 个样本位置顺序组成的 8,214 个全局 64 样本批的哈希为 `83afc71934bffdc346c7e9dba1d30410bb573c0aa53728299e9d62f20b2370ab`。A′ worker 在训练结束后逐行核验完整次序，并比对 B 实际保留的 312 个训练张量日志窗口。验证输入的 44,726 条完整 CPU 重放在两个冻结源版本上得到相同张量流哈希，B 正式历史日志保留损失和协议。

DeepSpeed ZeRO-2 的实际 micro-batch=8、gradient accumulation=8、有效 batch=64。使用 AdamW、LR 2e-4、weight decay 0.01、betas (0.9, 0.999)、epsilon 1e-8、cosine、warmup ratio 0.01、梯度裁剪 1.0、gradient checkpointing。响应 loss 的 temperature 为 0.8。每个八行 micro-batch 内按原生 response token 平均，再按累积规则更新。验证 loss 最小的 checkpoint 进入生成，同分取较早步，导出前经张量等值检查。

## 评价和配对统计

使用正式 B 的只读 Beauty replay，固定输入 SHA-256 `2e69ea72e47eb978e3d7375c47aa62cd3d3588fa633bdf7b6d1cf7000adc23b2`，Beauty 用户轴 SHA-256 `7430079e2b917dfa5e4bb8ead2702fb6c622fb48ffb684dd2889780f9480af7f`。五个条件各覆盖顺序一致的 22,363 人，20 beam 和 20 个返回候选。生成的 canonical target、SID 槽、padding、position IDs、排列及实际 prefill digest 与 B 对照核验。恒等排列检验在各模型自身的 Normal 参照上实施。

官方 evaluator 提供 16 个 SID 与 collision-corrected item 指标。独立复算读取全量原始候选、候选顺序和分数，依照相同规则重算每用户与全部汇总。用户级配对 bootstrap 统一使用 NumPy PCG64，seed 20261113，5,000 次有放回抽样，复用同一个索引流计算两组及五条件。百分位区间为 2.5% 与 97.5%。D 定义为 B 的 Shuffle−Normal 减去 A′ 的 Shuffle−Normal，正值对应 B 的绝对损失较小。每组相对变化以其自身 Normal 为分母。用户重采样针对本次固定的两个 seed-42 模型，跨训练种子稳定性未覆盖。历史 A 和 A′ 的差异用于理解整套不同训练条件的综合影响。
