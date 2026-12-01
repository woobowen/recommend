# LETTER Instruments 的历史 SID 双向注意力

本实验检验 Beauty A′／B 上观察到的顺序敏感性变化能否在 Musical Instruments 重现。B 从原始 LLaMA-7B 独立训练一次。Normal 用于训练和验证，验证 loss 选中的同一 adapter 用于 Normal、Shuffle2、Shuffle3a、Shuffle3b、Shuffle4 的全量评价。历史 A 提供对照。

## 原始条件与实现对照

| 条件 | Instruments A | Instruments B |
|---|---|---|
| 基座 | `huggyllama/llama-7b@4782ad278652c7c71b72204d462d6d01eaaf7549` | 相同固定权重和 tokenizer 原件，独立初始化 |
| 数据与 SID | LETTER 作者提交 `8d0154e28de37dbb6e24871c508ad8ddb1921cda` 的 Instruments | 逐文件 SHA-256 绑定同一份 index、inter、item |
| 轴与切分 | 24,772 用户，9,922 物品，9,897 个完整 SID，206,153 条交互。最后一项测试，倒数第二项验证，训练用更早的交互 | 保持原 LETTER `SeqRecDataset` 和切分 |
| 样本 | 训练 131,837 行，每行从 seqrec 模板抽一次。验证两模板共 49,544 行 | 同一逻辑 rank 采样及 prompt RNG、相同 20 项历史、分隔符和 author collator |
| token | 基础 32,000，原词表追加 918 个 SID token。训练右 padding，测试左 padding，pad 0，2048 上限 | 同一词表，训练额外返回布尔历史 SID mask |
| 微批及样本权重 | 2 GPU，8 样本／rank，GAS 4，global batch 64。Accelerate 每轮补齐 3 行 | 同 2 个逻辑 rank 交替，8 样本／microbatch，GAS 8。每轮 16,480 个微批次、2,060 更新，共 8,240 更新 |
| 参数 | int8 BNB frozen base，BF16 ZeRO-2，GC，LoRA r8/alpha16/dropout .05，7 组投影，embedding/head 可训练，450 tensors、289,652,736 参数 | 保持。预跑记录实际 optimizer membership 和参数摘要，独立 rank 的 CUDA dropout 流与累加次序有差异 |
| 目标与优化 | response-only shifted CE，temperature .8，AdamW lr 2e-4、wd .01、betas .9/.999、eps 1e-8、clip 1、cosine、warmup 83 | 保持。短预跑执行短预算 scheduler，正式 8,240 步推导相同 warmup 83 |
| 验证与选择 | 每 epoch 完整验证，小者优先，历史选中 8240，loss 1.5409067869186401 | 每 epoch 完整验证和保存，独立选择，step 2060/4120/6180/8240，保存 best 和最近完整 checkpoint |
| 注意力 | 两卡 FlashAttention 2，确定性 backward 设置 | 单卡 BF16 efficient SDPA，历史 SID 扩展可见边。生成使用原生 eager 并扩展 mask |
| 五条件生成 | Prompt0，逐用户，20 beams/20 返回，max_new_tokens 10，early stop，按位置约束和 EOS，BF16 eager。Normal 两 rank，Shuffle V2 一 rank | 一张卡沿同一冻结用户轴。逐用户输入、目标、位置、随机排列逐项校验，持久化同一选定 adapter 下的五条件候选、分数和排序 |
| 指标和统计 | 16 指标，允许无效候选、重复候选和历史物品，保留 collisions，Item 指标使用 CCE | 原生 metrics 和独立复算。按相同用户及实际输入配对，PCG64 seed 20261113、5000 次 bootstrap，输出绝对／相对变化和差中差 |

旧 A 运行及基线评估的固定提交为 `4c6a83d9ba42dc2fe737792759e410ef1874da76`。V2 运行提交为 `e2f54ebd2d7709821de1071693f91644f5ed9a30`，五条件结果记录由 `457c1c60853582693633cdae741e883f2bf2d643` 发布。历史 adapter SHA-256 是 `f4651c5c6e6ed841cd3384c0c8ebfab30880e94597e515ffa21916b876001ed5`。历史正式初始张量无完整逐张量哈希。正式模型与源数据位于 `settings.py` 内定义的 new-server 持久路径，模型继续复用已验证的两个 LFS 分片及路径、大小、mtime 核对。 [历史五条件原件及复现](https://github.com/woobowen/recommend/tree/457c1c60853582693633cdae741e883f2bf2d643/lc_rec/shuffle/results/v2-a0-instruments/final-20261121)

## 代码入口

- [历史注意力](../beauty_history_attention/attention.py) 与 [原生 eager 生成](../beauty_history_attention/inference_attention.py) 沿用 Beauty B `f35a06132c9a969b04b782f8d98f32de966da947`。对有效 query，原 causal 边保留，历史 SID query 可额外读取所有有效历史 SID key。目标 token 沿 causal 顺序。RoPE 和 Q/K/V 保留原路径。
- [历史 SID 标记](../beauty_history_attention/inputs.py) 匹配完整 seqrec 模板和 author tokenization，真值只覆盖历史物品 SID。模型通过历史 mask 完整 prefill，缓存扩展与 beam 重排继续走原路。单 token decode 无新的双向边。
- [训练入口](train.py) 将 Instruments 的 `DatasetIdentity` 交给共享单卡训练。复用原版数据、标签、loss、LoRA 和 ZeRO-2 机制。训练的两个配置仅切换 mask 模式，causal 用于有界工程对照。
- [评价入口](evaluate.py) 将已核验的 V2 replay、原 Instruments tokenizer、采样顺序及冻结 primary 评价器交给共享生成和持久化代码。全量主评价读取原五条件的 per-position 约束、原排序与失效候选口径。模型身份、计划、全部测试用户和中间事务通过校验后发布。
- [比较入口](compare.py) 独立从保存的 beams 逐项复算，再计算用户配对及跨数据集描述性结果。Instruments A/B 仍包含 FlashAttention 2 到 SDPA、双卡到单卡及 CUDA 随机过程变化，归因强度与 Beauty A′/B 有差别。

## 执行

本轮脚本分开处理预跑与正式运行。 `pilot.py` 首轮短训、保存后继续三轮。 `validation.py` 使用短训导出的 adapter 验证原生 eager、target 防泄漏、缓存、20 beam、五条件和分块恢复。 `submit-preflight.sh` 复用历史 Instruments V2 已验收的 detached runner。 `deploy.sh` 导出 Git 固定提交并对每个文件作 SHA-256 检查。

正式计划由 `formal plan` 生成，采用独立命名空间、快照和输出路径。正式门禁要求同一固定计划外部 SHA、网页二审通过记录、单独用户授权 SHA。 `formal gate` 复核记录与 GPU，`formal submit` 才提交。 `formal observe --attempt 1` 只读查询原 ID。掉线重连先查询同一尝试。失败重试沿用原计划和授权，调用下一 attempt 前要求已有尝试真实清收并保存可用完整 checkpoint。训练按 8,240 次更新、生成按所有 24,772 用户 × 五条件、统计按全量矩阵验收。预算和正式启动命令见随本轮审核证据交付的正式计划。
