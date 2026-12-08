# Qwen SID + GRID 历史顺序鲁棒性

维护人 Jingchen Yin（Justin-hub-coder）。本实验比较 Beauty 和 Instruments 上两种 GRID 架构对历史商品 SID 码位重排的敏感度。先前正式实验四组均已完成。本次发布保留服务器运行原件和此前的 Beauty decoder-only 发布。

| 模型 | Beauty | Instruments |
|---|---|---|
| GRID 单向 encoder | [运行原件](causal-beauty/formal/) · [有效配置](causal-beauty/formal/run/config.yaml) · [结果](causal-beauty/formal/run/stage_result.json) | [运行原件](causal-instruments/formal/) · [有效配置](causal-instruments/formal/run/config.yaml) · [结果](causal-instruments/formal/run/stage_result.json) |
| GRID decoder-only | [原报告](../Beauty%20GRID%20Decoder%20Only/README.md) · [结果](../Beauty%20GRID%20Decoder%20Only/formal_v1/run/stage_result.json) | [运行原件](decoder-instruments/formal/) · [有效配置](decoder-instruments/formal/run/config.yaml) · [结果](decoder-instruments/formal/run/stage_result.json) |

[补充实验与 28 项全量结果](Follow-up/README.md) · [指标表](metrics.md) · [输入资产与四种复现起点](reproduction.md) · [三阶段记录](audit.md)

## 模型与推理协议

上游复用 Qwen2.5-7B-Instruct 文本向量经 RQ-KMeans 得到的四码 SID。SID tensor 为四层 × 商品数，内部商品 ID 选列，0–255 为码值，padding 为 −1。第四码沿用基线消歧轴。商品原始 ID、向量与商品列对应的材料见复现说明。两域均按历史商品时间顺序训练，从头初始化，seed 42，以验证 Recall@5 选最佳 checkpoint。

- [单向 encoder](causal-beauty/runtime/causal_encoder.py) 在 4 层 T5 encoder 的第一层合并 padding 与 SID token 级因果 mask，后续 encoder 层沿用同一 position bias。SID token 仅可看当前及左侧 token。同一商品内部也遵循该规则。4 层自回归 decoder 的 cross-attention 可读全部有效历史。训练、验证和测试都用该 encoder mask。Instruments 冻结入口在 [runtime/run.py](causal-instruments/runtime/run.py)。
- [Instruments decoder-only](decoder-instruments/runtime/decoder_only.py) 和 [Beauty decoder-only](../Beauty%20GRID%20Decoder%20Only/runtime_v3/decoder_only.py) 以 8 层 T5 causal stack 读取历史，每件商品四码后插入 SEP，末尾 PRED 和前三个目标码训练四个下一码预测头。训练合计四级交叉熵，生成缓存历史 KV。两个 decoder-only 作业保留各域自己的训练配置。
- [历史批处理](causal-beauty/runtime/source_snapshot/src/data/loading/components/collate_functions.py) 展开历史 SID 并生成 padding mask，测试标签是最后一件目标商品的标准四码。[ProtocolMixin](causal-beauty/runtime/source_snapshot/codex/plan_v1_1/protocol.py) 在测试将每件历史商品已按各原层级查表得到的 embedding 做 gather。unshuffle 保持原序，shuffle3 打乱前三码，shuffle4 打乱全部四码。排列按 eval seed 2026、数据集、用户、历史位置、模式哈希确定，允许抽到恒等排列。
- 三种模式共享各自模型的 checkpoint 与测试集。beam 为 10，合法前缀屏蔽关闭。沿用 GRID 的逐层候选概率乘积排序及 [SID 指标](causal-beauty/runtime/source_snapshot/src/components/eval_metrics.py)，评价每用户标准完整 SID 是否命中及首个命中的排名。原件保存了汇总指标，未保存逐用户候选、无效候选或重复候选率。

## 推理补充实验

[测试入口](eval_suffix.py) 复用四个原最佳 checkpoint、各自的历史 mask、数据及评价器。新增 `keep1_shuffle_suffix` 固定第 1 位，从第 2–4 位的六种排列确定一种。`keep2_shuffle_suffix` 固定前两位，从第 3–4 位的两种排列确定一种。两组的恒等排列都参与选择。使用原 per-user × 历史位置粒度、seed 2026，在模式字符串中保留新的条件名，使同数据集的两种模型收到相同的抽样序列。每组两种条件分别全测试一次，目标 SID、历史商品顺序、padding 和特殊 token 沿用历史处理。此提交收录既有结果与补充评测的启动代码。


## 八个训练及五条件结果导航

[架构 Follow-up](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order/Follow-up/README.md) 包含首发模型的 S2/S3b 补评和新增四个模型。表中每行对应一个选中权重，两个结果列共用该行权重。八次训练共 40 条评价。Normal、S3a 和 S4 记录在首发或新增模型正式结果中，S2 固定前两位并交换或保留末两位，S3b 固定第一位并对后面三位取排列。

| 模型 | 数据集 | 训练 seed | 最优步 | Normal/S3a/S4 | S2/S3b |
| --- | --- | --- | --- | --- | --- |
| causal GRID ED | beauty | 42 | 10900 | [结果](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order/causal-beauty/formal/run/stage_result.json) | [补评](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order/Follow-up/prior_suffix/causal-beauty/formal_v1/run/stage_result.json) |
| GRID decoder-only | beauty | 42 | 5900 | [结果](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/Beauty%20GRID%20Decoder%20Only/formal_v1/run/stage_result.json) | [补评](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order/Follow-up/prior_suffix/decoder-beauty/formal_v1/run/stage_result.json) |
| causal GRID ED | instruments | 42 | 7600 | [结果](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order/causal-instruments/formal/run/stage_result.json) | [补评](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order/Follow-up/prior_suffix/causal-instruments/formal_v1/run/stage_result.json) |
| GRID decoder-only | instruments | 42 | 5300 | [结果](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order/decoder-instruments/formal/run/stage_result.json) | [补评](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order/Follow-up/prior_suffix/decoder-instruments/formal_v1/run/stage_result.json) |
| causal GRID ED | instruments | 43 | 9100 | [结果](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order/Follow-up/followup/instruments-causal-seed43/formal_v1/run/stage_result.json) | [补评](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order/Follow-up/followup/instruments-causal-seed43/keep1_formal_v1/run/stage_result.json) |
| GRID decoder-only | instruments | 43 | 4900 | [结果](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order/Follow-up/followup/instruments-decoder-seed43/formal_v1/run/stage_result.json) | [补评](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order/Follow-up/followup/instruments-decoder-seed43/keep1_formal_v1/run/stage_result.json) |
| causal GRID ED | toys | 42 | 7000 | [结果](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order/Follow-up/followup/toys-causal-seed42/formal_v1/run/stage_result.json) | [补评](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order/Follow-up/followup/toys-causal-seed42/keep1_formal_v1/run/stage_result.json) |
| GRID decoder-only | toys | 42 | 6300 | [结果](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order/Follow-up/followup/toys-decoder-seed42/formal_v1/run/stage_result.json) | [补评](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order/Follow-up/followup/toys-decoder-seed42/keep1_formal_v1/run/stage_result.json) |

Beauty 普通 ED control 指回[五 seed Beauty 普通 ED seed 42](https://github.com/woobowen/recommend/blob/927114e70187931386d0bf29dcfbc22cfed8ac95/5seed%20Results/runs/beauty/shuffle/seed_42/stage_result.json)，best 6500。两个 stage_result 的 Git blob 相同，汇总按同一训练计。Instruments 双向普通 ED control 指回[main Instruments 普通 GRID ED 原结果](https://github.com/woobowen/recommend/blob/3632b0524ebf6ac09b87b53945025bf4334aaff1/Baseline%20Results/Instruments%20GRID%20Qwen/run/result.json)，best 6100；Normal 与原结果核对，补充 Shuffle 评价沿用该 checkpoint。

[本轮补齐说明](https://github.com/woobowen/recommend/blob/SID-Order-Invariance/delivery_20261123/HISTORICAL_SUPPLEMENT_20261208.md)
