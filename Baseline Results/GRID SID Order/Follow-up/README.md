# GRID SID 顺序实验补充交付

维护人 Jingchen Yin（Justin-hub-coder）。本目录补齐 Beauty 和 Instruments 首轮的固定首位、固定前两位评估，以及 Instruments 复跑和 Toys 的单向 encoder、decoder-only 实验。既有原序、shuffle3 和 shuffle4 首轮结果见上级实验报告。

| 数据集与运行 | 评测 | 正式记录 |
|---|---|---|
| Beauty 首轮 | 两种后缀重排 | [单向 encoder](prior_suffix/causal-beauty/formal_v1/run/stage_result.json) · [decoder-only](prior_suffix/decoder-beauty/formal_v1/run/stage_result.json) |
| Instruments 首轮 | 两种后缀重排 | [单向 encoder](prior_suffix/causal-instruments/formal_v1/run/stage_result.json) · [decoder-only](prior_suffix/decoder-instruments/formal_v1/run/stage_result.json) |
| Instruments 复跑 | 原序及四种重排 | [单向 encoder](followup/instruments-causal-seed43/formal_v1/run/stage_result.json) · [decoder-only](followup/instruments-decoder-seed43/formal_v1/run/stage_result.json) |
| Toys | 原序及四种重排 | [单向 encoder](followup/toys-causal-seed42/formal_v1/run/stage_result.json) · [decoder-only](followup/toys-decoder-seed42/formal_v1/run/stage_result.json) |

[28 项指标](metrics.md) · [资产和复现](reproduction.md) · [三阶段记录](audit.md)

## 实验设置

四次新增训练从随机初始化开始，历史 SID 按原序输入，以验证 Recall@5 选出最佳 checkpoint。Instruments 两个模型训练种子为 43，沿用首轮各自的训练配置及 deterministic 设置。Toys 两个模型训练种子为 42，采用已有 Toys Qwen SID 的数据、模型宽度与训练配置。单向 encoder 保留 4 层 encoder 和 4 层 decoder，在 encoder self-attention 施加 SID token 级因果 mask。Decoder-only 采用 8 层因果 T5。生成 beam 为 10，沿用 GRID 的逐层候选概率乘积排序，测试指标按每用户完整目标 SID 命中汇总。

shuffle3 和 shuffle4 分别排列每件历史商品的前三位与全部四位。固定首位排列第 2–4 位，固定前两位排列第 3–4 位。两种后缀模式均允许恒等排列。置换发生在按原层级查表之后，保留商品顺序和目标 SID 顺序。评测种子为 2026。每个数据集内，同一条件的历史置换按数据集、用户及商品历史位置确定。置换计数包含 loss 与生成路径的两次应用。

新增训练的入口是 [train_eval.py](followup/runtime_v2/train_eval.py)，Toys decoder-only 使用 [v3](followup/runtime_v3/train_eval.py)。两个模型实现随 [encoder 快照](followup/runtime_v2/reference/causal/causal_encoder.py) 和 [decoder 快照](followup/runtime_v2/reference/decoder/decoder_only.py) 保存，原 GRID 数据处理与评价器位于同目录的 `source_snapshot`。固定首位补测使用 [eval_keep1.py](followup/keep1_runtime_v1/eval_keep1.py)，先前的四组后缀评估使用 [eval_suffix.py](prior_suffix/runtime_v2/eval_suffix.py)。

表内保留 Instruments 首轮的原件，两轮结果各自以同一次训练的原序指标为分母。每组使用一次训练或既有 checkpoint，报告保存的点估计。


## 与原始训练的关系

[首发与八模型五条件索引](../README.md#八个训练及五条件结果导航)逐个关联首发的四个模型及各自的 S2/S3b 补评，并连接本目录新增四个模型的两组结果记录。首发训练没有因补评重复计数。

Beauty 普通 ED control 指回[五 seed Beauty 普通 ED seed 42](https://github.com/woobowen/recommend/blob/927114e70187931386d0bf29dcfbc22cfed8ac95/5seed%20Results/runs/beauty/shuffle/seed_42/stage_result.json)，best 6500。两个 stage_result 的 Git blob 相同，汇总按同一训练计。Instruments 双向普通 ED control 指回[main Instruments 普通 GRID ED 原结果](https://github.com/woobowen/recommend/blob/3632b0524ebf6ac09b87b53945025bf4334aaff1/Baseline%20Results/Instruments%20GRID%20Qwen/run/result.json)，best 6100；Normal 与原结果核对，补充 Shuffle 评价沿用该 checkpoint。
