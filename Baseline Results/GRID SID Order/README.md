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
