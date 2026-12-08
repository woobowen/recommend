## 独立复核 — 运行矩阵、14 项补评和 main 参考

审核者为独立子代理 `/root/matrix`。实际读取工作区 v1.5 的 AGENTS.md、PROJECT_RULES.md §8–9 和 REMOTE_EXECUTION.md 的适用章节。以下检查通过本地 Git 固定对象、只读 Python 3 标准库和 GitHub Release API 完成。本轮未改变实验、载入模型或下载这些大型权重。

### 去重结果与原件核验

| 矩阵组 | 独立训练 | 独立 checkpoint × 正式条件 | 核对依据 |
| --- | ---: | ---: | --- |
| Beauty GRID SID 普通 ED 42–46 | 5 | 15 | 每个 seed 在 `5seed Results/runs/beauty/shuffle/seed_{42..46}/` 的 N、S3a、S4 原 test JSON 及 stage result。 |
| Beauty GRID SID 因果 ED、Decoder-only | 2 | 10 | 同 checkpoint 的原三评加两次 suffix 正式评价，每模型五条。 |
| Beauty LETTER SID 小型 TIGER | 1 | 3 | `LETTER SID + TIGER/runs/beauty` 三个原 test JSON。 |
| Instruments 原 GRID SID 普通 ED 42、43、44 | 3 | 5 | 42 的 N、S3a、S4；43、44 各一条 N。 |
| Instruments 原 GRID SID 因果 ED／Decoder-only 42、43 | 4 | 20 | 原 stage 与 suffix stage，均按同 checkpoint 合并，每模型五条。 |
| Instruments 固定 LETTER SID 学弟 5400、我方 5200 | 2 | 4 | 5400 的 N、S3a、S4；5200 的 N。独立 run、权重 SHA 和选模步，训练 seed 都为 42。 |
| Instruments LETTER 共同目录重新拟合 GRID SID，5700 | 1 | 3 | 三份原 `native_evaluation.json` 的 N、S3a、S4 及各自 checkpoint strict reload 记录。 |
| GRID 合计 | 18 | 60 | 固定联合审计范围内 16／58，随后 main 的 43/44 原件各增加 1／1。 |
| 我方 LLM | 8 | 40 | 逐运行指标文件中各五个条件和八个不同的 adapter/selection 身份。 |
| 主矩阵 | **26** | **100** | Beauty、Instruments，排除旧 V1、未纳入的历史普通 baseline、预跑和 MLP。 |
| main Beauty LETTER LLaMA 参考 | 1 | 3 | 独立适配配置及选中 adapter；保留原 `unshuffle`、`shuffle_3`、`shuffle_4`。 |

以联合审计的 `evidence` 路径作索引，逐条打开 58 条范围内 GRID 原评价，比较原数值和可见的 checkpoint SHA；原件中 singleton metric list 与映射先按原格式拆包装后精确比较。按 SHA × 条件去重。Beauty 普通 ED 42 与架构对照 `Baseline Results/Beauty GRID Decoder Only/encoder_decoder_seed42/stage_result.json` 的原 stage JSON 同 Git blob `b700519fa31c301391474550f6d1ad41e906feec`。Instruments 普通 42 的 main 原 N 指向与架构普通双向 control 同一路径、同指标，该 control 标有 `trained_in_this_job: false`。学弟补充索引没有替主矩阵重算其他负责人的 refit/current LLM，交叉引用其原始发布。旧 Beauty 普通 ED best 12500 实为另一个 checkpoint，留历史索引。 [联合审计机器矩阵](https://github.com/woobowen/recommend/blob/fbce511aac32acbda11d0243a98644cc88f87236/docs/research/sid-order/audit-20261207/grid-runs-and-evaluations.json) · [学弟补充机器索引](https://github.com/woobowen/recommend/blob/a614d9f13871a90c7f4629bf1bf1f7cecfecdee2/delivery_20261123/historical-experiment-index-20261208.json) · [Beauty 对照原件](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/Beauty%20GRID%20Decoder%20Only/encoder_decoder_seed42/stage_result.json) · [Instruments 双向 control 原件](https://github.com/woobowen/recommend/blob/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order/causal-instruments/formal/run/bidirectional_control/stage_result.json)

LLM 逐区别读取 `47eb914f3e03cb727cb8d88a3a648faaa5eb7254` 下四份 `lc_rec/shuffle/results/v2-a0-instruments/final-20261121/metrics.csv`、`v2-a1-instruments/final-r0/metrics.csv`、`v2-a0-beauty-letter/final-r0/metrics.csv`、`v2-a0-beauty-g3/final-r0/metrics.csv`，以及 `lc_rec/beauty_history_attention/evidence/{aprime-results-20261201,formal-results-20261129}/metrics.csv`、`lc_rec/instruments_history_attention/evidence/formal-results-20261203/formal-originals/metrics.csv`、`lc_rec/beauty_llama_ed/evidence/formal-results-20261207/metrics/capture/official/metrics.csv`。合并比较表只抽对应的 A′ 或 B 行，G3 的条件在列轴上；以联合索引的八份不同 adapter/selection SHA 验证条件身份唯一。模型可恢复性由另一个审核独立覆盖。本计数核对没有把指标 CSV 当成全量逐用户候选。 [逐 LLM 运行索引](https://github.com/woobowen/recommend/blob/fbce511aac32acbda11d0243a98644cc88f87236/docs/research/sid-order/audit-20261207/llm-runs.tsv) · [LLM 正式版本入口](https://github.com/woobowen/recommend/blob/47eb914f3e03cb727cb8d88a3a648faaa5eb7254/lc_rec/shuffle_v2/README.md)

### 新增 Instruments 原 GRID SID 普通 ED seeds 43／44

| Seed | 最佳／终止 step | 选中 checkpoint SHA-256 | 正式评价 | Recall@5／Recall@10 |
| ---: | --- | --- | --- | --- |
| 43 | 6300／7300 | `fd3ceeb1156a5931222f997250236f7941a704cac051b92beb1bee3dff308e88` | N，27,530 用户 | 0.09139121323823929／0.10726480185985565 |
| 44 | 6400／7400 | `f7ef55e654c5e9910fc7fc882619318719400b5ab829c4581ad1f9cddb57e547` | N，27,530 用户 | 0.08921176940202713／0.10671994090080261 |

两个 seed 的 `result.json`、`status.json`、`formal/stage_result.json`、`formal/exit.json`、`formal/command.json`、`input_provenance.json`、`.hydra/config.yaml`、`checkpoint_identity.json` 相互能绑定。状态 exit 0、命令分别以 `--config-name=instruments_seed43/44` 调 `run/source/_运行/grid_stage.py`。使用已发布原版 Qwen → RQ-KMeans SID，4×10,611，SHA-256 `0f12825d1de428e8cba9d9827537be229446f0f076effbf6bd695efa42c83015`；输入回执在两 seed 中完全相同。原目录 231,312 次交互，时间排序同秒按源行，12,221 条重复 user/item 额外记录，训练用户 27,525，验证和测试均 27,530。切分 train `S[:-2]`、valid `S[:-1][-21:]`、test `S[-21:]`，训练排除五个短历史用户。配置 nominal max 320,000 步，正式早停分别 7300 与 7400。T5 风格 ED，四层、维度 128、6 heads、交叉熵、weight tying，`32-true`，按 `val/recall@5` 选模，`ckpt_path: null`。读取脚本调用 `trainer.fit` 而后用最佳 checkpoint 调 `trainer.test`。Release API 本轮确认两个真实资产均为 uploaded、159,095,214 字节、digest 与仓库身份一致。仓库原件见汇总测试、训练记录和终态，未见这两个 seed 的 Shuffle 原件或逐用户候选，未重下载载荷或验证加载。 [新增原件和冻结源码](https://github.com/woobowen/recommend/tree/3632b0524ebf6ac09b87b53945025bf4334aaff1/Baseline%20Results/Instruments%20GRID%20Qwen/Seeds%2043%20and%2044) · [真实权重 Release](https://github.com/woobowen/recommend/releases/tag/instruments-grid-seeds43-44-20261208) · [原 GRID Instruments 上游与切分](https://github.com/woobowen/recommend/releases/tag/instruments-grid-baseline-20261125)

### 下一步补评依赖

| Seed 42 固定模型 | 现有条件 | 尚缺条件 | 已核对的 checkpoint 取得入口 |
| --- | --- | --- | --- |
| Beauty 原 GRID SID 普通 ED best 6500 | N、S3a、S4 | S2、S3b | `order-checkpoints-beauty.zip` 的 `beauty/shuffle/seed_42/checkpoint_epoch=000_step=006500.ckpt`，159,331,630 B，SHA-256 `177e56c9cb45cf7cbd6afa98ad3db7c64a99ac9505cd002fad4d68a57879478c`。 |
| Beauty 固定 LETTER SID 小型 TIGER best 5200 | N、S3a、S4 | S2、S3b | `letter-tiger-originals.zip` 的 `project/experiments/letter_official_beauty_20261115_125008/formal/checkpoints/checkpoint_epoch=000_step=005200.ckpt`，159,331,630 B，SHA-256 `00008c81962552c9ee2b92d4495c1ace658c410d281a6a54356c0466be9f767f`。 |
| Instruments 原 GRID SID 普通 ED best 6100 | N、S3a、S4 | S2、S3b | `instruments-grid-original-assets.zip` 的 `run/formal/checkpoints/checkpoint_epoch=000_step=006100.ckpt`，159,095,150 B，SHA-256 `1464233a0787734a76fb1cd756c5ac3faac2c1c285d1baeda7f356aab4b85d37`。 |
| Instruments 固定 LETTER SID 学弟 best 5400 | N、S3a、S4 | S2、S3b | `letter-tiger-originals.zip` 的 `project/experiments/letter_official_instruments_yelp_20261116_142754/instruments/formal/checkpoints/checkpoint_epoch=000_step=005400.ckpt`，159,007,470 B，SHA-256 `ae3d9c69e9b0a0205a021a4afa02d041487491e8e88c94dc597a243d0a91d3e9`。 |
| Instruments 固定 LETTER SID 我方 best 5200 | N | S2、S3a、S3b、S4 | SHA-256 `1bf78fe86100474887f1f5851b9e478cd772a7a45bff5997520946ed4da87a03`，按本报告的定向服务器核查与转交条件。 |
| Instruments LETTER 共同目录重拟合 GRID SID best 5700 | N、S3a、S4 | S2、S3b | SHA-256 `64817119df777563fc8ca84f246099c96d35854d7de0620e38932d5221192087`，按本报告的定向服务器核查与转交条件。 |

S2 活动位为 3/4，S3b 活动位为 2–4。14 项等于五组各两项以及我方固定 LETTER 5200 四项。各前置历史处理和 hash 选择键以实验源码为准。架构 seed 42 有侧重不同的已有 suffix 实现并已全部覆盖。其他普通 ED seed 仍有空格，属于本次已有后续定义之外。四个公开入口在本轮 GitHub Release API 有实际上传状态、大包字节与 SHA 对应。已核对 archive member 的身份清单，未重新取出重哈希或加载成员。 [Beauty GRID 模型 Release](https://github.com/woobowen/recommend/releases/tag/justin-research-delivery-20261121) · [Beauty／Instruments LETTER TIGER 模型 Release](https://github.com/woobowen/recommend/releases/tag/justin-experiments-20261123) · [Instruments 原 GRID 模型 Release](https://github.com/woobowen/recommend/releases/tag/instruments-grid-baseline-20261125)

### main Beauty LETTER LLaMA 参考

原 `run/request.json`、训练 config/results、test records、`run/status.json`、`checkpoint/COMPLETE.json` 共同指向单独从 base 训练的 `letter_beauty_seqrec_batch64_20261122_155523`，非上一轮中止的多任务权重。组内 train seed 42、shuffle seed 2026，SeqRec only，micro batch 8 × accumulation 8 = 64，4 epoch，LoRA r8/alpha16 保存 `embed_tokens`/LM head，Int8 训练加载配 FP16、双卡单进程模型并行、原生 SDPA；生成不量化 FP16、beam20/return20、Prompt0。验证最低 eval loss 1.6796109676361084 选 checkpoint-6160，终止 8212 step，adapter SHA-256 `19cc9d5267049718c8b9f20ea860989a3922f6ca8188beab647a6ab8ed1b529a`。三个原 test JSON 与合并记录、各自产出 manifest、保存 CPU 验证逐指标一致。此前验证用 67,089 条保存用户条件记录复算汇总、用户顺序及目标和置换，本轮重核这些原始小型记录和 Release 资产摘要，未重做这次历史全数组复算。 [main 原运行树](https://github.com/woobowen/recommend/tree/3632b0524ebf6ac09b87b53945025bf4334aaff1/Baseline%20Results/Beauty%20LETTER%20Llama/run) · [保存的 CPU 复算回执](https://github.com/woobowen/recommend/blob/3632b0524ebf6ac09b87b53945025bf4334aaff1/Baseline%20Results/Beauty%20LETTER%20Llama/cpu_verification.json)

实际源中，作者 `vendor/LETTER/LETTER-LC-Rec/data.py:SeqRecDataset` 将交互 item ID 映射完整 SID，训练留最后两件并从第二件起构成监督，val/test 分别持后两件中的前／后目标，历史上限 20。工程 runner `run/runner/train.py` 处理 response-only label、模型并行、finite loss、epoch 与恢复保存。 `run/runner/test_recommendation.py` 生成 Top-20，取 `generation.sequences_scores.float()`，将候选和分数原顺序保存，作者指标用 full SID 命中；FP32 保存转换不能推断生成过程用 FP32。研究 `run/runner/shuffle_grid_protocol.py` 对 seed、dataset、实际用户 ID、可见物品位置和模式做 SHA-256 选择，包含恒等项。此实现的原 `shuffle_3` 是前三码，保持主表参考中的原命名与协议身份。完整 Top-20 没有逐步 logits／完整 beam 祖先链，诊断范围限于已保存字段。GitHub Release API 返回预测 ZIP 33,660,868 B，SHA-256 `42d3de7aebb79eebcd8c606b2e0c5460633e61b7bcac44d670a8ffba4f4bd090`，加 metadata 与四个 adapter 分片均处于上传状态且 digest 对应固定 manifest。 [main 原 vendor 树](https://github.com/woobowen/recommend/tree/3632b0524ebf6ac09b87b53945025bf4334aaff1/Baseline%20Results/Beauty%20LETTER%20Llama/vendor/LETTER/LETTER-LC-Rec) · [资产 Release](https://github.com/woobowen/recommend/releases/tag/beauty-letter-llama-seqrec-20261126)

固定基座来自训练原 `assets_provenance.json`，为 `huggyllama/llama-7b@4782ad278652c7c71b72204d462d6d01eaaf7549`。本轮用无需身份验证的 Hugging Face API 读到该 revision 为公开、gated=false、两段 safetensors 的字节和 LFS SHA-256 均与历史匹配；实际取得该 revision 的 594 B config 并算 SHA-256 `e4c3dea29aefc16c0e63825f9ae097dbf5cb5d7c320843a84257e11be3b452c8`，旧回执同值，`tie_word_embeddings=false`、base vocab 32,000。选中 checkpoint 的 `added_tokens.json` 有 965 个唯一 SID token，ID 32,000–32,964，特殊 token 表保留 pad=<unk>、BOS=<s>、EOS=</s>。adapter 配置的 revision 字段为空，外部基座绑定依训练 provenance。既有四分片合并回执的完整 adapter 为 3,320,607,144 字节、SHA 与正式结果相同。本轮读取了分片摘要及恢复入口，模型兼容性和新训练需在目标环境定向验证。发布件明确省略 optimizer/RNG，缺精确 8212 步历史续训所需状态。固定初始基座、代码和 seed 可作为按配置新跑的材料，历史原初始 LoRA／新增 embedding 状态属另需证据的事项。 [原基座 provenance](https://github.com/woobowen/recommend/blob/3632b0524ebf6ac09b87b53945025bf4334aaff1/Baseline%20Results/Beauty%20LETTER%20Llama/run/Beauty/training/assets_provenance.json) · [固定 Hugging Face revision](https://huggingface.co/api/models/huggyllama/llama-7b/revision/4782ad278652c7c71b72204d462d6d01eaaf7549) · [四种恢复材料的原说明](https://github.com/woobowen/recommend/blob/3632b0524ebf6ac09b87b53945025bf4334aaff1/Baseline%20Results/Beauty%20LETTER%20Llama/reproduction.md)

本轮直接解析固定 `index/inter/item` JSON，核 item key 同轴、所有交互引用有效、每 item 四码，并据实际切分重新计数。Beauty LETTER 12,101 items、12,088 唯一完整 SID、11 组共 24 件碰撞项、22,363 测试用户中 46 目标歧义、198,502 交互、131,413 个 SeqRec 训练样本；这些值和 main 正式配置／评价对应。固定 LETTER Instruments 9,922 items、9,897 唯一完整 SID、23 组共 48 件碰撞项、24,772 个测试用户中 122 目标歧义、206,153 交互、131,837 个按同切分的 SeqRec 训练样本。该核查可证明内部键到 SID 和用户序列的位置对应，外部 ASIN 和上游量化器的历史身份须依据各自原件。GRID 原 Instruments 27,530 的分母与 LETTER Instruments 24,772 不直接合并作逐用户配对。 [Beauty 固定输入](https://github.com/woobowen/recommend/tree/3632b0524ebf6ac09b87b53945025bf4334aaff1/Baseline%20Results/Beauty%20LETTER%20Llama/vendor/LETTER/data/Beauty) · [Instruments 固定输入](https://github.com/woobowen/recommend/tree/47eb914f3e03cb727cb8d88a3a648faaa5eb7254/lc_rec/letter/vendor/LETTER/data/Instruments)

五 seed 的 40 个 `full_test_reference*.pt` 按已发布 CPU 核查原回执各是固定 100 用户、每用户 10×4 SID 与 10 个分数；本轮读取该回执，无新增大文件检查。小型 TIGER 原测试保存正式汇总且保留碰撞目标口径，Beauty 46、Instruments 122；历史全测试逐候选未保存。原 GRID architecture 成组 stage JSON 的测试分母与 native 指标可核对，现存记录的约束仅支持已发布汇总和有限样本。 [五 seed 原解析回执](https://github.com/woobowen/recommend/blob/a614d9f13871a90c7f4629bf1bf1f7cecfecdee2/5seed%20Results/delivery/historical_search_closeout.json) · [小型 TIGER 原运行](https://github.com/woobowen/recommend/tree/a614d9f13871a90c7f4629bf1bf1f7cecfecdee2/LETTER%20SID%20%2B%20TIGER/runs) · [架构正式记录](https://github.com/woobowen/recommend/tree/931a3173037f28b13e4b4be8ff009002b1b31b80/Baseline%20Results/GRID%20SID%20Order)

核查脚本语法和完整固定材料检查均通过。原始运行和发布文件均只读。验证中把 main 普通 ED 的 singleton 数组与 GRID control 的指标映射按保存格式拆包装后精确比较，终态数值及内容均未改动。

### 总报告非作者审读

复核 `README.md` 草稿 SHA-256 `584c8b4acd554ade7783913eaa173eee2f4fe23c2bcdf0fde4a14c770cd5a28d` 以及 `capabilities.tsv`、`server-check.json`、`saved-grid-check.json`。总计 26／100、各家族子计数、main 参考 1／3 和六个 seed 42 模型的 14 项缺口与直接核查结果相符。服务器回执中两份权重、独立 SID SHA、真实字节及权限与正文对应，两个测试分片同 SHA 且匹配公开 LETTER TIGER 成员清单。四个其他 checkpoint 的公开资产取得入口匹配已核 GitHub Release 元数据。未以我方 SSH 权限代替学弟权限验证。

为纠正两处草稿表述，已向主控反馈：

- 5700 的三份逐用户文件跨条件各有自己的不同 SHA-256，应写为各自解压后的 SHA-256 与既有原件记录一致。
- A0 的公开 Git 入口提供清单与复算记录；本轮读到五条件的既有投影和原预测服务器路径。B 的公开 2026-12-03 审核 ZIP 末端目录含五份原始 `predictions.rank0.jsonl`。逐项区分 A0 私有／已交付用户包和 B 公开 ZIP，避免把两者都标作已实查公开 Release。2026-12-08 学弟发布的另一路 LETTER Instruments 附件按其自己的运行身份使用。 [A0 原输出入口](https://github.com/woobowen/recommend/blob/47eb914f3e03cb727cb8d88a3a648faaa5eb7254/lc_rec/shuffle/results/v2-a0-instruments/final-20261121/README.md) · [B 全量原候选审核包](https://github.com/woobowen/recommend/releases/tag/letter-instruments-llama-b-final-results-review-20261203)
