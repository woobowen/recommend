# 非作者独立审核（2026-12-04 完成；正式准备 PARTIAL）

审核者：本次实际子代理 `/root/independent_review`。本文件只记录本次亲自阅读、编写与执行的工作；起点旧证据不冒充本次 GPU 验证。生产实现、Git 和服务器作业均由主控负责。我只在独立 nonauthor 目录写入审核工具。

## 本次初始读取

首先执行 `ls -la` 检查 `/home/addaswsw/recommend-worktrees/shuffle-v2`，并显式读取 `/home/addaswsw/recommend` 的 AGENTS、PROJECT_RULES 与 REMOTE_EXECUTION 相关规则。起点为 `16309abf4e76ac8949f2e8555072f01a89e4e722`，当时工作区干净。直接读取 ED model/data/state/train/generate/config、旧诊断原始数字、旧 nonauthor 程序与结论，以及正式 launcher/pipeline/预算程序。

静态核对：source 独立双向编码；decoder 从 BOS 和四 SID 前缀预测四 SID+EOS；causal mask 使用显式 keys<=query，position 从真实缓存长度开始；cross memory 逐 token、源 padding 被屏蔽；参数共享并未共享 source/target 激活。未从静态代码发现 beam parent、mask 或位置的明确根因；不能据此排除数值路径问题。全 embedding/head 训练承接原 Beauty A′/B 配置，并非本次新加 cross 参数。

## 独立发现的验证聚合缺陷

起点 `Data.valid_batches` 在最后 6 条真实验证行后补索引 0、1；`validate` 对 8 行平均 CE 乘 count=6，再除完整 44726。计数虽对，最后 6 行平均混入补齐两行。这不能证明真实 44726 行 mean CE。已向主控报告：建议保留 8 行 shape，按每行目标 CE 聚合仅前 count 行，并明确记录对正式选模的影响。旧短训每次 32 行无需补齐，此缺陷不改变旧短训已保存 selection 的实际值；修复后仍需最终路径验证。

## 本次实际独立 CPU 复算

本地 `/usr/bin/python3` 没有 torch 或 Transformers，已有 numpy；没有安装包。已编写纯 stdlib `metrics_recompute.py`，读取旧审核材料中的真实失败作业全部 4 个 committed chunks、12 用户×5 条件、1200 候选和 960 逐用户指标。与独立公式、SHA 固定的 Beauty evaluator 和作者 CCE 原件核对最大差 `5.551115123125783e-17`。原真实预测全为未命中，1140 候选目录外、5 行 target collision、无重复候选。额外实际执行 2000 合成样例：861 hit、1139 miss、1997 存在重复、1989 存在目录外、1604 target collision，hit@1/5/10/20 分支各 62/266/494/861，均与官方/冻结程序一致。原始结果保存在 `old-committed-metrics.json`。这只证明旧 committed 行和指标计算，原作业仍 FAILED、无 final。

## 已编写的只读数值与 beam 审核工具

- `layer_divergence.py`：真实20条旧候选固定前缀，固定 encoder memory 与 projected cross K/V，比较 full len5 与逐步 cache；逐层记录 norm/QKV/attention/MLP/residual/cross/head 输入输出，捕获实际 RoPE 前后 Q/K、位置、mask、cache K/V；保留首分叉最小 witness。针对第一层七个投影及相同输入但不同输出的投影，使用独立 FP32 F.linear+LoRA 重放。参考明确为“当前 BF16 数值 base 权重上转 FP32 + 保存的 FP32 LoRA”，不是原 checkpoint 的更高精度重载。
- 首次 GPU 调用因审核 hook 未处理 kwargs 导致 inputs[0] IndexError；这是审核工具失败，不是模型结论。原文件保留为 `layer_divergence.hook-r0.py`，旧 SHA 为 `ed193bd74cf03b9f2db0b925e16507d656e05aad5609878202338abd5c3a6666`。修复为 with_kwargs=True，并加入 RoPE/cache witness；修后 SHA 为 `b23b9e8d8277e706857acf04feb4a1f38a04d091627e09faf78b4c0e24118c4d`，本地语法验证通过。GPU 部署与提交由主控完成，最终结果尚待我直接复核。
- `beam_same_logits.py`：捕获生产五步完整词表 logits/logp，使用安装版 HF4.31 BeamSearchScorer 在同一 logits 上独立重放20-beam剪枝/EOS/父beam/排序/长度归一；另 FP64 logsoftmax 核对全词表分母，并保存 top40、20/21 剪枝边界与 raw logits。该程序语法通过，尚未收到最终真实7B执行结果；不将它的存在当 PASS。

## 初始阶段结论（历史状态，最终结论见文末）

`NONAUTHOR_REVIEW: IN_PROGRESS`。旧资料显示严格重载、训练及恢复有明确已通过范围，原数值/cache分歧及 final 失败仍未解决。本轮最终生产快照、新真实7B闭环、正式预算、发布与 ZIP 尚未在本审核中验收；必须等最终证据后更新本记录。

## 首次逐层原始结果及参考工具修复

直接读取主控回收的本次真实 `observations/trace-0.json`：79-token 样本的 embedding 和首层 input norm 在 full/cached 两条固定前缀路径精确相同。首分叉为 `layer.0.self.q_proj`，相同输入输出最大差 0.015625，早于 RoPE 与 attention；K/V 也在同一输入下分叉。该 Q 投影独立 FP32 重放的形状差仅 `1.5497207641601562e-6`。32 层后全词表 logprob 差 2.2729541493、所选 token 差 0.2260012114、归一序列分差 0.0588242551。我的纯 stdlib 回读额外逐一验证全部32层 decoder 位置及 incremental mask：位置0–4按缓存步增长，当前单 query 所有已有 key 可见，输出在 `trace-0-readback.json`。这证明首差异来自投影执行路径并被后续层放大，不能反向认定 RoPE 或非方阵 causal mask 是起因。未进一步声称已定位 cuBLAS 内部的某个 kernel。

我编写的 native FP32 参考首版末行误用了 `model.lm_head`（model 实为 LlamaModel）。CPU-r1 暴露接口错误；正确接口为 `base.backbone.lm_head`。旧脚本保留 `reference_native_fp32.head-r1.py`（SHA `c535d5c770b30b5f5359537071627beeb7b6368428196c368ab9945bc19b99ff`），修后 SHA `c6054701cc91f2f0cc918fbd6b7e25fffd5fbebfe73c5ff0fa001f277358bc60`。该失败是审核工具错误，不能当模型通过或模型失败。随后对照保存的安装版本 HF4.31、PEFT0.5 源码核对其余签名和属性。

本次我通过 Windows SSH 亲自只读回读服务器 `letter-beauty-v2-ed-repair-cpu-r2` 的 status、work.log 和 native beam 原文，保存在 `cpu-r2-*`。实际 SUCCEEDED、exit 0、cleanup verified、worker_may_be_live false。合成 CPU native-reference logits 差0，cached/full 最大差 `1.9371509552001953e-7`；两用户×20 beam 五步 HF scorer重放的有序候选及分数精确相同。这是低维 CPU 技术验证，未替代真实7B。

生产候选 `37f687b59d303cafcd4ab168b9f282f743ae0f26` 的静态审阅未见方法、层位、共享、数据或评分协议变化：保留 BF16 数值 base，推理 decoder 采用逐矩阵临时 FP32 计算，source按每条有效token独立编码；训练仍int8/BF16。数值模块新增单/混批、左/右 memory padding 对照。新增 tail 验证诊断现 eval 并恢复 RNG，避免审计本身消耗训练 dropout 随机流。

主控报告 calibration-r2 的 FP32 cached/full 全词表 logprob 最大差约0.000485，大于预先声明的0.000244140625预算；所选 token 与序列分误差分别约7.68e-5、2.13e-5。此处尚待我读取完整GPU原件，记录为报告而非亲自复算。已建议先收齐独立native reference，禁止直接放宽容差；若选择固定5位置 no-selfcache 路径，必须验证未来padding负控、同一full5 teacher分数与资源，并明确旧 self-cache 退役。

## R2 失败与 R3 冻结候选的直接复核

后来亲自 SSH 回读 `precision-r2-direct-readback.json`，补齐此前“主控报告”的范围。两例 FP32 self-cache/full-prefix 全词表 logprob 最大误差分别 `0.000485000048`、`0.000758181996`，均超过冻结预算；native HF FP32 对照 full5 分别 `0.000184234836`、`0.000149349329`，在预算内。未来目标 slot 改为0时，已存在前缀输出精确不变。该证据支持固定5个物理目标位置，不能支持“修好了 self-cache”。

最终执行源码冻结为 `d372569b26a377db598d5e6cdc9b57b195e1ca71`。直接复读的源码及哈希见 `final-source-review-scope.json`。`FixedPrefixInference` 显式拒绝 `past` 或 `cache=True`，生产只复用 encoder memory 与 projected cross K/V。训练仍使用原 int8/BF16 路径；推荐生成采用每条有效 source 独立 BF16 编码、20 lanes、5个物理目标位置、FP32 decoder、HF4.31显式 self-attention 公式和 cross MATH。RoPE、32层共享基座/LoRA、cross层位与宽度不变。该 FP32 参考针对当前 BF16 数值权重上转后的模型，不是重新加载原件更高精度权重。非生产 `StableInference` self-cache 功能留作诊断，未验收且不得用于正式生成。

本审核发现最终 scorer 的一项验收器缺陷并提供反例：CUDA Tensor/CPU scalar 的 `/5` 在 PyTorch2.6 中使用 FP32 reciprocal multiplication；HF4.31先 `.item()` 得到 Python float，再除5并写回 FP32，可能相差1 ULP。负数 `-10.014598846435547` 的两结果分别 `-2.002919912338257`、`-2.0029196739196777`。原错误 `assert max_score_error == 0` 的失败及原脚本保留。修正仅限我编写的独立 scorer：改为精确验证未归一化的 top40 sums/indices、parents、final IDs，再分别精确验证各实现的舍入公式，不改生产评分、不增加容差。官方 PyTorch2.6 `BinaryDivTrueKernel.cu` 原文及哈希、stdlib反例保存在本目录。CPU分支使用实际 CPU 除法语义；亲自使用已安装 letter解释器、`CUDA_VISIBLE_DEVICES=` 执行 `cpu_rounding_probe.py` 与最终CPU fixture，均PASS，无GPU上下文、无依赖安装。

直接回读最终 calibration-r3-audit 的全部 `summary.json`，保存为 `calibration-r3-summary-direct-readback.json`：2个用户（0/8，原79/159样本）×5条件共10例，native HF FP32全词表 logprob 最大差 `7.957529374280625e-05`，低于未调整预算 `0.000244140625`。memory单条/混批/左/右padding与decoder相应6种形状检查差0；future target、source padding、other user负控0，合法历史作用大于0。没有使用推荐命中指标选择方案。

我另外编写并亲自 CPU-only 执行 `replay_saved_beam.py`，读取这10例实际 GPU 捕获的五步全词表 logits/logp 以及 production top40 tensor，重新执行 HF4.31 scorer。`calibration-r3-cpu-beam-replay.json` 记录10 fixtures/200有序候选 PASS：所有有限top40 scores/IDs、20-beam parents、EOS、累积sum、最终有序IDs精确；生产CUDA与HF/Python归一分值分别符合各自精确舍入规则。FP64完整词表 logsoftmax 与捕获的FP32评分最大差 `3.2247741614810366e-06`。这验证同一 logits 的普通beam20剪枝，不要求它等于全树穷举top20。

## 参数与正式门禁的独立审阅

直接读取最终 train1 `effective.json`，以每个登记tensor的shape重新求积：ED共有759个唯一登记tensor、6,799,880,192参数；470个可训练tensor、323,608,576参数。其中 cross 33,570,816，LoRA 19,988,480，完整 embedding/head 各135,024,640。不能把embedding/head列入新增cross。

为避免使用 Instruments 词表或混淆 wrapper 冗余，我亲自读取 Beauty B 真实741-tensor inventory（SHA `ba6e7e604c74e2b7994e26c57e99e0efbe63da287fb43364add4997feef5820c`，bidirectional，run commit `b9dfa8f8adad6ee89c15bda9d978c5465ac7e772`）：登记唯一参数7,036,358,656，可训练290,037,760。该PEFT modules_to_save实现还登记270,049,280个冻结 original embedding/head 副本；实际活动路径参数为6,766,309,376。因此ED活动路径增加正好33,570,816，而登记物理参数减少236,478,464来自去掉不用的wrapper副本，不能把这个差误称模型研究规模减少。原始来源与独立求和见 `final-parameter-independent-count.json`。

`formal_gate.py` 由真实代理 `/root/delivery_audit` 编写、主控整合进 launch/pipeline；我未参与该模块编写，只读审查并运行 stdlib隔离fixture，见 `gate-readonly-fixture.stdout`：缺少网页审核、formal授权False、源码manifest不匹配、审核证据被改等分支均拒绝；仅一致的明确标为合成的fixture通过。没有生成实际批准或正式提交。门禁区分 implementation readiness、网页二审与用户正式授权；本次工程修复不需要伪造网页PASS。

## 最终链路完成前的范围声明（历史状态，已由文末结果更新）

当前尚未给出最终 NONAUTHOR_REVIEW 总体PASS。须在最终真实新短训状态上读取 train1/train2/selected manifest、五条件原始final、heldout和runner终态，并独立复算；上面的 calibration 不替代它们。预定核对范围为40个训练microbatches、2次32行验证、5个更新，cursor20的4个pending microbatch checkpoint；加载瞬间全部470 trainable/grad、optimizer所有state、scheduler及RNG精确验证，连续轨迹仅cursor21–24的24个probe tensors，不能表述为全模型全轨迹逐bit验证。最终父进程结果到达后另行补充本节。

## 最终真实结果的独立复核（当前结论）

本次审阅现已完成，执行源码仍为 `d372569b26a377db598d5e6cdc9b57b195e1ca71`。我未编写生产 `model.py/train.py/generate.py/inference.py` 或 formal gate；我编写了数值 trace/native reference/scorer 和独立离线复算工具。故对生产实现和 gate 是真实非作者审阅，对自己编写的参考工具属于作者验证；另由主控及其他实际代理交叉复读这些工具。不能把所有工具都宣称为互不相关的第三方原件。

我通过 Windows SSH 直接读取服务器最终原件，并保存到 `final-direct-readback/`，没有等待或依赖主控整理的 audit-view。`final_training_review.py` 对原始 JSON events、有效配置与470-tensor metadata 复算 PASS。40个唯一microbatches、2×32验证、5updates；train1还实际多执行cursor21–24作连续control，所以两个过程总共44次microbatch前后向，另有loss/tail/checkpoint-parity诊断。289个冻结tensor前后hash全部相同，470 trainable全部hash发生变化；cross/LoRA/完整embedding/head参与实际更新。24个critical tensors的checkpoint on/off梯度本次精确，loss精确。新进程cursor20读到470 trainable、470 pending gradients、470 optimizer entries，按所审源码对全部optimizer/scheduler/RNG递归精确断言通过；cursor21–24的rows/templates/loss与24个probe tensor逐项精确。

恢复证据的明确限制：cursor20完整optimizer/pending checkpoint按照原协议被cursor40原子覆盖，没有另存其原件或完整文件SHA。已发生的全量加载瞬间检查与续跑原始log保留；审核包无法离线再打开同一个cursor20 optimizer原件。本审核没有把这个范围描述为离线重开全checkpoint或全模型全轨迹验证。该限制不否定已发生的实际新进程恢复，也不要求为凑重复测试重新训练。

最终选择epoch2，32行Normal验证loss `7.862276911735535`；完整selected payload为1,294,594,758字节，SHA-256 `c15daca3346ef191820c0e8b25def019d96e006781658cbda063768c857b3ca3`。独立读取 `selected-state/selected-tensors.json`，全部470个name/shape/dtype与有效配置一致，并且全部470个tensor SHA与两个真实生成进程严格加载的SHA字典精确一致。结果 `final-selected-state-independent-review.json`。这是完整身份联接；没有额外加载另一套7B或假称我亲自重新反序列化了原checkpoint20。

真实生成已经发布 `generation/final`，两个实际生成进程的 `resumed_after_chunks` 为0、1，之后完成4个存储chunks。GPU主循环仍单用户×20beams。`metrics_recompute.py` 实际读取全部12用户×5条件的60原始行、1200候选及960指标，检查输入/用户归属/mask/position、SID逐位置合法性、EOS、排序、target item/SID、relevance、raw字符串与token ID，以及作者CCE/冻结Beauty evaluator/独立公式三方计算。最大差 `5.551115123125783e-17`。本次1200候选全目录外、0命中；未过滤候选或换更容易命中的用户。另2000固定fixture已覆盖hit/miss、排名、碰撞、重复和目录外，避免全零相同冒充指标分支验证。见 `final-metrics-independent-review.json`。短训结果不支持任何正式推荐效果结论。

`final_candidate_teacher_review.py` 将实际79/159-token用户0、8的最终40个Normal候选与同状态GPU recorded fixed-prefix teacher逐token分数一一联接。以全词表FP64 logsoftmax的五token和除5独立重算，实际published beam score最大绝对差 `3.398530443732284e-7`；包括EOS且无生成温度。最终状态这两原失败样本的native FP32全词表logprob最大差分别 `1.5479521518813044e-5`、`2.4714262121250385e-5`，不是旧BF16/cache路径的候选重命名。详见逐候选、逐token原始数字 `final-candidate-teacher-independent-review.json`。

最终独立保留集8用户×5条件40例均完成，用户为事先冻结的123、2345、6789、9012、12001、15003、19007、22001。40例各20固定SID序列共800序列，native HF FP32全词表logprob最大差 `0.00013080387700981078`，所选token最大差 `1.8001323519811763e-5`，归一分数最大差 `3.306853662010667e-6`；全部低于未改的 `0.000244140625` 工程预算。该预算以FP32误差数量级预先声明，并经calibration与heldout验证，仍不是严格非线性全模型上界。保留集source长度79/89/94/114；原79/159边界另外由最终实际候选/teacher和calibration覆盖，12用户生成还包含84/104/139等长度。

保留集future-slot负控、同形状重复、encoder单条/混批/左右padding、canonical decoder相应形状差全部0。固定batch/position/mask，仅改变另一个用户内容的泄漏负控0；合法历史干预改变encoder早期状态1.5和早期decoder0.0517363548，说明source有效且双向。实际预投影cross K/V的混批/左右padding存在形状数值差：用户123最大 `0.00011532203317443646`，2345最大 `2.8330593451642017e-5`，均在冻结预算内，左右placement一致。没有把它误报成跨用户内容泄漏，也不声称不同形状逐bit相同；正式支持仍固定单source。

我在真实已安装letter解释器里再次亲自执行 `CUDA_VISIBLE_DEVICES=` 的 `replay_saved_beam.py`，对最终保留集全部10个native fixtures（前2用户×5条件）重新读取实际GPU logits/logp和production-top40并CPU复算。200有序候选、每步top40累积分数、父beam、EOS、最终排序精确，最终CUDA/HF各自舍入公式精确；FP64完整词表softmax评分差最大 `3.1734991665643975e-6`。原始stdout/stderr和输出在 `final-heldout-cpu-beam-replay.*`，汇总在 `final-numerical-independent-review.json`。全部40例有forward native reference，不将10个beam fixtures抽查表述为40例全搜索重放。

最后亲自调用原runner只读query，结果保存 `final-runner-query-direct.json`：job `letter-beauty-v2-ed-repair-final-r3` 为SUCCEEDED、exit0、cleanup_verified=true，worker/supervisor/workgroup/worker_may_be_live全部false。`preflight-complete.json` 的7个phase全部exit0，最终执行已正常结束、final发布成立。没有服务器GPU任务由本次审核继续运行；没有启动正式训练或全量生成。

## 用户三个重点的最终独立回答

1. **原资产/改动范围：PASS（所述证据范围）。** runtime绑定LLaMA revision `4782ad278652c7c71b72204d462d6d01eaaf7549`、Beauty LETTER词表32965/新SID token965与固定资产。大权重沿用历史验证SHA，本次guard重核path/size/mtime；小配置/tokenizer重新核hash，不宣称本次重读全13GB计算全新SHA。磁盘原件未由修复代码写入。新增研究结构仍是已确认4处512宽cross、共享32层基座和LoRA；其余为source/target分离、可见性/监督、保存加载和生成计算适配。本轮最终改变推理算术路径与退役self-cache，没有隐藏改成causal encoder、池化、移除RoPE或更换SID/任务。
2. **训练与生成同时真实ED：PASS。** source只进入独立fully-visible encoder memory，decoder只见BOS/目标前缀并以causal self-attention+逐token cross预测四SID+EOS；训练单次正确shift、温度0.8/全词表分母，生成无新增温度。固定5个物理位置的未来slot是受causal mask隔离的计算规范化，独立负控与实际teacher/beam核对已验证该点。不能将退役self-cache称为已修复。
3. **参数/显存/磁盘与时间：参数和容量PASS，现有正式硬限适配PARTIAL。** ED总6,799,880,192、唯一登记759tensors；可训练323,608,576/470tensors；新增cross33,570,816。Beauty实际B活动逻辑6,766,309,376/可训练290,037,760；物理登记7,036,358,656还包括270,049,280冻结wrapper副本。训练peak allocated16,417,971,200/reserved17,618,173,952字节；生成peak allocated15,241,574,400/reserved15,774,777,344字节。AdamW两组FP32矩状态主体2,588,868,608字节，另step标量与序列化元数据；训练参数和待累积梯度各1,294,434,304字节。正式所需空闲磁盘估计27,917,287,424字节，低于既有30GiB门槛。

我独立重新从原始训练/生成logs、全部预测timings、CPU全数据长度分布、metrics和既有bootstrap fixture计算 `resource_independent_review.py`，所有均值、逐phase p90、逐length最大值、25%余量、磁盘及输入hash均与作者报告一致。均值train38.3165h、四次validation4.3261h、五条件generation32.9147h，加载/保存/生成额外约0.1892h，总GPU75.7466h（旧74.88h约+1.157%），CPU估计约88.94s。以上是小窗外推，未跑全量正式任务，不是时间保证。

**唯一当前正式准备阻塞是硬限：** 沿用原已声明p90/max桶+25%保守法，建议train213579s=59.3275h，超过runner59h1179s，也超过pipeline58h；generation170585s=47.3847h，加已有两个600s CPU阶段共47.7181h，超过evaluation runner47h2585s，也超过pipeline generation46h。`final-resource-independent-review.json` 为 `arithmetic: PASS / status: PARTIAL`。不能因均值只增1.16%或全链成功就忽略已声明限额。没有降低25%余量或改原59/47h来制造READY。下一步二审需要决定是否将stage/job限额适配到新证据（例如保留1h阶段缓冲则61/49h runner；具体以后续明确批准为准），而后再考虑正式启动授权。

## 最终验收结论与范围

| 审阅事项 | 结论 |
|---|---|
| 原预训练资产与已授权ED结构范围 | PASS，身份核查方法如上 |
| 训练/生成真实ED及数据、目标、可见性 | PASS，静态全路径+所述真实负控 |
| trainable/frozen、梯度、优化器唯一覆盖 | PASS，全部登记身份与明确24-tensor parity范围 |
| 新进程严格恢复 | PASS，实际全量加载瞬间；21–24续跑24probes；cursor20原件已覆盖限制明确 |
| 数值native reference与beam | PASS，40forward cases、10最终beam fixtures、40真实候选teacher核对 |
| 正式生成路径 | PASS，固定单用户20beam/5位置/FP32decoder，self-cache拒绝 |
| 旧self-cache与任意batch形状普适声明 | RETIRED/UNVERIFIED，不允许正式使用或继续作通过声明 |
| 最终真实7B五条件闭环与指标 | PASS，原作业SUCCEEDED+final+全部原始行复算 |
| 参数/显存/磁盘容量 | PASS，小窗外推限制如上 |
| 正式时间硬限及整体准备 | PARTIAL，明确保守包络超过原限额 |
| 正式门禁 | PASS，非作者只读审阅+隔离fixture；网页二审/正式授权仍PENDING |
| GitHub发布/ZIP最终下载验证 | 由主控及delivery审阅者后续完成，不在本非作者源码/计算结论中预填PASS |

`NONAUTHOR_REVIEW: COMPLETED_WITH_FINDINGS`；对已述最终实现与技术预跑范围判PASS；`PRE_FORMAL_READY: PARTIAL` 仅资源限额待决定。最终不能交付 `PRE_FORMAL_READY_PENDING_WEB_REVIEW` 成功状态。`FORMAL_RUN_STARTED: NO`；`WEB_SECOND_REVIEW: PENDING`；本次final runner计算已结束。没有新增系统/语言包或环境配置。
