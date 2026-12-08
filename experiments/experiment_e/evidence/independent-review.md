# 实验 E 独立审核

审核者为非作者子代理 `/root/native_review`。我未编写两条路线、改实验配置、启动 GPU 作业或发布 GitHub。下文记录我直接读取的固定源码、独立执行的 CPU 核对和实际读到的远端作业状态。2026-12-08，America/New_York。

## 冻结基线及实际输入

| 项目 | 独立复核 |
| --- | --- |
| GRID 原件 | 固定 Git `a614d9f13871a90c7f4629bf1bf1f7cecfecdee2` 的 `5seed Results/delivery/source_snapshots/34057c896494feb596c98236916014c02438298d34b91b06727f9c2b7c0beaca`。交付工作树 87 个冻结成员与 manifest 逐个 SHA 匹配。原生有效配置、输入清单、来源清单及 stage result 与固定 Git 对象逐字节相同。 |
| GRID B0 身份 | 官方资产清单中的成员 `beauty/shuffle/seed_42/checkpoint_epoch=000_step=006500.ckpt` 为 159,331,630 B，SHA-256 `177e56c9cb45cf7cbd6afa98ad3db7c64a99ac9505cd002fad4d68a57879478c`。原 `/home/jcy` 路径在 new-server 的我方连接中未取得。公开 ZIP HEAD 本轮返回 200，长度 1,323,991,237 B，支持 Range。身份与可下载性待结合当前严格加载记录判定。 |
| GRID 原生协议 | 普通 T5 ED，4+4 层、宽 128、6 个头、4 个各 256 维的独立 SID 预测头，encoder 与 decoder 输入共享 SID embedding，带 BOS/SEP。原训练为四位各自 CE 求和，无 EOS。原生成宽 10，四位 softmax 概率连乘，`should_check_prefix=False`。S3a/S4 使用 seed 2026 的原 `ProtocolMixin`，S2/S3b 使用归档 suffix SHA-256 字串规则，固定槽位分别为头两位和第一位。四种条件沿级别绑定后的 embedding 在原历史物品内 gather。 |
| LLaMA 原件 | A0 实际训练及 base evaluator 为 `4c6a83d9ba42dc2fe737792759e410ef1874da76`，V2 基础变换为 `e2f54ebd2d7709821de1071693f91644f5ed9a30`，审查入口 `47eb914f3e03cb727cb8d88a3a648faaa5eb7254`。工作树的原模型、collator、数据、prompt、评价、兼容、FA2、V1/V2 core 和 CCE 共 11 个复制文件逐字节匹配固定来源。|
| LLaMA 输入身份 | 用现有 Windows OpenSSH 和既有 LETTER 解释器，直接读取真实 A0 vendor 的 Instruments index/inter/item，SHA-256 分别为 `33c87e28c52ae367985bdf494cb49d676d181e13a39497b4ad035f46111546dd`、`0a11d47791d90483005da93c36d826679e20e4592d1d2b86518d5f56f218e743`、`1d9938e576a8d964e6b977a2b63aa56402840a788eaa6685f26f0d910a7133f2`，均等于固定 V2 记录。读取实际训练集得到 131,837 prefixes。服务器 stat 看到实际 A0 adapter 579,461,138 B。 |
| LLaMA 参数与损失 | 原训练入口断言恰有 450 个可训练张量、289,652,736 个元素，含 448 个 LoRA A/B 和独立的完整 `embed_tokens`、`lm_head`。原主干 Int8，BF16 计算。原 NTP 为 shift 后全 32,918 词表的 FP32 `CE(logits/0.8)`，mask 掉 prompt 与 padding，保留四码和 EOS 五个监督位置。|

## 独立 CPU 实测

- **E 目标。** 将实际 `objective.py`（SHA-256 `6e7e4391049ab2a029e75fafe79c8826faf9341dc88c35d7aa9f9cb4eb33ae22`）和独立手算 fixture 以 stdin 交给 new-server 的 `/data/bwwu/envs/letter-20261110/bin/python -B -`，显式设置空 `CUDA_VISIBLE_DEVICES`。混合组 `[gold, miss, duplicate miss, invalid]` 的 reward 为 `[1,0,0,0]`、advantage 为 `[.75,-.25,-.25,-.25]`。全零和全一组的优势全零。四槽的 ratio 全为 1，actor 标量为 -0.0，autograd 与 `-A_i (one_hot(z_i) - p_i)` 相符，四槽范数均为 0.7071068286895752。保持被选 token 概率固定、只改 reference 其余动作概率，实测完整 KL 为 0.09589400887489319，手算为 0.09589402415059362。相同分布的 KL 梯度最高舍入残差为 1.9868213740892315e-08，按 1e-7 容差复核通过。
- **GRID 窗口。** 以 stdin 在 GRID 既有解释器运行实际 `native_windows`，与从冻结 collator 直接枚举的 end/start 循环逐项比对。75 个固定种子的随机源批和一个不触发 cap 的批次通过。覆盖 128 次有放回索引抽签后原实现的成员去重、标签位置、顺序、120 SID token 截断和最多 29 件可见历史。此去重属于原训练窗口 cap，与 E 候选有放回且保留重复是两件事。
- **LLaMA prompt。** 在实际冻结数据上取长度 1 和 20 的真实训练窗口，对 17 个原 SeqRec 模板各核 34 组。E 的 prompt 与完整 gold 文本构造逐字等于原 `_get_text_data`，原 collator 产生相同 BOS+prompt+四码+EOS 和 `[-100]*prompt_len + 四码 + EOS`。1 件窗口的 prompt 为 57–75 tokens，20 件为 152–170 tokens。环境实读 Torch 2.6.0、Transformers 4.31.0、PEFT 0.5.0、accelerate 0.21.0、bitsandbytes 0.45.5、FlashAttention 2.7.4.post1、FastChat 0.2.31。
- 三个 CPU fixture 各验证其所列路径，真实奖励频率、GPU actor 梯度和推荐指标须以保存的实际执行记录核查。

## 直接源码审查

- `train.py` 对同一输入收集完整 G 个候选后做中心化。当前策略计算沿各候选自身的 prefix。old、reward 和 advantage 无梯度。按真实候选出现次数及四个位置求和后除以 `batch * G * 4`。分块未提前执行 optimizer step。Gold NTP 单独调用，GRID 按行、LLaMA 按有效监督 token 归约。
- GRID 候选前向重新编码只含历史的 SID。加载路径先校验输入再 strict load，冻结独立 B0。LLaMA E `_prefill` 仅读取 prompt。选中 token 属于各位置支持，位置大小 [150,256,256,256]，温度 1。每个候选后续位置使用自己的采样 token 和可微 KV。策略模式禁用 dropout，显式非重入 checkpoint 保留历史/前缀梯度。reference overlay 含完整 B0 的 LoRA、embedding/head，先在 no_grad 下处理全部分块，随后恢复当前权重才建可微图。最终应以原始 GPU 梯度与 B0 digest 确认。
- LLaMA 原始 evaluator 在 fresh 进程的 BF16 未量化主干上用 beam=20、return=20、max_new_tokens=10、early_stopping=True、原 `Response:` 定位和逐位允许集回调，第四位后 EOS。原 V2 固定 `do_sample=False`、`renormalize_logits=False`、length penalty 1、cache=True、BOS/EOS/PAD=1/2/0。直接 inspect new-server Transformers 4.31.0 的 `GenerationMixin.beam_search`，先对全词表 log_softmax，再调用 logits processors 筛位置，随后加累计 beam score。这与 E actor 在位置允许集内直接 log_softmax 的定义不同。V2 用 seed 42 和 canonical 用户行号，保留历史组内恒等排列的可能。评价保持重复/非法候选与原精确 SID 指标、CCE 项，分母按实际用户覆盖。
- **待修正的原生 dtype 偏差。** 同时核对原 V2 S2 与 S3a 的完整 450-tensor strict load 记录，结果均为 448 个 LoRA A/B 加载为 FP32，embedding/head 两个加载为 BF16。受查 `036e344fb5da74de20d646837b3d80567b7b58c6` 的 `llama_route.py:193` 在 inference 将 450 个全部转换为 BF16。这会改变原 PEFT LoRA 计算精度，并可能舍入 E 的更新。应恢复上述 dtype 分组，并在修正后回跑五条件验收。训练状态不受此 inference 分支影响。
- **并发证据要求。** `036e344f` 新增的同卡 paired launcher 确实为 GRID 与 LLaMA 使用两套已有解释器及独立输出目录。两个 `Popen` 紧邻仅证明上车安排。需将同卡 nvidia-smi PID 记录与每个 worker 完整 update 的时间窗对齐，至少确认每方完成更新时另一方同卡驻留，再由同配置单任务时间核竞争开销。若较快一方结束后另一方才更新，不能判为双向成立。

## 本轮远端原件回读

- `experiment-e-llama-probe-20261208-r0`，实际部署 `595f2b34e93a6f6f24b7ebb9c2405cc3814455a4`。独立直接读取服务器 `status.json` 和 `output/train-0.log`。2026-12-08 14:10:42 EST 状态 FAILED、退出码 1、已验清理。错误为 legacy `/data/bwwu/lc-rec/assets/data/Instruments/Instruments.index.json` 的 SHA 与原 A0 输入不符，发生于模型初始化之前。没有训练更新证据。
- `experiment-e-llama-probe-20261208-r1`，实际部署 `036e344fb5da74de20d646837b3d80567b7b58c6`。同一服务器日志显示已越过数据校验并完成两片 base shard 读取。读取时仍 RUNNING，此记录仅证明已进入模型加载路径。原作业目录均在 `/home/bwwu/grid-audits/sid-extensions-p0/jobs/`。


## 已落盘的真实证据补核

- **LLaMA r1 终态。** 在服务器上述作业目录直接回读原 `status.json`、`train-0/updates.jsonl`、`candidates.jsonl` 与 `stages.jsonl`。状态为 INTERRUPTED，退出码 -15。第一次更新完整执行，用 4 个真实训练输入（历史 6、3、1、20），80 候选，命中 0、混合组 0、全零组 4、非法 SID 6、重复 0。actor loss 和 probe grad 为 0。KL 标量为 0，未乘 beta 的 probe 梯度数值残差约 1.10e-8。gold NTP 1.5954278409481049、未乘系数的 gold probe 梯度范数 .135849、训练张量 450 个均有梯度、组合参数变化范数 .001808。optimizer state 第一次真实分配为 2,317,223,688 B。启用分支梯度诊断的完整更新耗时 88.966 s。第二次更新开始后保存另外三个全零候选组，未完成 optimizer step。该尝试的记录不含保存／重载或五条件输出。
- **GRID 固定权重 CPU 五条件。** 独立读取 `/data/bwwu/experiment-e-prep/grid-cpu-r1/output/report.json`（SHA-256 `c79b87ea7fd90fa1ca6b49ab0ed907cce3d4bad57569d485c282dc6d4d90289a`）及五个原始 JSONL。按保存的 FP32 little-endian bytes 逐分数核验、以保存的 native Top-k 索引复算每用户 Recall/NDCG@5/10，并独立按原 SHA-256 字串与排列序重算所有历史位置。五条件同一 8 人和同一原历史/目标轴，共 40 人次、400 个候选。五组该小样本均无 Top10 命中。报告的真实训练窗口 gold NTP 对照为历史 1 件 3.1044342517852783 和历史 29 件 7.129924297332764，两样本原式与逐槽重算完全相等。此为 CPU B0 固定权重验证。


## GRID 独立核验的 GPU 终态

`experiment-e-grid-probe-20261208-r2` 于 2026-12-08 14:17:46 EST 退出 0，runner 清理已核实。本地从原 `request.json` 的 124 个输入 SHA 逐一回读固定提交 `fc9394e92218fe38e2f912a1330dc2acd5369f4c`，均一致。另经 SSH 对服务器 release 的 `SOURCE.sha256` 实际执行全 124 文件校验。逐个按 runner manifest 校验已本地收集的原始文件大小与 SHA。服务器固定 SID Tensor 实测 SHA 为 `d41adcfb22a9a47d5e0424c068f4c74f33cc9fdbaf5db08540fbfa0e3d720e18`。仅在 CPU 读取它，使用其中 12,101 个唯一完整 SID 逐行复核训练的 target-item→SID、480 个候选的目录标签，以及五条件 400 个 beam 的目录标签。加载回执的 B0 哈希对应 6500，严格键 177 个。

| 实测项目 | 对原始文件的独立核查 |
| --- | --- |
| E 信号 | 三个 optimizer step，48 个训练输入，历史长度 1–29，完整 480 个独立有放回候选。逐个从原始候选和目录有效性重算奖励及组内优势，得到命中 4、至少一命中 3 组、混合 3 组、全零 45 组、全一 0 组、字典外组合 25 次、重复出现 35 次，均等于步级汇总。 |
| Actor、NTP 与 KL | 各步由原 `group_losses.jsonl` 复核三个分支求均值与步级一致。step 2 的一个混合组在 probe 张量上的 actor 梯度为舍入级 1.02e-8，step 3 的两个混合组给出同一原 trainable 张量的 actor 梯度范数 0.0066284593。原组合 backward 后三个步骤都实际更新，127 个 trainable 张量均接入梯度，Adam Tensor 状态 105,025,020 B。 |
| reference、保存及重载 | B0 初终 digest 同为 `44e0525b859c077fade0f8d6661cabe16b012019b587dba3ffc4381df5135353`，reference 0 个 trainable 或 grad 张量，始终 eval。fresh worker 重建 B0 后恢复 step 3，核验 127 个 trainable 参数和 381 个 optimizer Tensor 状态以及 CPU/CUDA/candidate RNG。Runner 为 `best.pt` 记载 157,755,627 B、SHA `372d653fc7d2ffa748e024eebb9558bdc5e55d0ef2ea6e6fb2fc27dfbe238242`。 |
| 五条件 | 实际评价入口加载 step 3 `best.pt`，固定 validation 的同一 8 个用户做五条件。按 SHA-256 原抽签键和固定槽位直接重放全部历史排列，原始 score 的 little-endian FP32 表示和排序索引逐项匹配。逐用户原生 Recall/NDCG@5/10 从原始候选与 Top-k 重算一致。此范围未观察到 Top10 命中，正式测试分母及真实推荐改善仍未测。 |
| GPU 及 I/O | 逐阶段看到了两个 B0 相关模型载入、生成、reference、actor forward、两种 backward、optimizer、validation、save、strict_reload 全部成功。训练进程最高 allocator 473,431,040 B allocated／532,676,608 B reserved（周期 validation），训练内 actor forward 峰值 377,848,320 B allocated，optimizer 344,610,304 B。首次更新 4.9652 s，后二次 4.2773/4.2879 s。nvidia-smi 采样固定为物理显卡 0 独进程，整卡峰值 1,034/24,564 MiB，另一张卡有外部进程驻留 17,900 MiB 共卡系统负载。 |

## LLaMA round 2 源码复核

`e69b1157cb1e5ae38d83278cf07738c8bc58b594` 的 evaluator 已恢复原 448 个 FP32 LoRA 加两个 BF16 embedding/head 的组合，带 fail-fast dtype 断言和有效配置回执。该提交在继续使用 Int8 主干时固定每个 continuation 的 batch width 为 1，同一行中逐前缀缓存 KV 与 logits。Siblings 的量化离群列不会共同定义候选概率。重复前缀张量由原始候选顺序重新拼出，损失与梯度保留出现次数。训练策略和固定 B0 都走同一实现。round 1 成功更新只作为早期工程和信号观察原件，正确候选独立性归 round 2 核验。

另在上述原生 tokenizer 和数据的 CPU fixture 对两个不同真实长度输入进行合批。64/159 token 的 native gold 输入正确右 pad，prompt/pad 标签均为 -100，四位 SID+EOS 保留。原生 beam TestCollator 左 pad，mask 仅屏蔽 padding，目标文本未进入输入。

### round 2 真实训练、参考模型与重载

对子作业 `experiment-e-llama-probe-20261208-r2` 直接读真实 raw 的 3 个更新、12 行完整候选与 12 行损失记录。用冻结 A0 vendor SeqRec 数据重新绑定每行的原历史长度、目标 SID、四槽支持和 9,897 个目录 SID，逐个重算 240 个真实候选的合法性、奖励、优势、重复次数，并对照训练更新。得到命中 0，混合 0 组，全零 12 组，全一 0 组，不在目录 26 次，重复 5 次。真实样本窗内未观察到有效候选更新。每个访问到的相同前缀的已选 token logp 逐位完全一致，current/old ratio 最大偏差三个更新均为 0。三步均实际更新原参数，每步全部 450 个张量有合并梯度。独立重算的 KL 依次为 0、0.01237116782、0.01375005140，gold NTP 依次 1.595427841、1.462616831、1.765253782。三个 Adam 步的状态规模均 2,317,223,688 B。在 GPU 容量作业结束后，用服务器 CPU mmap 直接逐块比较被选 round 2 checkpoint 与实际原始 A0 adapter，确认 448 个 LoRA 张量和两份独立完整矩阵全部有变化。LoRA A/B 分别有 9,109,349/10,878,829 个元素变化，embedding 有 2,319,349 个，lm_head 有 127,386,526 个。四类的最大绝对变化均约 3.005e-5。此证据核实真实更新范围，合并更新由本轮 NTP/KL 驱动。optimizer step 末 allocated 为 13,780,797,440、13,626,531,328、13,636,775,424 B，在这 3 步中未单调增长。

实际每步墙钟为 274.80、268.55、275.93 s，其中分支梯度诊断 51.38、51.36、52.27 s。直接扣去这一单独计时阶段得到约 217–224 s 的有界训练量估算。保留两种计时，正式吞吐仍会受输入分布、阶段同步和主机抢占影响。

步骤 3 选模记录的 Normal validation gold NTP 为 1.6762109794653952。直接读到 reference 12 次实际调用，初终 SHA `eef389800994c3f0fd66601ed816dbaf35037211496600fdd0eda2df87393fc5`，20 件历史的 singleton 与其他候选共组时的四位分布完全相同，deterministic FA2 的密集反向边界和扩展调用均 24,448 次。随后 fresh worker 从该步新阶段状态还原了 450 个 trainable tensors、1,350 个 optimizer Tensor 条目和 RNG。读取这组原件时五条件评价已单独启动，待它的终态与原候选收齐。

### round 2 五条件、资源与作业终态

已独立复核 `e69b1157cb1e5ae38d83278cf07738c8bc58b594` 的 clean SUCCEEDED（2026-12-08 14:37:46 EST，退出 0，runner 墙钟 1181.45 s）。本地从 request 回读全部 126 个固定源码对象与 SHA，逐个核对已收集的 31 个原始文件的 runner size/SHA。另通过 SSH 对实际 release 执行 `sha256sum --quiet -c SOURCE.sha256`，126 个文件全部通过。两个未搬回的服务器 checkpoint 各为 3,476,337,234 B，runner 记载 best SHA `28c36ba811225060deda080b2494e637fa326a0537b6d7d98c121b3a370bdbe5`、last SHA `1ce66ec7c34b40294c4bdb1ea67facbfc59aa10cdc3cf2b3c71ab01bebf8135f`。

直接在 CPU 用实际冻结 tokenizer 与数据重建 4 个真实 validation 用户的原 prompt、item→SID 与 mask，独立实现 V2 canonical SHA 抽签/拒绝及位置置换，对齐五条件的 20 人次与 400 个 beam。逐 beam 核槽位、四码后 EOS、score 降序稳定索引与生成顺序。逐人重算 SID Hit/NDCG/MRR 及 CCE，与原结果相符。五条件各 4 人，Hit@10 均为 .25，样本中无目录外 beam、重复 beam 或碰撞目标，不能由此推断完整推荐指标。另以冻结 CCE 实现检查合成碰撞项目。排名先占 2 物品，真实目标组 3 物品时，ItemHit@2 为 0、@3 为 1/3、@5 为 1，ItemNDCG@3 为 1/6。正式 evaluator fresh 进程的实际 dtype 回执为 448 个 FP32 LoRA 和两个 BF16 启用矩阵，BF16 主干未量化、native eager beam。

训练最高 allocated 19,183,601,152 B，reserved 21,978,152,960 B，实际进程 21,442 MiB，整个 GPU0 21,452/24,564 MiB。fresh reload 进程采样峰值 13,532 MiB，BF16 beam 进程 19,336 MiB。GPU1 的外部占用峰值 17,900 MiB。训练 actor 可微 forward 的阶段 allocated 峰值 15,284,763,136 B，reference 14,574,702,592 B，gold forward 14,286,248,960 B，optimizer 14,859,585,536 B。新阶段标注的 16 行选模验证耗时 3.761 s，两份 checkpoint 保存耗时 12.634 s。五条件生成进程加载 117.413 s，随后每个 4 人条件的完整墙钟分别为 3.451、2.723、2.723、2.731、2.727 s。按 `24772 × 5 / 4 × 每条件平均耗时` 外推，覆盖观测冷启动与去掉首条件额外热身两端约 23.45–24.69 小时，额外计一次约 117 s 模型加载。按上段 217–224 秒每训练 update ×384，加实际 16 行验证外推 6×512 行、6 次保存及启动，约 23.4–24.1 小时。两阶段累计约 47–49 GPU 小时的中心量级，输入分布、I/O 和同机负载会改变正式消耗。

## 同卡双 GRID 独立核验

读取 `grid-solo-capacity`、`grid-pair-capacity` 的原始 runner 请求、状态、GPU 采样、逐步时间、阶段、barrier 与输出校验。两者固定源码均为 `33a4b7b5bc7ed2d33cabd5e5bf532c514e875546`、相同生效 GRID capacity 配置，同一物理 RTX 4090 的 UUID `GPU-dfff0e95-1db6-e2f4-3431-55bb852fa0ae`。两端各自终态 EXIT 0 和清理已核，实际输入依 Git blob 和全部已收集原始文件依 runner SHA 核对。GPU1 外部进程的采样峰值各为 17,890 MiB。

| 比较 | 单 GRID | 同卡双 GRID |
| --- | --- | --- |
| 更新真实完成 | 一个 worker 做 3 次 | 每个 worker 做 3 次，合计 6 次 |
| 训练链 | 每步 127 个梯度张量，105,025,020 B Adam | 两进程每步均符合，同一 worker 每步应用自己的 optimizer |
| nvidia-smi 整卡峰值 | 908 MiB | 1,811 MiB，物理 24,564 MiB，峰时余量 22,753 MiB |
| allocator 峰值 | allocated 377,324,032 B、reserved 400,556,032 B | 每个 worker 的峰值分别同单任务 |
| 容量阶段样本吞吐 | 中位更新 4.179 s，3.828 输入/s | 对齐步长中位 4.719 s，合计 6.781 输入/s，约 1.77 倍 |
| 整个 runner 墙钟 | 42.534 s，首次加载 20.326 s | 33.627 s，两个首次加载约 9.678、9.951 s，受缓存/工作条件影响 |

同一物理卡 nvidia-smi 记录两个确切 worker PID。在第 1、2、3 个共同更新窗口中，两个更新分别重叠 4.883、4.255、4.227 s，重叠区间同时采到两个 PID 4、3、4 次。该短容量测量覆盖了两个实例完整的候选 generation、reference、gold、backward 与 optimizer，不包括 PU 训练或两个正式评价链路。单任务和并发任务均受到同机外部作业及缓存差异影响。

## 同卡 GRID + LLaMA 独立核验

`experiment-e-mixed-capacity-20261208-r2` 在 `33a4b7b5bc7ed2d33cabd5e5bf532c514e875546` 收到后实际完成，终态 SUCCEEDED / 0，2026-12-08 14:53:09 EST 清理，runner 墙钟 752.963 s。通过 SSH 对固定 release 校验所有源码 SHA，对所有实际状态 artifacts 校验大小/SHA。真实 CUDA 设备 UUID 与单测相同，LLaMA PID 3803831 和 GRID PID 3803832 各完成三个 optimizer 更新，各自的 450 与 127 个梯度张量及 Adam 状态实际分配与单路相符。逐步 barrier、时间窗及两进程驻留证据共同表明每对更新真实重叠。

| 对齐更新 | LLaMA 全步秒 | GRID 全步秒 | 两个更新实际重叠秒 | 重叠窗同时采到两个 PID |
| --- | ---: | ---: | ---: | ---: |
| 1 | 221.161 | 5.053 | 5.053 | 4 |
| 2 | 214.219 | 4.495 | 4.495 | 5 |
| 3 | 222.071 | 4.568 | 4.568 | 4 |

全程同时采到两进程 668 次，每次任一 optimizer 完成时间的相邻采样都显示两个进程同卡。整卡物理峰值 20,691/24,564 MiB，余 3,873 MiB，LLaMA 和 GRID 进程显存峰值分别 19,778 和 898 MiB。LLaMA allocator 峰值 17,016,430,080 B allocated / 20,233,322,496 B reserved，GRID 377,324,032 / 400,556,032 B。GPU1 外部占用峰值 17,900 MiB。实际主机有关容量阶段的 1 分钟负载起止为 1.55 和 2.21。

更新内中位 throughput 为 LLaMA 0.01809 输入/s、GRID 3.50252 输入/s。GRID 同配置独立容量运行的中位全步为 4.179 s，同卡混合时 4.568 s。LLaMA 同卡容量未重复诊断反向，其 221.16 s 中位与单路扣诊断后的约 217–224 s 同量级。两个 worker 每步对齐且保持驻留，GRID 在 LLaMA 的长尾等待。这一测量覆盖同卡短负载完整更新。持续训练调度、同卡 beam 评价和两张卡分别运行不同作业的实测仍未开展，GPU1 在本轮有外部作业。
