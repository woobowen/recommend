# 正式训练、选模与资源验收

**训练与选模 PASS，资源与预算 PASS。** 2026-12-07 07:40:03 EST 从 `zwlab-01` 只读采集。冻结执行版 `00693c7b793a5f2e6528159efe1617155bc36e50`，`SOURCE.sha256` 为 `d138b79c03f424215be46cfe7808cbe0b44e7b1140f8c8a05ca5334806dfe2a5`，331 个成员在服务器逐一通过。正式输出根为 `/data/bwwu/lc-rec/beauty-llama-ed-20261203/formal-20261204`。训练与评价的 cwd、source manifest 和请求绑定一致。正式训练 `effective.json` 与 T30 固定副本逐字节相同，T30 的 32,326 字节训练原日志与本次完整日志相同前缀匹配。前缀 SHA-256 `9292639499b116a619e7b32360d20ef8c241a4995cb4898af6eb0801bf5e9bdd`。 [冻结执行版](https://github.com/woobowen/recommend/tree/00693c7b793a5f2e6528159efe1617155bc36e50/lc_rec/beauty_llama_ed) [T30 固定证据](https://github.com/woobowen/recommend/tree/8c04ed283c04040214f4f79b576a8432c5a7e19e/lc_rec/beauty_llama_ed/evidence/formal-t30-20261204)

## 终态和自动接续

以下均为 EST（UTC−05:00）。原 job 共同前缀为 `letter-beauty-v2-ed-formal-20261204-formal-`。

| 阶段 | Job 尾部 | 接收 | 启动 | 退出或最终更新 | 终态 |
| --- | --- | --- | --- | --- | --- |
| 训练 | `train-r1` | 12-04 05:30:13.311 | 12-04 05:30:13.417 | 12-05 22:23:42.342 | `SUCCEEDED`、0、进程组清收 |
| 评价 | `evaluation-r1` | 12-05 22:24:03.832 | 12-05 22:24:03.939 | 12-07 00:16:27.842 | `SUCCEEDED`、0、进程组清收 |
| Controller | 原 chain | | | 12-07 00:16:45.788 | `SUCCEEDED`、0，锁空闲、无停止标记 |

只发现上述两个正式 runner 目录。原请求、`accepted.json`、`attempt.json`、runner 状态和只读查询记录相互绑定。训练请求 canonical SHA-256 `4e1571df3c113a0232ed2cf7e4d0e022a12398e5a8d0632a5264f7f92c0b4a04`，评价请求 `4f63b6417fb190dfc16e65573e3674e0ecf7ad984a9cccb23ce2ce953a32f8ad`。`cleanup.json` 两阶段均为 `NORMAL_EXIT_CHECK`，初末采样均完成扫描并证实进程组为空，无遗留 zombie。评价请求记录前一阶段唯一的 train-r1 为成功且已扣减其实测墙钟，输入绑定 `training/complete.json`。训练 runner 退出到评价 runner 启动间隔 21.597 秒，包含 controller 轮询与验证接续，提交时同一 GPU 空闲，未见触发 900 秒等卡周期。评价 runner 退出到 controller 最终回执间隔 17.946 秒。通过完整链回执的实际文件 SHA-256 重新核对训练、生成、指标和比较四份完成记录。 [chain 原状态](raw/output/chain/status.json) [本次原 chain 查询](raw/checks/query.json)

T30 历史启动 shell 的 round 0 曾因 noninteractive 环境找不到 `jq` 退出，尚未写 plan 或提交正式 runner。round 1 用既有 `/usr/bin/python3` 检查 dry-run 请求后，首次 `chain start` 持久接受正式 train-r1。没有失败的正式 runner、重复接受、训练恢复或继续生成尝试。生成持久化仅一个 store attempt，`resumed_after_chunks=0` 且原日志顺序记录 699 个成功提交的 chunk。训练日志保留 tokenizer legacy、PEFT API 弃用及 bitsandbytes 量化内部 BF16→FP16 警告。本轮 CPU 复算显式隐藏 GPU，因此 `replay.stderr` 含 CPU 环境的 bitsandbytes 提示，正式训练原日志独立保留。 [历史启动回执](https://github.com/woobowen/recommend/blob/8c04ed283c04040214f4f79b576a8432c5a7e19e/lc_rec/beauty_llama_ed/evidence/formal-t30-20261204/REPORT.md) [生成 attempt 原记录的投影](raw/checks/generation-attempt-projection.json)

## 训练与完整 Normal 选模

实际正式 train argv 无 `--resume` 或预跑中断选项，首次事件为 `loaded`，全量训练日志无 `restored`。沿用固定 LETTER 作者源码 `8d0154e28de37dbb6e24871c508ad8ddb1921cda`、Beauty item/inter/index 和 LLaMA-7B `4782ad278652c7c71b72204d462d6d01eaaf7549`。固定基座由 `from_pretrained` 建立，原 embedding/head 的已有词表行从固定基座载入，seed 42 下初始化新增的 965 个 SID token 行与 LoRA。扩展后的完整 embedding/head 均参加训练，32,965 token 词表与历史 V2 相符。cross 模块 seed 314159。正式训练与生成记录具有相同原资产身份。原大 shard 沿用历史全量哈希，实际构建检查路径、大小和 mtime；小型模型文件按字节核实。CPU 重建执行计划从原冻结资产和数据入口核对 tokenizer、数据成员和计划哈希 `4c37f6f7237d9c7df794e3d57e847dfa1c974b0985ad26166d7b131e6bd43340`，与训练真实生效配置相同。每轮 131,413 个唯一训练行加 11 个补齐呈现，16,428 个 8 样本微批，四轮 525,696 次样本呈现。原日志完整记录 8,214 次连续 optimizer updates，每次归档第 8 个微批，尾 cursor 65,712。所有边界 loss、裁剪前梯度和学习率有限，8,214 个学习率均与 83-step warmup + cosine 的 FP64 数值计算逐值相同。最后记录的 microbatch loss 为 `1.3100287914276123`，裁剪前梯度范数为 `1.8276439905166626`，该更新 LR 为 `7.464175155735831e-12`。 [实际生效配置](raw/output/training/attempt-1/effective.json) [全量训练日志](raw/runner/train/work.log) [CPU 计划重建](raw/checks/replay.stdout)

| Epoch | 实际 microbatch cursor | 已完成更新 | 待累积微批 | 完整验证 loss | 验证秒数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 16,428 | 2,053 | 4 | 2.0935028848412243 | 3723.414 |
| 2 | 32,856 | 4,107 | 0 | 1.8180205685153223 | 3356.138 |
| 3 | 49,284 | 6,160 | 4 | 1.6997849199920394 | 3952.316 |
| 4 | 65,712 | 8,214 | 0 | 1.6831076524820896 | 3556.423 |

每轮完整 Normal 验证 44,726 条真输入、5,591 批。保持 8 行尾批 forward，在 `validate` 对 logits、labels 仅切 6 个真行，30 个监督 token 进入尾批聚合，另两行只填形状。每轮回执通过 `token_mean_times_genuine_rows / 44726` 精确核对报告 loss。`torch.no_grad` 验证后恢复 `train()`，不会消耗待累积梯度；epoch 1/3 的 4 个待累积微批进入跨 epoch 的下一次完整更新，恢复态 `latest.pt` 在当时固定该 cursor 和待累积梯度。选模比较使用严格 `<`，保留同分最早。四次均刷新最优并实际落盘；第五个独立恢复态文件与四个选模文件留服务器。最低 loss 为第 4 轮，`selection-epoch-4.pt`，1,294,594,758 字节，SHA-256 `7a7d41e7468773d49f036ddd9a9303ea488e15bc982c0827afd1e13bfad8ab89`。独立审计以 `torch.load(weights_only=True, map_location="cpu", mmap=True)` 读取该文件，核对正式选择、执行绑定、全部 470 个 trainable 张量名、形状、dtype 与张量字节摘要，全部等于正式生成严格重载实测记录。正式生成使用的选择 SHA 与其发布回执、五条件指标绑定一致。 [训练与选模原回执](raw/output/training/complete.json) [严格重载与全链回执哈希检查](raw/checks/checkpoint-and-completion.json)

## 参数与执行路径

共享同一组 32 层冻结 LLaMA 权重及 LoRA。源令牌按非 pad 的 bidirectional 可见性独立编码，目标从 BOS 运行因果 self-attention，在第 8、16、24、32 层后注入 512 维 cross-attention。训练监督为四个 SID token 和 EOS，保持 Prompt0 正式验证与生成、逐位置 SID 约束、20 beam／20 候选和 CCE 评价协议。实际训练 int8 backbone、BF16 autocast，完整训练态张量 FP32。生成每个源按有效长度运行 BF16 encoder，decoder 为固定五物理位置 FP32（原 BF16 基座数值），禁用 TF32；只重用 encoder memory 和 projected cross K/V，`use_cache=false`，无 decoder self-cache。这些结论来自冻结实现、两阶段实际模型登记、严格重载记录和正式运行设置。 [真实正式生成设置](raw/output/generation/generation-runtime.json) [冻结实现及入口](https://github.com/woobowen/recommend/tree/00693c7b793a5f2e6528159efe1617155bc36e50/lc_rec/beauty_llama_ed)

| 参数范围 | 独立张量 | 标量参数 |
| --- | ---: | ---: |
| 冻结 backbone | 289 | 6,476,271,616 |
| 共享 LoRA | 448 | 19,988,480 |
| 完整 `embed_tokens` | 1 | 135,024,640 |
| 完整 `lm_head` | 1 | 135,024,640 |
| 四处 ED 新增 cross-attention | 20 | 33,570,816 |
| 可训练合计 | 470 | 323,608,576 |
| 唯一活动合计 | 759 | 6,799,880,192 |

训练和生成名、形状、训练集合一一对应。`state.py` 对运行中 unique parameter ownership 做实证检查，source 与 target 路径均使用同一实例。每个 cross 模块为四个 4096×512 或转置投影，加一个 4,096 维 RMSNorm 共 8,392,704 个标量参数。完整 embedding 和 head 各为 32,965×4,096，均包括原词表行。相对未扩词表也未加 adapter 的原基座，总新增 61,464,576，包含 7,905,280 个新词表行元素、19,988,480 个 LoRA 元素及 33,570,816 个 cross-attention 元素；后者为 ED 结构特有增量。正式阶段通过可训练清单、optimizer 唯一覆盖与代码确认冻结范围。逐字节 frozen before/after 不变性试验沿用正式前审核。 [正式前技术收尾](https://github.com/woobowen/recommend/blob/6ef30673b1208d1a51b571ea7463bd03f4136b4b/lc_rec/beauty_llama_ed/evidence/closeout-20261204/FINAL_REPORT.md)

## 资源及实际预算

预算中“耗时”取实际那一级时钟。余量为限额减实测秒数的展示值，程序跨 attempt 续算按 `ceil` 扣减。两项 CPU 子阶段用时已计入评价 runner，整链只累计两个 runner 各一次。

| 计时范围 | 实耗 | 限额 | 未耗用 |
| --- | ---: | ---: | ---: |
| 训练子进程（含完整验证、选模与收尾） | 147,204.601 s | 216,000 s（60 h） | 68,795.399 s |
| 训练 runner 墙钟 | 147,208.925 s | 219,600 s（61 h） | 72,391.075 s |
| 生成子进程（含校验、合并和发布） | 93,074.863 s | 172,800 s（48 h） | 79,725.137 s |
| CPU 指标 | 55.254 s | 600 s | 544.746 s |
| CPU 历史比较统计 | 7.090 s | 600 s | 592.910 s |
| 评价 runner 墙钟 | 93,143.903 s | 176,400 s（49 h） | 83,256.097 s |
| 累计有效 runner 墙钟 | 240,352.828 s（66 h 45 min 52.828 s） | 396,000 s（110 h） | 155,647.172 s |

训练内部 `complete.json` 用时 147,187.037 秒，含模型加载 79.648 秒、四轮验证 14,588.291 秒、四次选模快照 32.798 秒和四次恢复快照 110.353 秒。扣除这些后余 132,375.947 秒，包含训练循环以及未单独计时的设置、收尾和哈希，不作为纯 GPU kernel 时间。生成实际 `load_and_run_seconds=93014.666`，截至合并前正式摘要 `elapsed=93045.529` 秒，完整子进程计时另含最终生成包自校验。正式链以训练 runner 接收至 controller 终态为墙钟 240,392.477 秒（66 h 46 min 32.477 s），比历史有界外推 75.7713 h 少 8.996 h（11.87%）。本次无重新计算产生的恢复开销。 [预算](raw/frozen/formal_limits.json) [独立汇总与验证](runtime-verification.json)

训练与生成使用物理 RTX 4090 GPU 1，PCI `00000000:86:00.0`，UUID `GPU-59cac3bd-3645-668b-79c8-839e0d878893`，子进程映射 `cuda:0`。训练 PyTorch allocator 高水位 `16,128,358,912 B` allocated、`17,311,989,760 B` reserved（15,381.20／16,510 MiB）。生成 allocator 高水位 `15,116,820,480 B` allocated、`15,774,777,344 B` reserved（14,416.52／15,044 MiB）。T30 设备读数最高 17,074 MiB，生成 chunk 持久化采样 `mem_get_info` 的最高已用 `16,296,050,688 B`（15,541.125 MiB）。设备级只有离散采样，完整显存峰值无实测记录。终态查询两张 RTX 4090 均为 1 MiB、0% 且无 compute 进程。正式输出树实际占用 10,599,297,024 B（约 9.87 GiB），逻辑大小 10,588,176,461 B，训练树实际占用 9,062,555,648 B，生成树实际占用 1,511,690,240 B。采集时 `/data` 可用 2,405,075,152,896 B，首启与阶段提交两次均远高于启动阈值 28 GiB，正式日志无 8 GiB 保护触发。磁盘数为观察时实测，未采样全程峰值。 [终态资源记录](raw/checks/resources.json)

## 核验复现入口与记录范围

`capture_runtime.py` 通过既有 Windows SSH 和冻结 LETTER Python 从原服务器只读采集。它在 CPU 上检查实际选中权重文件；只输出记录和摘要。`verify_replay.py` 从实际固定数据重建采样与 prompt plan。通过 `python3 runtime/verify_runtime.py` 可直接从随包原件复核运行、更新、选模、同一 checkpoint、清收与预算，输出与 `runtime-verification.json` 一致。两份完整 `work.log`、原 JSON request、accepted、attempt、cleanup、status、各阶段 journal 与回执原文均留在 `raw/`。`generation-attempt-projection.json` 保留服务器原件路径、字节大小、原 SHA-256、全部张量摘要和运行身份，只省去同一批用户级时间向量，保留五条件各时间记录条数。全量候选、逐用户指标、历史对照与统计见本次独立验收材料。原 7B 权重、optimizer state 和 checkpoint 原件仍保存在服务器正式路径，需原账户权限获取。

本次相容性核对将审计采集脚本改为 Python 3.10 支持的分块 SHA-256，汇总检查将 runner deployment SHA 与 SOURCE manifest SHA 分别按各自字段回读，并按冻结调度器的浮点运算顺序逐值比对学习率。以上修订限本次 CPU 审核工具。训练/评价 attempts、正式代码、数据与结果保持原样。未安装依赖、未修改运行环境或配置。
