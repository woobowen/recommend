**PRE_FORMAL_READY_PENDING_WEB_REVIEW**

正式运行工件已冻结。两张 GPU 的现场状态须在实际正式提交前刷新，计划须由网页二审及用户授权共同绑定。正式训练与全量 GPU 评价尚未提交。

# Instruments B 正式运行前审核

研究目标是检验历史 SID 双向注意力在 LETTER Musical Instruments／LLaMA-7B 上的顺序敏感性变化。采用 seed 42、Normal 训练与验证。单次训练按四轮验证 loss 选出同一个 adapter，再运行固定五条件。真实完整正式效果由后续运行确定。

## 来源与控制条件

历史 A 定位于正式执行 `4c6a83d9ba42dc2fe737792759e410ef1874da76`。其 Normal 终审版本为 `55a1371da28a45a2ec81ceee7bd82fd42b7192d5`，V2 生成执行版本为 `e2f54ebd2d7709821de1071693f91644f5ed9a30`，V2 五条件终态为 `457c1c60853582693633cdae741e883f2bf2d643`。该路线使用 LETTER 作者发布的四 token SID、原始 LLaMA-7B revision `4782ad278652c7c71b72204d462d6d01eaaf7549` 及独立 adapter 初始化。实际组别在 `wbw-lc-rec-shuffle-v2`。

同源数据为 24,772 用户、9,922 物品、206,153 交互、9,897 个不同完整 SID。模型词表 32,918，追加 918 SID token。原 seqrec 训练有 131,837 行，验证有 49,544 行。组内 V2 步骤按同一用户、历史物品位置和 seed 42 形成。Shuffle3a 与 Shuffle3b 共用相对排列。CPU 核验所有五条件 123,860 条完整最终输入，与实际历史 A token 序列逐条一致。历史 2,477,200 个候选在 CPU 上复算全体 1,981,760 个逐用户指标值，最大绝对差为 0。

采用已审 Beauty B `f35a06132c9a969b04b782f8d98f32de966da947` 的历史 mask 和模型调用。核心 attention、原生 eager inference、历史标记及持久化分片文件与该提交字节一致。适配集中在训练/生成的 Instruments 配置和身份、原 A 词表及资产、原 V2 行序和 evaluator、独立 runner 准入与比较。primary evaluator 沿用 A0 V2 已固定的 Instruments 指标实现，源码位于 `a1_qwen3_06b/scripts/offline_metrics.py`。数据、权重、词表和候选均绑定本次 LETTER Instruments A/B。原训练保持 int8 frozen 基座、BF16 ZeRO-2、GC、LoRA r8/alpha16/dropout0.05、temperature 0.8 的 response-only shifted CE、AdamW 2e-4、cosine、grad clip 1。两逻辑 rank 串行处理微批 8、GAS 8、有效 batch 64。每轮 2,060 次更新，四轮 8,240 次，warmup 83。

A 采用双 GPU 和 deterministic FA2。B 采用单 GPU 与 BF16 efficient SDPA，保留母方案的 RoPE、原 position IDs、自回归目标和五条件 BF16 原生 eager。分别核实了每轮逻辑 rank 样本分配及模板随机过程的完整轨迹，历史 A 无全量初始参数哈希，CUDA dropout、执行归约和注意力 backend 仍包含无法独立归因的差异。更严格的 Instruments mask 归因需另行授权同执行路径的 causal 控制训练与五条件评价，成本约另一组同量级计算。当前 A 的五条件数据支持固定 A/B 用户配对 bootstrap 和差中差。完整条件及原始证据可由源码目录 README、基线报告和单包索引追溯。

## CPU 与训练验证

服务器 CPU 审计按固定原件覆盖了四轮 527,360 次呈现、17 种训练模板、49,544 条验证输入、312 个历史实际批次输入与标签摘要、两个历史恢复点两 rank 的采样器及模板 RNG 记录。V2 全量历史组数 172,929。Forced truncation、padding 和目标边界覆盖通过。独立执行完整单分片 Instruments 原 primary 评价，24,772 条历史 A Normal 真实候选重建输入在 396,352 个指标单元上的最大差为 0。

GPU 训练预跑 `letter-instruments-history-b-train-pilot-r1` 使用固定 Python 3.10.22、Torch 2.6.0、Transformers 4.31.0、Accelerate 0.21.0、DeepSpeed 0.16.9、PEFT 0.5.0、bitsandbytes 0.45.5。真实加载原始基座，验证 450 个可训练张量及 289,652,736 个参数的 optimizer membership。80 个微批、10 次短程更新及在 2/5/7/10 步上的四次 32 行验证完成。step 2 严格恢复 scheduler、optimizer、样本流和待累积梯度。实际 profiler 执行 efficient SDPA 前向 64 次、反向 32 次。步间 loss 与梯度范数通过有限性检查，四类可训练参数发生更新，冻结张量字节一致。按验证选中有界 step 10，严格重载并导出 adapter，SHA-256 为 `dc0da419a4efdffbcd61695edd387a6a4f7f97cddbba320bcbd567543793eafd`。训练先行快照为 `ba88dff7a4011afbb0c9a43b5a29f6c20df0847e`，和最终快照对比的实际训练与身份文件字节一致。

## 门禁、修正和发布

34 项定向 CPU 回归通过。实际正式命令缺用户授权时在生成输出或提交 job 前失败。合成门禁测试覆盖错误数据域/模式/范围/commit/授权、拒绝将预跑写入正式路径、恢复点的选择和已完成运行保护。完整正式阶段只能使用受审 plan 与真实网页二审和单独授权，通过现有 runner 运行。

round 0 首次调用 Beauty 专用 runner 被作用域检查拒绝，原 ID 未创建。round 1 切换到历史 Instruments V2 的既有 runner，修复历史 V2 replay receipt 没有 dataset 字段的适配假设，并根据独立代码复核加固 runner 接受回执与阶段来源、隔离 GPU 子进程和 CPU 阶段。round 2 将全量 paired 统计显式绑定原 Instruments V2 配置，在五条件完整历史矩阵上复验 5,000 次重采样和统计输出，并在相应冻结版本重复有界生成和评价。老快照的 CPU 评价因 WSL 本地看护脚本在执行中被更新而未自动登记，回读确认原 ID 尚未创建后，用其原快照和原 ID 完成 CPU 评价。各轮研究条件一致。详细证据含拒绝记录、冻结版本对应、非作者回放及实际 runner 终态。

未新增系统或语言包、工具链、环境安装或用户配置。服务器保留已有正式资产、冻结代码和预跑原件。


## 最终有界生成与评价

最终快照在同一个训练预跑 adapter 上完成了 16 个分层用户 × 五条件生成，共 80 条实际输入和 1,600 个原始候选。全部与历史 A 对应的最终输入 token、目标及用户轴一致。每条保存顺序、分数、四 token 和 EOS、历史 mask、position IDs 与实际 prefill 边界。同输入的恒等行候选和分数精确匹配各自的 Normal。预跑主动在 8 用户分块后停止，同身份重入复用了已提交分块，最终合并 16 用户。终态重复 runner 提交回读原作业。两次受审快照生成的输入、候选、score、排序和 prefill 字段逐条相同。

真实 eager 探针核实 20 个历史物品场景下的 3,160 条新增历史逆向边，32 层均观察跨物品正权重。改动未来目标保持较早 logits 和每层历史表示字节一致。cached 与 uncached logits 的相对 RMS 为 0.5505%，top-1 一致，低于沿用的 3% BF16 对照判据。保留所有层上下文差异实测数据、原生 eager mask/beam/cache 记录和变化证据。

CPU 评价和独立复算覆盖 16 个指标及全部实际预跑候选。正式 paired CLI 的全量格式回归使用历史 A 真实的五条件矩阵，PCG64 5,000 次重采样的结果与原矩阵完全一致，独立 CI 复算最大误差 3.13e-16。该全量格式回归用 A 输入检验接口，预跑 B 的指标仅用于技术核验。有界短训 adapter 生成了 1,599 个目录外候选，原样保存并按原口径评价。真实非作者直接复核了训练原始证据、生成与评估、控制变量、runner 门禁、正式依赖及预算。

## 资源与冻结身份

物理 GPU 1 的 RTX 4090 单卡完成全部真实预跑。训练 PyTorch 峰值 reserved 19.43 GiB，峰值 allocated 13.75 GiB。生成探针峰值 reserved 18.53 GiB，分块续跑进程最高 reserved 23.03 GiB，距设备报告上限 0.49 GiB。该峰值含同一进程二次加载的 allocator 保留，正式生成在独立进程按单次加载执行。80 个训练微批的稳定段中位数 0.965 s，p90 1.057 s。实际累计 GPU-device-time 36.0 分钟，含在正式统计绑定修复前后的两次有界生成。未动用另一张已被服务占用的卡。现场没有可读调度器命令。

训练微批按中位至 p90 外推 17.7–19.4 小时，另计完整验证约 2.1 小时、四次 checkpoint 写入约 6.6 分钟和严格重载。五条件 GPU 生成的同步计算外推约 22.0 小时，另计持久化和资源波动。CPU 评价和比较的规划量级为 0.1–1 小时。整链估计约 42–45 小时，随正式长度分布、写入速度和资源使用浮动。正式硬限训练 32 小时、生成 28 小时、评价与比较各 3 小时，累计上限 66 小时。最大实测 checkpoint 17.93 GiB。三份并存的估算为 53.79 GiB，五条件预测单份 JSONL 按含额外探查字段的样本外推约 2.30 GiB，另预留分块及最终副本。首次要求 72 GiB 可用，接续要求 24 GiB。

- 运行及最终评价源码 `6a80a381b867ccfc1faada494edb01af48bedbc2`
- 服务器快照 `/data/bwwu/lc-rec/instruments-history-attention-20261201/releases/6a80a381b867ccfc1faada494edb01af48bedbc2`
- 固定计划 `/data/bwwu/lc-rec/instruments-history-attention-20261201/inputs/plan-6a80a381b867ccfc1faada494edb01af48bedbc2.json`
- 计划 SHA-256 `aa730d107b9c273d133cc06977f953ef3fb52950eb9b0e6477c66cbb8c2601ea`
- 更新后的具体准入、提交、接续和查询见 `FORMAL_LAUNCH.md`。
