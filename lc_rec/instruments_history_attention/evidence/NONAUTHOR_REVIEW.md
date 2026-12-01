# Instruments B 正式运行前非作者审核

**独立预验收通过。** 审核者 `/root/review` 直接核查原 Instruments A、冻结 Beauty B 方法、本次源码 diff、原 runner 与产物，并独立运行 CPU 抽样流、全量评价、配对、门禁和真实预跑输出检查。程序及原始记录见同包 `REVIEW.md` 与本节所列文件。

## 历史 A 与训练

- 锁定 Instruments 原 A `4c6a83d9ba42dc2fe737792759e410ef1874da76` 和历史 V2 `e2f54ebd2d7709821de1071693f91644f5ed9a30`。独立复算 A 五条件全部 123,860 输入行以及 1,981,760 个用户指标。重放全部 4 个训练 epoch，逐个验证 312 个原运行保存的输入/标签微批哈希，复核 epoch 3 和 4 两 rank 历史 Python 与 Torch sampler RNG 实际起止快照。每个 epoch 均为 131,837 个独立训练样本、3 行尾部补齐和 2,060 次更新。
- 真实训练 `letter-instruments-history-b-train-pilot-r1` 在固定 `ba88dff7a4011afbb0c9a43b5a29f6c20df0847e` 上由服务器 runner 完成并清收。核对 80 个微批、10 次更新、step 2 严格恢复、step 2/5/7/10 验证、CP10 选模与严格导出。最初 20 个实际 B 微批和历史 A rank0/rank1 交替的前十批字节哈希及形状一致。训练实际 efficient SDPA trace 为前向 64 调用和反向 32 调用，BF16 Q/K/V；优化器覆盖原 450 可训练张量和 289,652,736 个元素。最终正式快照和训练预跑快照的训练及模型相关代码无字节变化。证据为 `training-nonauthor.json`、`historical-rank-streams.stdout` 与 `historical-a-offline-reexecution.json`。

## 最终冻结提交的实际生成与评价

- 从 new-server 独立回读适配最终快照 `6a80a381b867ccfc1faada494edb01af48bedbc2` 的 `letter-instruments-history-b-generation-pilot-r1` 和 `letter-instruments-history-b-metrics-pilot-r1`。两作业均 `SUCCEEDED`、exit 0，真实进程组均清收。五条件使用同一个严格加载的预跑 adapter，SHA-256 `dc0da419a4efdffbcd61695edd387a6a4f7f97cddbba320bcbd567543793eafd`。
- 逐行核对 16 个用户 × 5 条件的实际模型输入、真实历史位置、目标、排列及 prefill。80 条最终输入与保存的历史 A 同用户同条件 token 序列完全相等。每行均为 20 beams、完整 prefill、四次缓存单 token decode，目标续写未进入历史集合。共 1,600 条保留候选及 1,280 个指标值，独立复算与实际 CPU evaluator 最大差值 0。S2、S3a、S3b 各一个输入自然恒等案例的候选、分数和排序与 B 自身 Normal 逐项相等。S4 此批无自然恒等输入。
- 真机长历史病例增加 3,160 条历史 SID 反向边，32 层均观察到正的跨物品注意力。修改未来目标后，既往 logits 和历史 hidden states 逐位相同。cached/uncached logits 相对 RMS 0.5505%，下一 token top-1 相同。实测 eager 算子为 bmm 与 softmax，未捕获 SDPA。首末层相对 FP32 参考 context RMS 分别约 0.372% 和 0.256%，原始 context argmax 差异按实保留。
- 两个 8 用户块均有可校验的 manifest 与逐条件哈希。停止后第二次只生成余下 8 用户，原首块原样复用，最终每条件文件等于两个实际块的逐字节拼接。生成阶段本次最大 reserved 为 24,729,616,384 字节，allocated 为 19,331,293,184 字节，使用物理 GPU1。各条件中位单用户生成耗时约 0.631–0.647 秒，显存预留接近单卡总额，启动前需核对独占现场状态。
- 记录的 1,599 条目录外完整 SID 均保留，生成的码位与 EOS 约束全部通过。该技术结果来自只更新 10 次的预跑 adapter，评价数值仅用于软件验证。对应原始候选、分数和 diagnostic 随原件保存。机器回执为 `b-pilot-final.json`。

## 正式门禁及统计接口

- 最终正式 plan 的外部 SHA-256 为 `aa730d107b9c273d133cc06977f953ef3fb52950eb9b0e6477c66cbb8c2601ea`。最终部署直接执行 7 个拒绝试验，覆盖缺少网页与用户授权、正式直接训练绕开 runner、预跑试图写正式目录。每次试验均在实际正式目录和 job 保持未创建时终止。另以隔离 CPU fixture 验证错领域、模式、用途、commit、已终止 runner、重复提交、已经完成产物拒绝覆盖及 checkpoint 接续选择。
- 原 A 24,772 人 Normal 保存候选以隔离单 shard 形式经过本次正式格式的 Stage A 和完整 evaluator，396,352 指标值全部与原数组相同。服务器原 A 五条件各 24,772 用户的完整评价输出经过本次固定 `paired_config` 对应的真实配对 CLI，得到与历史数组完全相同的结果。独立比较接口从 5,000 个共同 PCG64 用户重采样复核，最大误差 3.1225e-16，并核对 144 条跨模型或差中差区间以及 160 条跨数据集描述记录的接口。该配对 fixture 使用历史 A 作为两侧，正式结果将使用真正的完整 B 候选。
- A 原双卡与 B 新单卡的 CUDA dropout、梯度累加及数值归约条件存在差异，训练后端也由历史 deterministic FA2 改为 BF16 efficient SDPA。两者输入协议、模型初始化来源和样本流的核验支持受控比较，但不足以将日后 Instruments A/B 的所有结果差异归因到 mask。网页二审和用户独立正式授权仍待完成。
