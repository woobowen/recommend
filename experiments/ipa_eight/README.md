# GRID 与 LETTER A0 八项 IPA 有界预跑

现行 80 格矩阵、双卡派发和恢复入口见 [八方法正式扩展](FORMAL_LAUNCH.md#八方法正式扩展)。第一轮 72 GRID + 1 PU-LLaMA 的历史协议见 [FORMAL_LAUNCH.md](FORMAL_LAUNCH.md)，现场证据见 [正式启动回执](formal_evidence/README.md)。本文记录先前有界预跑。

本实验承接 [Experiment E](../experiment_e/README.md) 的训练和评价实现。原始设计与历史报告覆盖 13 个 B0 单元的 104 格。用户已取消 Beauty decoder-only 和 token-causal ED 各自第二个 B0 的共 16 格，现行有效范围为已验收的 88 格。历史报告继续记录这 16 格的原状态。每个可执行的预跑格从原生 B0 开始，独立进行两次实际更新。每个单元复用模型装载和训练窗口排程，每种方法恢复完全相同的起始参数并单独创建 Adam/AdamW、候选 RNG 和训练 RNG。固定数据轴和独立 B0 参见 `grid_units.json`、`grid_axes.json`、`llama_unit.json`。普通 GRID Instruments 绑定原生 10,611 商品轴，LETTER A0 使用作者发布的 9,922 商品轴。

| 方法 | 候选策略 | 奖励分量 | 奖励权重 | actor 系数 |
| --- | --- | --- | --- | --- |
| PU | 有放回采样 | 独立位置命中 P | 等权 U | 总奖励组中心化后广播 |
| QU | 有放回采样 | 连续正确前缀 Q | U | 同 PU |
| Beam-QU | 四步 actor beam | Q | U | 同 QU |
| Beam-PU | 四步 actor beam | P | U | 同 PU |
| PF | 有放回采样 | P | F = 0.40/0.30/0.20/0.10 | 同 PU |
| QF | 有放回采样 | Q | F | 同 QU |
| PLU | 有放回采样 | P | U | 逐位置组中心化后乘 4 |
| QLU | 有放回采样 | Q | U | 逐位置组中心化后乘 4 |

生成时只使用历史、已生成前缀和每个位置的合法动作集合，T=1。beam 逐层按累积 log-prob 选宽度 G，并保存路径上的单步条件 log-prob。同分保持父 beam 顺序和位置支持顺序。完整生成后才做目录有效性检查，组中保留无效候选和重复采样。全 G 奖励和系数先于分块计算。loss 的 actor 和访问前缀上的 forward KL 按 B×G×4 归约，gold NTP 走原生路径。Beam 是搜索候选上的 clipped 代理目标。PLU/QLU 的 4 倍系数对齐平均尺度，梯度范数由实际路径决定。

## 路由和预跑

- 普通 GRID ED 用 B0 对应的双向编码器、因果 decoder 和 cross-attention。causal ED 用原始 token 级因果 encoder 和同一路径的 decoder、cross-attention。小 GRID decoder-only 用发布的单栈因果 T5 decoder、历史及四位置预测布局。三个 GRID 路由共享训练 B=16、G=10、原生四个 256 类预测头、gold 四位 CE 求和、Adam、Normal 历史和原生五条件评价。预测束宽 10。
- LETTER A0 使用原 E 的 B=4、G=20、chunk=5、量化训练载入与独立 B0 adapter/embedding/head 的 reference。四个 actor 动作支持数 150/256/256/256。gold 完整词表、T=0.8、prompt labels mask、四码与 EOS 的均值。五条件走独立非量化 BF16 eager 评价过程、归档 LETTER V2 置换和原生 20-beam 与 collision-aware 指标。细节见 [LLAMA_ROUTE.md](LLAMA_ROUTE.md)。
- 固定训练排程按数据集和 seed 对历史长度排序分层取样，每批覆盖极短、典型和长历史。它只决定取哪些训练窗口，评价固定取 4 条验证样本。两次更新分别覆盖初次更新和实际恢复后下一批更新。学习率沿用路线 E 的正式 warmup 公式，保留实际 LR、数据游标、Python、NumPy、Torch、CUDA、候选随机状态和 Adam 状态。预跑只在验证样本运行小样本生成。
- 每个方法保存 step 1 后丢弃优化器和候选 RNG，重置 actor 至 B0，然后从磁盘恢复并逐项核对张量、优化器、随机状态、LR 和数据游标。step 2 完成后另存。GRID 从这个最终快照重载评价，LLaMA 用新进程读取最终参数进行原生评价。模型和优化器大载荷留在服务端，证据含路径和完整 SHA-256。
- 训练前缀重放硬核对使用相对 ratio 最大差异阈值 GRID 0.01、LLaMA 0.001。依据是 E GRID 的批量 FP32 kernel 数值差和 A0 width-one Int8 的一致性；逐窗口原始误差均保留。一个窗口上的单参数分项梯度探针与全体可训练张量的综合梯度和变化检查分别记录。

## 入口与结果

本轮终态、逐配置 104 格、成本与资产阻塞均已归档。[结果报告](results/RESULTS.md)

```bash
python3 -B -m experiments.ipa_eight.server deploy "$commit" deploy.json
python3 -B -m experiments.ipa_eight.server submit "$commit" "$job" "$gpu_uuid" \
  --units "$unit" --timeout-seconds "$time_limit"
python3 -B -m experiments.ipa_eight.server query "$job"
python3 -B -m experiments.ipa_eight.collect "$job" "raw/$job"
python3 -B -m experiments.ipa_eight.summarize raw catalogs results
```

`server.py` 用本仓库的固定提交部署共享实现和已有 E 运行依赖，逐文件对比服务器与 Git。队列复用验证过的 runner，持有物理卡 UUID 的项目锁，串行执行实际方法和阶段。实际配置、入口、输出状态与 GPU 样本写入各次任务目录。`collect.py` 拉回终态 job 的运行原文与 runner 回执，检查成员哈希。`summarize.py` 独立复算候选奖励与系数、验证窗口、覆盖、指标均值及恢复收据，包含 104 格并给出每个通过格的本轮实测与候选正式预算估计。原始记录含所有预跑训练组。

正式预算估算沿用历史 E 的候选参考规模，GRID 600 次更新，LLaMA 384 次更新，各六次固定 512 验证及一次五条件全量评价。成本表按本轮观测的两步更新、少量验证与生成样本估算，GPU 队列等待单列。LLaMA 估算计入分段退出重载和原生评价权重装载。GRID 评价区间用本轮四用户批和原生八用户批的两种外推，LLaMA 按每条件实测的逐用户生成耗时范围外推，连同评估记录的平均宿主端处理成本。区间表达观测量和外推假设，共驻吞吐需要独立实测。正式安排仍待确认。

## 单卡并发短程测量

[测量方案与复算入口](BENCHMARK.md) 说明收尾验证、1 LLaMA＋2 GRID 以及 8／12／16 GRID。这个一次性 benchmark 使用独立配置、作业和输出目录，完成的权重仅用于此次恢复与评价检查。
