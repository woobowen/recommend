# 八项 IPA 非作者审核

独立复核由本轮只读审核代理 `/root/review` 执行。审核代理未参与实验执行器、目标函数和模型适配代码编写。历史来源按 Git 对象原文检查，实验 E 的证据只用于确定源协议、资产与预计成本。

## 研究公式与候选策略

通过 new-server 既有 GRID Python 在 CPU 上执行 [review_checks.py](review_checks.py)。LLaMA r0 实际部署 `bec2ccaab7f4a50793f9f22d7978513fd2dcabae` 和 GRID r0 实际部署 `60dbe44b584a8912d8fb979e96e6f16281e69673` 均通过。两份目标函数 SHA-256 分别为 `daefba30cebe6ac67e814cc6750de90d9a730d977ebe962e9f3858c89bb28ced` 和 `5ca5cd32df85451c585c6b94ce9f2212a474f468d51fee75b32c90f43f1b6d90`。两个版本的目标公式一致，GRID 部署额外复用逐 rollout 的历史编码。

| 独立检查 | 实测 |
| --- | --- |
| 分数、中心化与有效性 | 对含 7 种完整 SID 的 343 个有序三候选组，使用 Python 有理数计算独立期望。2,744 次方法调用逐项匹配，覆盖八方法、exact、全零、部分正确、无效候选和重复权重。 |
| 局部系数 | 每个组通过 QU 全零与 QLU 全零双向等价、QLU 第四列 exact 中心化。PLU 对同总奖励不同正确位置的候选保留非零系数。 |
| 分块与梯度 | 以 B=3、G=20、chunk=5、4 个位置构建独立计算图。用显式符号条件选择 clip 分支，使用 `torch.nn.functional.kl_div` 计算参考值。actor、KL 及当前 logits 梯度在绝对误差 1e−13 内一致，old/reference/coeff 无梯度，ratio 日志张量无梯度。 |
| 训练 beam | 两动作、宽 2、依赖自身前缀的四步 fixture 与独立逐层枚举和裁剪完全匹配。得到 `[[11, 12, 15, 16], [11, 12, 15, 17]]`，后一位的条件 log-prob 分别为 −0.5936496257781982 和 −0.8036496639251709。 |

共享训练入口按整组生成并记下逐候选 old log-prob、exact/valid、部分奖励以及实际 actor 系数，然后才计算 candidate chunk。actor 和 forward KL 都用统一的 B×G×4 分母。LLaMA 的 reference storage 切换封闭在无梯度 scope，完成切换恢复后才构造当前策略的梯度图。源代码中的每方法重置 B0、重建优化器与 RNG，以及从 step 1 文件复核参数、Adam 状态、学习率、Torch/Python/NumPy/候选随机状态及数据游标，在真实日志取得后进一步对照。

```bash
CUDA_VISIBLE_DEVICES="" /data/bwwu/envs/grid-20261009-e61baf3/bin/python -B \
  -m experiments.ipa_eight.review_checks
```

组记录复算可追加具体方法输出目录和 `--catalog <该单元冻结全量 SID JSON>`。追加 `--with-evaluations` 后复算五条件逐用户指标和扰动，独立调用 SHA-256 与排列索引确定实际换位，再以原生单条分数和相关性检查指标。对历史直接读取的 E r2 原始输出已核对 40 条 GRID 及 20 条 LETTER 条件×用户记录。该历史验证用于确认复算程序。

## 历史资产配对

- 十个可定位 GRID 单元的历史有效配置和 stage 记录，逐个与 `grid_units.json` 固定 Git 提交中的原文件比较字节，全部一致。单元使用分属各框架的独立 checkpoint。
- 对九个有独立运行输入清单的单元，逐文件核对相对路径与 SHA-256。原清单与 `grid_axes.json` 一致，分别覆盖 Beauty 549、Toys 480、原生 Instruments 3 个 TFRecord 分片及对应 SID。Instruments 普通 ED 源于 main 的原始资产 manifest 和正式 6100 结果。两条 Instruments 的商品/用户轴不同。
- Beauty 普通 ED 42/43 的源 stage 是两次独立训练。最优步 6500/7600，权重 SHA-256 前缀 `177e56c9` / `740d6c6f`。相同 Beauty SID SHA-256 前缀 `d41adcfb`。Toys 普通 ED 6400、decoder-only 6300、causal ED 7000 使用已存 Toys SID `c6d516be` 及同一划分。
- 架构首发和 Follow-up 只发布 Beauty 两个改架构的 seed 42。公开的改架构 seed 43 为 Instruments。new-server 下对已知 bwwu 资产、工作树与审核归档目录做定向只读路径检索，未定位合格的两个 Beauty 第二 B0。历史 /home/jcy 与 /data/jcy 路径在本连接中不存在。当前证据支持保留这 16 格为资产阻塞，已有发布与本连接覆盖之外的保管范围仍待确认。
- LETTER A0 seed 42 的原始终态选模记录与 B0 指向 8240，均绑定 adapter SHA-256 `f4651c5c6e6ed841cd3384c0c8ebfab30880e94597e515ffa21916b876001ed5`。new-server 现场确认两处 checkpoint/adapter 目录与所需载荷存在。原冻结 CPU 证据记录 9,922 items、24,772 test users 和 9,897 unique SIDs。A0 actor 的 150/256/256/256 支持来自发布 tokenizer/SID，原生评分仍使用包含 EOS 的 BF16 评价和 CCE 权重口径。

## 源码适配核查

- 与首发 Beauty、Instruments 和后来 Toys 的冻结模型文件逐个比较。单向 ED 实际 hook 源码三份一致，SHA-256 为 `22284cfc1c8818e74c39aafad83721f0f0ddbaa147841d58d9cb40210dd4dff4`。hook 在 T5 编码器第 0 块对历史 SID token 施加未来遮挡，后续层复用含 mask 的位置 bias，原 decoder 和 cross-attention 在同一模型里。小 GRID decoder-only 原生源文件在三域中只有无用户嵌入限制的报错字符串差异。训练候选的 `_sequence` 继续使用 history/SEP/PRED 与候选前三位，原生生成沿用对应 cache 路径。
- GRID Normal、S3a、S4 的层身份 lookup 和 embedding gather 继续使用冻结 ProtocolMixin。S2、S3b 的固定前缀和独立 hash key 在新适配中明确继承。LETTER V2 用 token 级组内置换，seed 42 与正式 V2 源码匹配。五条件的 identity 均可保留。
- 审核发现最初 GRID 路线检查数据目录存在性时，枚举训练、验证和测试三类目录，遗漏 Beauty 与 Toys 清单各 24 个 `items/` 分片。GRID r0 用清单中的全部目录检查，并已用 Beauty 真实数据验证通过。另要求把逐 token 比率的重放容差提升为验收项以及明确不可执行的缺失 B0 错误，主控已在 r0 配置中落实。
- GRID r0 两个实际 Beauty B0 在 CPU 独立只读检查中分别严格恢复 177 个 state keys。三条验证历史长度为 3、6、20。共享训练 beam 缓存与独立前缀重放的最大 log-prob 差为 1.91e−6，替换 gold target 的 logits 差为 0，改候选第三码时前三次预测保持原值。原生生成均给出 `[1,10,4]`。改同一商品内第二个 SID token 后，普通 ED 的第一 encoder 位置差为 0.06551，单向 ED 为 0，两者第二位置均有变化且 decoder cross-attention 均存在。两套 reference digest 一致。原始复核输出为交付包中的 `grid-independent-replay-60dbe44.jsonl`。
- 对本轮 CPU 前置的 Beauty ED42、Beauty causal ED42、原生 Instruments ED42 各 15 条条件×用户生成记录逐条复算。原顺序和四种扰动使用同一用户、历史和目标。实际 hash 选出的排列、全目录有效性、现存原生排序产生的 Recall/NDCG 和聚合值全部一致。独立复算回执及原始记录 SHA-256 在 `grid-preflight-independent-evaluation.jsonl`。原生 Instruments 报告的实际已读测试输入行数为 27,530，此前置只生成验证样本。

## 实际运行核查

### LLaMA r0

**八个 LLaMA 配置通过独立运行证据复核。** 已重新校验终态归档 218 个原始成员的字节数和 SHA-256，并独立检查运行目录中的 64 组、1,280 个候选的 exact、valid、重复、部分奖励和 actor 系数。16 次完整更新的 old/current 比率最大差异均为 0。六种采样法在 step 1 的四个窗口中逐项共享同一候选及 old log-prob。两个 beam 方法在同一步共享另一组候选，四步累积 log-prob 顺序符合搜索规则。八法第一步 gold NTP 完全相同。该检查支持公平起点和候选策略、奖励或局部系数的实际区分。

两步均使用绑定的 LETTER A0 seed 42 best 8240。每种方法的 step 1 真实恢复回执均核对参数、优化器、LR、全部 RNG 和数据游标，再消耗冻结排程的第二批四个训练窗口。八种方法分别有 450 个可训练张量产生梯度并更新，291 个冻结张量的版本检查保持一致，冻结梯度为空，完整 reference digest 在各方法前后相同。16 个 checkpoint 的路径与原始 SHA 回执相符，独立 SSH 逐个 `stat` 的总大小为 55,622,886,384 B。

独立复算八种方法全部 160 条条件×验证用户记录及 3,200 条原生 beam 输出。四用户的原行号、历史、目标与恢复后的原始 prompt token、mask 均对回冻结轴。每个 Shuffle 的排列重新用 LETTER V2 原 hash 公式计算。每个候选的四码和 EOS 逐项核对。复算的 HIT/NDCG/MRR 和 collision-aware ItemHit/ItemNDCG 与日志一致。样本共出现 24 个碰撞目录候选，验证目标均无碰撞。记录支持本次生成和指标口径验收。

实际 job `ipa-eight-llama-20261209-r0` 在物理 GPU UUID `GPU-dfff0e95-1db6-e2f4-3431-55bb852fa0ae` 上总耗时 5,729.14 s。训练子进程和八个原生评价子进程都退出 0，队列无失败。Runner 实际终态为 `WORKERS_TERMINATED`。leader 退出后有一个仅本任务身份标记的残留进程，runner 发送 SIGTERM，随后再次扫描证实进程组为空。证据复核以完整阶段退出和原始结果为依据，终态标签保留。

| 方法 | 第 1／2 次更新秒 | 两步 valid／160 | 两步 exact | 重复 | 零系数组／8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PU | 249.05／253.59 | 146 | 1 | 1 | 3 |
| QU | 247.28／253.62 | 146 | 1 | 1 | 4 |
| Beam-QU | 224.43／218.62 | 160 | 1 | 0 | 5 |
| Beam-PU | 224.53／222.70 | 160 | 1 | 0 | 3 |
| PF | 240.04／244.29 | 148 | 1 | 2 | 3 |
| QF | 240.09／244.08 | 147 | 1 | 2 | 4 |
| PLU | 239.83／244.89 | 147 | 1 | 1 | 3 |
| QLU | 240.37／245.15 | 144 | 1 | 1 | 4 |

该次 GPU 板级采样峰值为 23,522 MiB，峰值 PyTorch reserved 为 24,148,705,280 B。分方法权重保存 29.12–31.00 s，恢复 7.74–8.11 s，BF16 原生评价加载 117.84–119.39 s，五条件小样本读出 14.32–14.47 s。采样与 beam 本轮实际耗时有差异。两步的成本统计与短窗口候选特征绑定，正式运行外推另列。证据入口为交付包中的 `llama-terminal-independent-review.json` 与 `llama-terminal-independent-receipts.json`。

PU 第一步提供可核的部分奖励例子。该步 exact 0，valid 75，三个组有非零 actor 系数。actor 标量约 5.59e−10，一处实测 `down_proj.lora_B` 的 actor 梯度范数约 6.84e−4。四条源 `candidates.jsonl` 记录的 SHA-256 为 `a35147cb94740e69286b3da7cfa358b4b80024580c69508975a864455c9b56a6`。分项梯度结论限于探针所测窗口和张量。

### GRID r0

**十个 B0 的八十个 GRID 配置均通过独立运行证据复核。** 重新校验归档 1,557 个成员的字节数和 SHA-256。十个训练子进程均退出 0，队列无失败，runner `SUCCEEDED` 且进程组清理得到确认。逐单元核对实际 checkpoint step 和 SHA、完整 SID 目录和对应原始分片哈希。原生 Instruments 的 10,611 商品、原始 item 映射和三份分片与 LETTER 分别绑定。Beauty ED42/43 使用不同权重、同一 SID。Toys 三种框架复用同一 11,924 商品目录和原分片，并分别使用本框架权重。

- 独立复算全部 2,560 个训练组、25,600 条四码候选的 exact、valid、重复、奖励与 actor 系数。实测总体 valid 24,306，重复出现次数 2,040。Beam 的宽度、唯一路径和排序与四步条件分数一致。每个 B0 的六个采样配置第一步沿用同一抽样组，两个 beam 配置第一步共享另一组候选。各 B0 用相同的预先排程起点覆盖 1 到 29 项历史。
- 所有 160 次更新的旧策略比率重放均通过。最大绝对比率差为 0.005085，出现在 Toys decoder-only 的 PF，低于实际采用的 0.01 容差。每种方法在 step 1 落盘后完成参数、优化器、LR、RNG 和窗口游标恢复，再消耗独立登记的 step 2 批。独立核对 160 个 checkpoint 持久文件的实际大小，合计 24,787,105,152 B。每个配置中有 105 至 127 个张量变化，对应原生计算路径。reference digest 前后保持一致，冻结 reference 的梯度为空。
- 独立核对全部 1,600 条条件×用户结果和 16,000 条原生评价 beam 候选。重新计算各路的固定 Seed 2026 置换、目录有效性、原生 Recall/NDCG 和分母。每个配置的五条件用同四个验证用户，且同 B0 下八种方法共同使用这些用户、历史、目标和相同实际置换。Normal 验证与五条件 Normal 原始文件逐字节一致。
- 在 native Instruments decoder-only 的第一步窗口 157408，PU/PLU 共用的十候选奖励都为 0.25。PU 整组 actor 系数为零，PLU 一条候选在位置 1 和 4 上约为 +0.9 和 −0.9，其余九条分别为 −0.1 和 +0.1。该真实样本检验了相同总奖励下的位置区分，所述结论限于系数。逐组核对首步全部 160 个 QU/QLU 配对组，零组等价及 QLU 第四列恒等式成立。
- 从取得物理卡到队列结束实际 1,158.15 s，另有等候 LLaMA 完成的 5,277.86 s。单步实测 3.61–5.17 s，GPU 板级采样峰值 1,246 MiB，PyTorch reserved 峰值 754,974,720 B。各路线、方法的实测和正式预算推算见矩阵及阶段原始记录。

独立复核回执为 `grid-terminal-independent-review.json` 和 `grid-terminal-independent-receipts.json`。本轮合计 88 个可执行配置有完整预跑证据。Beauty causal ED 和小 GRID decoder-only 的第二独立 B0 仍未取得，共 16 格资产依赖阻塞。已有证据覆盖本次预跑的实现语义及可执行性，正式多轮训练效果、全量测试和未来同卡布局待独立实测。网页 GPT 二次审核待进行。
