# LETTER Beauty LLaMA-7B 历史 SID 双向注意力 B 正式结果

**B 已完成正式训练、选模、五条件全量生成、CPU 评价及网页二审。A′ 尚未运行，整体研究状态为 PARTIAL。**

## 正式运行与选模

- 唯一正式 attempt 1，job ID `letter-beauty-v2-history-attn-formal-b-letter-beauty-final-20261127-r1`。2026-11-29 美东 05:25:09 结束，总墙钟 36 小时 53 分 16 秒，runner `SUCCEEDED`、退出码 0，进程组清收通过。 [完工标记](complete.json) · [终态](runner-status.json) · [清收](runner-cleanup.json)
- 实际冻结快照为 `f35a06132c9a969b04b782f8d98f32de966da947`。单卡 RTX 4090，seed 42，4 epoch、8,214 optimizer updates，micro-batch 8、梯度累积 8、有效 batch 64。BF16 efficient SDPA 训练，增加有效历史 SID token 间的双向边，答案继续自回归。 [冻结源码](https://github.com/woobowen/recommend/tree/f35a06132c9a969b04b782f8d98f32de966da947/lc_rec/beauty_history_attention) · [原启动与正式计划](../formal-launch-20261127/README.md)
- 四次完整验证的 step 和 loss 依次为 2,053 → 2.059454441071，4,107 → 1.777486801147，6,160 → 1.676411628723，8,214 → 1.683347463608。选择最低 loss 的 **step 6,160**，严格重载后导出，逐张量一致性检查通过。 [训练交接](training-result.json) · [选模原件](best-selection.json)

## 正式五条件指标

各条件使用同一 B adapter 和原生 eager，20 beams、20 returns。每条件 22,363 名 Beauty 用户，完整覆盖 111,815 条用户－条件记录和 2,236,300 个原始候选。下表是比例，CSV 保留全部精度。 [原始指标](metrics.csv) · [相对 Normal 的绝对与相对变化](changes_from_normal.csv) · [配对区间](paired.csv)

| 指标 | Normal | Shuffle2 | Shuffle3a | Shuffle3b | Shuffle4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| hit@1 | 0.0146671 | 0.0140410 | 0.0126548 | 0.0136386 | 0.0122524 |
| hit@5 | 0.0414077 | 0.0406028 | 0.0388588 | 0.0393954 | 0.0382328 |
| hit@10 | 0.0648840 | 0.0636766 | 0.0631400 | 0.0625587 | 0.0611725 |
| hit@20 | 0.0935027 | 0.0935027 | 0.0922506 | 0.0923847 | 0.0910432 |
| ndcg@5 | 0.0281631 | 0.0275481 | 0.0261125 | 0.0267013 | 0.0254672 |
| ndcg@10 | 0.0357003 | 0.0349447 | 0.0338528 | 0.0341348 | 0.0328118 |
| ndcg@20 | 0.0429052 | 0.0424628 | 0.0411439 | 0.0416277 | 0.0403032 |
| mrr@5 | 0.0238258 | 0.0232691 | 0.0219209 | 0.0225395 | 0.0212792 |
| mrr@10 | 0.0269036 | 0.0262831 | 0.0250494 | 0.0255731 | 0.0242664 |
| mrr@20 | 0.0288648 | 0.0283344 | 0.0270148 | 0.0276053 | 0.0262908 |
| ItemHit@5 | 0.0412586 | 0.0404835 | 0.0387396 | 0.0392166 | 0.0381583 |
| ItemHit@10 | 0.0646976 | 0.0636319 | 0.0630282 | 0.0624693 | 0.0610607 |
| ItemHit@20 | 0.0931896 | 0.0932791 | 0.0918109 | 0.0920121 | 0.0907004 |
| ItemNDCG@5 | 0.0279925 | 0.0273841 | 0.0259763 | 0.0265285 | 0.0253603 |
| ItemNDCG@10 | 0.0355193 | 0.0348001 | 0.0337212 | 0.0339920 | 0.0326936 |
| ItemNDCG@20 | 0.0426905 | 0.0422658 | 0.0409304 | 0.0414128 | 0.0401280 |

Hit@10 与 NDCG@10 在四个 Shuffle 条件下的点估计均低于本组 Normal，Shuffle4 的降幅最大。这些结果描述已固定的单个 B 模型。A′ 提供严格 mask 归因所需的对照，旧 A 保留为历史参考。

## 数据轴与审核

正式 CPU 评价配置的 `user_axis` 文本误写了 `Instruments.inter.json`。实际数据文件为 `Beauty/Beauty.inter.json`。从该文件计算的 22,363 名用户顺序 SHA-256 为 `7430079e2b917dfa5e4bb8ead2702fb6c622fb48ffb684dd2889780f9480af7f`，与生成、五个评价条件及配对汇总全部一致。历史运行配置原件保留。 [数据轴核查](beauty-axis-check.json)

Codex 非作者复核从保存的逐用户指标完成 80 项绝对指标及 80 项配对点估计重汇总，并从存档 draws 重算 160 个区间端点。原始脚本与执行输出在已审 ZIP 的 `verification/`。网页 GPT 随后独立复核了所有 ZIP 成员、全量记录和候选、80 项汇总与完整 5,000 次配对 bootstrap，结论由用户在本次收尾授权中传达。 [非作者复核](nonauthor-review.md) · [复算机器记录](nonauthor-reaggregation.json) · [网页二审回执](web-second-review.json)

## 原始产物取得方式

用户控制的最终审核 ZIP 为 `LETTER_Beauty_LLaMA_B_formal_results_review_20261129.zip`，**166,245,622 字节**，包外 SHA-256 `eaaf14343754eff39ad70edb97d2947a1a9c166499f7a898cd593313a449e531`。可在交付时的 WSL 工作目录 `/home/addaswsw/recommend/` 打开。ZIP 含原始五条件预测、逐用户指标、完整配对结果与抽样均值、训练日志、冻结实现和审核原件。本目录中的原件与 ZIP 成员逐字节对应。 [文件映射](reviewed-archive-members.json)

已有服务器权限的复核者可经项目既有 SSH 连接访问 `new-server`。正式结果根为 `/data/bwwu/lc-rec/beauty-history-attention-20261127/formal-b-letter-beauty-final-20261127`。相对该目录的原件位置如下。

| 内容 | 位置 |
| --- | --- |
| 五条件合并预测及分块原件 | `generation/final/<condition>/predictions.rank0.jsonl`、`generation/chunks/` |
| 每用户指标、配对数据、评价有效配置 | `attempt-r1/metrics/<condition>/primary/`、`attempt-r1/metrics/paired/`、`attempt-r1/metrics/evaluation-config.json` |
| adapter、checkpoint、训练日志 | `training-r1/best_adapter/`、`training-r1/checkpoint-6160/`、`training-r1/checkpoint-8214/`、`training-r1/events.rank0.jsonl` |
| 各阶段实际执行记录 | `attempt-r1/` 中的各阶段 `*-execution.json`、`stage.json` |

runner 请求、状态和原始工作日志位于 `/home/bwwu/grid-audits/sid-extensions-p0/jobs/letter-beauty-v2-history-attn-formal-b-letter-beauty-final-20261127-r1/`。完整预测及评价成员的原哈希见完成回执。 [预测完成回执](prediction-completion.json) · [评价完成回执](evaluation-completion.json)

## 2026-12-07 取回终态原件

[服务器原件字节清单](terminal-originals/MANIFEST.json)将本目录新增的历史作业终态和执行记录关联到服务器原路径、文件 SHA-256 与本分支已有同字节材料。日志为历史作业输出，本次读取与发布发生于 2026-12-07。
