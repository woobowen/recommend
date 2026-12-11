# LETTER Instruments A0 B0 五条件对照

本轮复用 seed 42 的原始 A0 LLaMA-7B best step 8240。原训练作业 `letter-a0-20261112-normal-det-seed42-r0` 运行四轮、8,240 次更新，按最小全量验证 loss 选中 step 8240，验证 loss 为 `1.5409067869186401`。加载的 adapter SHA-256 为 `f4651c5c6e6ed841cd3384c0c8ebfab30880e94597e515ffa21916b876001ed5`。本轮读取服务器 Normal 原始 rank 回执，以及归档中四个 Shuffle 条件的正式加载回执，核对它们与 E-LLaMA 实际使用的 B0 身份。 [原始 A0 Normal 终审与运行证据](https://github.com/woobowen/recommend/blob/47eb914f3e03cb727cb8d88a3a648faaa5eb7254/lc_rec/letter/A0_NORMAL_FINAL_REVIEW_ENTRY.md)

| 条件 | 用户数 | 原始生成 | 运行快照 |
| --- | ---: | --- | --- |
| Normal | 24,772 | 原 A0 作业 `letter-a0-20261112-normal-det-seed42-r0` 的两分片，各 12,386 用户 | `4c6a83d9ba42dc2fe737792759e410ef1874da76` |
| S2 | 24,772 | `letter-a0-20261112-v2-20261120-gpu-formal-shuffle2-r0` | `e2f54ebd2d7709821de1071693f91644f5ed9a30` |
| S3a | 24,772 | `letter-a0-20261112-v2-20261120-gpu-formal-shuffle3a-r0` | 同上 |
| S3b | 24,772 | `letter-a0-20261112-v2-20261120-gpu-formal-shuffle3b-r0` | 同上 |
| S4 | 24,772 | `letter-a0-20261112-v2-20261120-gpu-formal-shuffle4-r0` | 同上 |

五条件同属既有系列 `letter-a0-20261112-v2-20261120-group-series-r0` 的最终比较。该系列复用 Normal 的已保存预测，统一以十六项指标整理五条件。原始 Normal 四项指标与该系列共通的两个 Hit 值完全一致，两个 NDCG 的最大绝对差为约 4.3×10⁻¹⁶。比较沿用该系列已审的十六项指标，保留完整原始精度。 [正式系列及运行入口](https://github.com/woobowen/recommend/tree/47eb914f3e03cb727cb8d88a3a648faaa5eb7254/lc_rec/shuffle/results/v2-a0-instruments/final-20261121) · [五条件完整精度](https://github.com/woobowen/recommend/blob/47eb914f3e03cb727cb8d88a3a648faaa5eb7254/lc_rec/shuffle/results/v2-a0-instruments/final-20261121/metrics.csv)

## 本轮非作者复核

- 服务器五份已保存 CPU 评价 `summary.json` 与固定 GitHub 文件逐字节一致。基座 revision `4782ad278652c7c71b72204d462d6d01eaaf7549`、LETTER Instruments index/inter/item、全套 adapter/tokenizer 文件 SHA-256、原生 scorer、Shuffle V2 代码、官方 CCE 代码均与 E 实际生效回执逐项匹配。原 B0 的 450 个保存 adapter 张量为 BF16。原 B0 与 E 的推理加载精度均为 448 个 FP32 LoRA 与两个 BF16 完整 embedding/head，基座均为非量化 BF16。两者使用各自的有效模型参数。
- 原 B0 与 E 均为 Prompt 0、历史长度至多 20、每用户 beam 20 且返回 20、保留原 score 稳定降序、`filter_items=False`。Shuffle V2 seed 42 对已验证历史 item occurrence 内的槽位做均匀置换，允许恒等。S2、S3a、S3b、S4 分别作用于 3/4、1/2/3、2/3/4、1/2/3/4 位。相同用户和历史位置的 S3a、S3b 共用相对排列。
- 从原 B0 已发布全量投影独立复算五条件的 2,477,200 条候选、全部 16 项指标、合法性／碰撞／重复统计。五条件指标最大绝对差为 `1.3877787807814457e-17`。每条件 122 名用户目标位于碰撞 SID 组。SID Hit 按完整 SID 判定，ItemHit 与 ItemNDCG 按官方 CCE 扩展碰撞组并分摊目标信用。
- 将 B0 全量投影与 E 的实际测试输出按原用户序逐条配对。123,860 个条件–用户的用户 ID、目标 item ID、目标 SID 和输入 token IDs 全相等，E attention mask 与原 B0 单例 batch 已验证的非填充长度相符。B0 的 Normal 来自原双 rank 运行，四个 Shuffle 来自单卡单 rank。E 评价按 canonical row 次序单卡运行，逐用户一一配对。证据覆盖现存输出，推理没有重跑。

[本轮 B0 全精度结果](b0-metrics.csv) · [本轮逐项复算回执](baseline-audit.json) · [原数据投影清单](https://github.com/woobowen/recommend/blob/47eb914f3e03cb727cb8d88a3a648faaa5eb7254/lc_rec/shuffle/results/v2-a0-instruments/final-20261121/review-export-manifest.json)

## 审核包内复算

解包后在根目录用本地 Python 3.11+ 和 NumPy 运行下列命令。本轮使用 NumPy 1.26.4。

```sh
python3 -B baseline/check_b0.py --assets-root e/raw/inputs \
  --e-test-projection e/predictions/letter.jsonl.gz > b0-recheck.json
```

`baseline/projection/` 收录服务器 `/data/bwwu/lc-rec/letter-shuffle-v2-20261120/cpu-review-export-r0/` 已有投影的候选字典、完整序列分数、候选原顺序与排序、相关性、原分片行号和输入 token 数组。index/inter 公用于 `e/raw/inputs/`。原投影中用于先前 prefill 审核和 bootstrap 的额外字段仍由原交付保存。本轮投影的收录字段逐件与原清单比较 SHA-256 和大小。原始候选文件路径、精确样本数、字节数与 SHA-256 见原清单的 `research_prediction_sources`。 [原投影及生成器所在 Release](https://github.com/woobowen/recommend/releases/tag/letter-instruments-llama-b-final-results-review-20261203)

`baseline/historical/` 保留固定发布的必要原文和已完成的非作者审查。该目录的 `git-source-manifest.json` 记录每个已纳入文件的提交、仓库路径和 SHA-256。 `baseline/server/` 保存本次新读的轻量服务器原件。E 与 B0 历史输出留在各自目录。运行代码的固定版本及源分片身份可从回执复核。
