# LETTER Beauty A／A′／B／ED 正式比较

模型身份沿用正式方案。A 为历史 causal decoder-only，Normal 复用原双分片。A′ 为执行条件更匹配的 causal decoder-only。B 为历史 SID 双向注意力的 decoder-only。ED 为本轮独立 source encoder 和因果 target decoder。表中百分数均为 CCE 修正后的 item-level 结果。源数据的 `ItemHit` 即 item Recall，`hit`、`ndcg`、`mrr` 为 SID-level。所有指标、模型和条件的全精度原值见 [正式指标](official/metrics.csv)。

## 1. Normal

| 模型 | Recall@5 | Recall@10 | Recall@20 | NDCG@5 | NDCG@10 | NDCG@20 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 4.8853% | 7.0965% | 9.9830% | 3.3062% | 4.0133% | 4.7403% |
| A′ | 4.4538% | 6.6777% | 9.7460% | 3.0854% | 3.7971% | 4.5715% |
| B | 4.1259% | 6.4698% | 9.3190% | 2.7993% | 3.5519% | 4.2691% |
| ED | 3.5252% | 5.5821% | 8.7421% | 2.2803% | 2.9430% | 3.7413% |

ED 对三组对照的六项差均为负，18 项未校正配对 95% 区间均在 0 以下。下表每格依次给出百分点差和相对变化。相对降幅随截点总体收窄。相对 A，Recall@10 的绝对差最大，为 −1.5144 个百分点，NDCG@5 的相对降幅最大，为 −31.03%。在同一 Normal 用户轴和评价协议下，ED 的正常推荐质量有代价。

| ED 减对照 | Recall@5 | Recall@10 | Recall@20 | NDCG@5 | NDCG@10 | NDCG@20 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | -1.3601 pp（-27.84%） | -1.5144 pp（-21.34%） | -1.2409 pp（-12.43%） | -1.0259 pp（-31.03%） | -1.0703 pp（-26.67%） | -0.9990 pp（-21.07%） |
| A′ | -0.9286 pp（-20.85%） | -1.0956 pp（-16.41%） | -1.0039 pp（-10.30%） | -0.8051 pp（-26.09%） | -0.8540 pp（-22.49%） | -0.8301 pp（-18.16%） |
| B | -0.6007 pp（-14.56%） | -0.8876 pp（-13.72%） | -0.5768 pp（-6.19%） | -0.5190 pp（-18.54%） | -0.6089 pp（-17.14%） | -0.5277 pp（-12.36%） |

全精度绝对值、百分点、相对差和配对区间见 [Normal 对照](recomputed/normal_ED_differences-primary.csv)。

## 2. 各模型的扰动相对自身 Normal

下表为 `(Shuffle − 自身 Normal) / 自身 Normal × 100%`。性能保持率等于表中相对变化加 100%，完整绝对值、百分点差、相对变化、保持率和区间见 [六项主指标逐模型表](recomputed/within_model_primary.csv)。全部 16 项对应效应见 [正式差异表](official/effects.csv)。

| 模型 | 条件 | Recall@5 | Recall@10 | Recall@20 | NDCG@5 | NDCG@10 | NDCG@20 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Normal | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| A | shuffle2 | -7.31% | -2.30% | -1.59% | -9.15% | -5.82% | -4.92% |
| A | shuffle3a | -47.64% | -37.30% | -34.49% | -50.10% | -43.76% | -41.35% |
| A | shuffle3b | -24.97% | -20.04% | -14.85% | -29.32% | -25.61% | -22.00% |
| A | shuffle4 | -59.60% | -54.88% | -50.06% | -64.01% | -60.56% | -57.12% |
| A′ | Normal | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| A′ | shuffle2 | -7.83% | -4.58% | -3.26% | -8.17% | -6.21% | -5.26% |
| A′ | shuffle3a | -37.15% | -31.66% | -30.72% | -40.60% | -36.73% | -35.41% |
| A′ | shuffle3b | -15.39% | -10.59% | -10.77% | -19.54% | -16.00% | -15.21% |
| A′ | shuffle4 | -45.58% | -41.21% | -39.08% | -51.78% | -48.08% | -45.81% |
| B | Normal | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| B | shuffle2 | -1.88% | -1.65% | +0.10% | -2.17% | -2.02% | -0.99% |
| B | shuffle3a | -6.11% | -2.58% | -1.48% | -7.20% | -5.06% | -4.12% |
| B | shuffle3b | -4.95% | -3.44% | -1.26% | -5.23% | -4.30% | -2.99% |
| B | shuffle4 | -7.51% | -5.62% | -2.67% | -9.40% | -7.96% | -6.00% |
| ED | Normal | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| ED | shuffle2 | +0.17% | +0.83% | +0.00% | -0.26% | +0.11% | -0.31% |
| ED | shuffle3a | -0.25% | +1.09% | -0.20% | -0.15% | +0.46% | -0.25% |
| ED | shuffle3b | -1.63% | +0.80% | +0.10% | -0.78% | +0.37% | -0.01% |
| ED | shuffle4 | -2.41% | +1.34% | +0.08% | -1.00% | +0.74% | +0.02% |

ED 的 24 个主指标扰动变化区间均包含 0。点估计有升有降，最大降幅为 Shuffle4 的 Recall@5，相对下降 2.41%。A、A′ 的四种扰动在六项主指标上均下降，Shuffle4 降幅最大，Shuffle3a 的降幅大于 Shuffle3b。B 总体介于两组 causal decoder-only 与 ED 之间，Shuffle2 的 Recall@20 略升。

## 3. 扰动敏感性与绝对性能

ED 相对 A、A′ 的 24 项主指标差中差均为正。A 的 Shuffle2 Recall@20 区间包含 0，其余 23 项区间在 0 以上。A′ 的 24 项区间均在 0 以上。相对 B，Shuffle4 的六项差中差区间均在 0 以上，Shuffle2、Shuffle3a、Shuffle3b 分别有 2、5、4 项。ED 的 Shuffle2 Recall@20 相对变化为 0，B 为 +0.096%，对应差中差区间包含 0。

跨模型绝对结果补充了这个区别。ED 在 Shuffle3a 和 Shuffle4 对 A、A′ 的六项主指标均更高，24 个区间均在 0 以上。Shuffle2 的 ED 六项均低于 A 和 A′。Shuffle3b 呈混合结果，ED 的 Recall@20 点估计略高于 A、A′，相应区间包含 0。B 在五条件所有六项绝对主指标上均高于 ED，30 个区间均在 0 以下（差为 ED 减 B）。

Shuffle4 的 ED Recall@20 为 8.7488%，NDCG@20 为 3.7420%。相对 A 的绝对差分别为 +3.7629 和 +1.7095 个百分点，相对 A′ 为 +2.8112 和 +1.2646 个百分点，相对 B 为 −0.3212 和 −0.2708 个百分点。ED 对 A、A′ 的鲁棒性优势同时表现为强扰动下绝对指标改善。对 B，本次 ED 的更小降幅伴随更低的绝对推荐指标。

## 4. 用户级配对统计与独立验证

差中差按 `(ED_shuffle − ED_normal) − (对照_shuffle − 对照_normal)` 计算。全部模型和条件共享同一固定 22,363 人轴和每轮有放回用户索引。实际重建 NumPy PCG64 seed 20261113 的 5,000 次抽样，重建索引按 little-endian int64 序列计算的 SHA-256 为 `2c3905c7666c8639a02c2836cf34217c6d49d0753de1a25f81cec5c1bd2b031d`。区间取线性插值的 2.5%、97.5% 百分位。报告采用未经多指标校正的区间，解释范围为固定训练状态与固定扰动实例下的用户抽样，不覆盖训练 seed 或扰动 seed 的变化。

`/root/stats` 直接读取正式 `comparisons.py`、两个已发布历史结果的完整候选原件与固定身份、正式点估计和配对输出。CPU 脚本对三个历史模型全部 335,445 条用户—条件记录及 6,708,900 个候选验证原始 SHA-256、目标、SID、候选顺序和分数，从投影独立复算三个模型全部 5,367,120 个指标值，与正式历史值逐项完全一致。本轮 ED 用另一个独立复算程序产生的全部用户矩阵，逐值与原正式 ED 矩阵一致。四模型的 320 个全精度点估计最大绝对误差为 `1.388e-17`、1,600,000 个 bootstrap 均值最大绝对误差 `2.915e-16`，944 行效应全部复核，区间端点最大绝对误差 `2.325e-16`。A／A′／B 的非 padding Prompt0 token 摘要在共同用户、共同条件内逐项一致，也逐项匹配已对 ED 真实输入验证过的 V2 冻结 replay。全量检查与数值误差见 [独立复核回执](recomputed/statistics-audit.json)。

在解包根目录先按本包指标复算说明生成 ED 独立 `arrays.npz`。以下命令使用 Python 3 与 NumPy。

```bash
OPENBLAS_NUM_THREADS=2 python3 -B comparison/audit_statistics.py \
  --comparison comparison \
  --ed-formal-arrays metrics/capture/official/arrays.npz \
  --ed-recomputed-arrays /path/to/recomputed-ed-for-stats.npz \
  --beauty-index metrics/capture/frozen/Beauty.index.json \
  --verified-ed-replay metrics/capture/frozen/inputs.jsonl.gz \
  --output /path/to/new-statistics-audit
```

`historical/candidates/*.npz` 按原 `row_idx` 保留用户、目标物品及 canonical SID，五个有效生成 token（包含 EOS）、float64 分数、原候选顺序对应的稳定排序以及输入摘要。原文中的重复 prompt、EOS 后 padding 和不用于评分的调试字段由 [投影程序](project_historical.py) 校验并省略。逐候选投影无需重新生成。历史 A 从已验收的原始 ZIP 读取两片 Normal 与四个扰动分片。A′ 从原服务器终态传输归档读取五条件。B 通过只读进程读取原服务器合并候选。各投影内的 `source_receipts` 保留路径、原字节数、记录数及哈希，并与先前正式结果核对。

- A 的研究来源为 `6e1b211d9c37f358c43b1540b40b17f6703150d2`，扰动正式执行快照为 `1182dfd914c20bd3dc11786587eae6879fba6b9d`。 [A 冻结结果](https://github.com/woobowen/recommend/tree/6212bb302ff4f8db87232ca1e7993f411961eac9/lc_rec/shuffle/results/v2-a0-beauty-letter/final-r0)
- A′ 执行提交为 `63682a62453219029f04919bac24a440baea1c0e`，B 为 `f35a06132c9a969b04b782f8d98f32de966da947`。A′/B 原全量数组的固定 SHA-256 为 `f2931c434b3e3aa1276f9bc690788d8062b0e2ab52b83ce4b27b7cb9a8c0ccb4`。 [历史 A′/B 核验包](https://github.com/woobowen/recommend/releases/tag/letter-beauty-aprime-b-final-review-20261201)
- ED 冻结执行提交为 `00693c7b793a5f2e6528159efe1617155bc36e50`。本轮正式比较的 [原产物清单](official/completion.json) 给出完整指标、所有差异与每一抽样结果的文件身份。 [正式比较源码](https://github.com/woobowen/recommend/blob/00693c7b793a5f2e6528159efe1617155bc36e50/lc_rec/beauty_llama_ed/comparisons.py)

## 5. 研究结论边界

固定 Beauty 实例的结果支持该 ED 实现削弱对历史 SID 顺序的敏感性，证据对 A、A′ 在四种扰动上最一致。相对 B 的增益受指标和扰动条件影响，在 Shuffle4 最一致。ED 除了改变历史可见性，还引入独立编码、cross-attention 和参数及计算路径变化。ED 与 A′/B 的优化器执行与推理数值路径不同。ED 的验证尾批只计真实样本，历史 A′/B 保留旧聚合口径，留存原件无法确定该差异是否影响历史最佳 checkpoint。ED 的正式固定五位置 FP32 decoder 是验收过的替代路径，退役的 decoder self-cache 仍未修复。保留 RoPE 的双向编码仍能表达位置。本次是单训练 seed 和固定 V2 扰动，无法确定跨 seed 稳定性或把观测差异单独归因于架构。实施和复算通过、观测到的现象、可推广的架构因果命题分别有各自的证据范围。
