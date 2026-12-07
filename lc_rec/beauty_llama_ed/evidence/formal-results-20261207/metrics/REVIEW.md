# Beauty ED 五条件生成与指标复算

**PASS。** 正式原始输出覆盖同一用户轴上的 **22,363 × 5 = 111,815** 条用户—条件记录、每条 20 个候选，共 **2,236,300** 个候选。独立 CPU 计算得到的 **1,789,040** 个 float64 逐用户指标值、全部首命中排名及 80 个条件汇总值逐项与正式产物相等。正式逐用户 CSV 和 NPZ 的轴、排名与数值也逐项相等，三种最大绝对差均为 **0**。完整 16 项汇总的原始精度见 [正式指标 CSV](capture/official/metrics.csv) 和 [复算结果](recomputed-metrics.json)。

## 分块、接续和版本绑定

- 读取 699 个已提交 chunk 的全部 3,495 个候选流，前 698 块各 32 用户，末块 27 用户。每个原始 JSONL 文本行与对应条件最终合并流逐字节相等。逐块校验成员、顺序、用户轴、计数、记录时长、身份扰动计数、字节数和 SHA-256，核对五个最终流与发布回执。实际 generation attempt 一次、从 chunk 0 启动、完成后没有残留待提交块。全部 chunk 原回执内容、正式产物身份和投影 SHA-256 见 [核验回执](capture/capture-receipt.json)。
- 五份条件 rank 报告绑定同一执行提交 `00693c7b793a5f2e6528159efe1617155bc36e50`、同一训练原回执和同一所选状态 `7a7d41e7468773d49f036ddd9a9303ea488e15bc982c0827afd1e13bfad8ab89`。训练、生成、指标、比较四份完成回执的实际字节哈希与整链终态一致。生成所用 BF16 encoder、固定五物理位置 FP32 decoder、固定 source batch 1、20 beam、无采样、无 decoder self-cache、每 source 复用 cross K/V 的运行口径来自冻结源码和 [实际 runtime](capture/official/generation-runtime.json)。
- 对全部用户从冻结 Beauty catalog、interaction 数据和 V2 replay 核对身份、目标 item/SID、Prompt0 token 摘要、真实最后至多 20 项的历史 token 轴。用 SHA-256 拒绝采样和字典序排列目录逐用户、逐历史 occurrence 独立重建 V2 整数排列，逐条件核对实际 ID 和 forward 边界摘要、mask、真实位置、cache length 及 beam expansion。`Shuffle3a` 与 `Shuffle3b` 的相对排列编号共享同一抽样键，作用 slot 不同。自然恒等的 652 条记录均与对应 Normal 候选全文、分数和排序完全相等。

| 条件 | 目录外候选 | 重复 SID 候选 | 与其他 item 共享 SID 的候选 | 共享 SID 的目标用户 | 输入恒等且预测全等 | 排序后相邻精确同分对 | 单行生成计时合计（s） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 373 | 0 | 1,311 | 46 | — | 0 | 18,483.138 |
| Shuffle2 | 354 | 0 | 1,296 | 46 | 640 | 1 | 18,470.170 |
| Shuffle3a | 386 | 0 | 1,276 | 46 | 6 | 3 | 18,468.494 |
| Shuffle3b | 362 | 0 | 1,288 | 46 | 6 | 1 | 18,464.104 |
| Shuffle4 | 383 | 0 | 1,295 | 46 | 0 | 2 | 18,461.652 |

五条件均核对四个候选 token 的逐位置词表、位置 4 的 EOS、稳定降序和并列次序。组合 SID 可落在目录之外，复算保留其原位并按 CCE 占一个 item rank。目录 12,101 个 item 对应 12,088 个 SID，9 个分组大小为 2，2 个分组大小为 3。对目标的首个命中 SID 明确展开全部潜在 item rank，再按碰撞组大小除权，求出预期 item Recall/NDCG。SID-level Hit/NDCG/MRR 使用 SID rank。生成耗时记录为完整运行 93,045.529 s，单行生成时间求和仅对应逐条件调用，阶段总时钟还覆盖严格加载、持久化和发布。正式 CPU 指标程序本身计时 54.733 s。保存的候选允许验证所有输出约束和重新评分。逐步 logits、beam 淘汰分支与未输出 token 的完整分数未保存。固定 [生成源码](https://github.com/woobowen/recommend/blob/00693c7b793a5f2e6528159efe1617155bc36e50/lc_rec/beauty_llama_ed/generate.py) 与 [正式评分源码](https://github.com/woobowen/recommend/blob/00693c7b793a5f2e6528159efe1617155bc36e50/lc_rec/beauty_llama_ed/independent_metrics.py)。

## 包内复算

[候选投影](capture/candidates.jsonl.gz) 为逐用户 JSONL gzip。每行依次是 `[row_idx, user_id, target_item_id, target_sid, normal_input_token_ids, conditions]`。条件依次为 Normal、Shuffle2、Shuffle3a、Shuffle3b、Shuffle4。每条件位于 `[permutation_ids, candidates, sorted_generation_order, generation_seconds, raw_decoded_overrides]`。候选按真实生成序排列，每个候选为 `[SID_token_0, SID_token_1, SID_token_2, SID_token_3, sequence_score]`，固定 EOS 为 2。JSON 的 score 使用原 float 值的可往返十进制，重建时按相同 SID token 对应关系还原文本，特殊文本写入 overrides。通过 normal token IDs 与每组 permutation ID 恢复每条件实际完整输入。所有 111,815 条重建 JSON 对象均与服务器对应内容逐字段相等，规范化 JSON 的字节也相等。原五份合并流共 742,836,404 B，投影为 31,299,866 B。原流留在 `generation/final/<condition>/predictions.rank0.jsonl`。完整 chunk 体留在 `generation/chunks/`。

[冻结 replay](capture/frozen/inputs.jsonl.gz) 解压后与正式读取的固定 replay 字节哈希相同。目录使用原始 `Beauty.index.json`。`visible-history.csv` 从已验身份的 `Beauty.inter.json` 直接投影每一真实用户的目标与最后至多 20 个可见历史 item。原件路径、大小和哈希位于核验回执。正式逐用户数组和 CSV 均保留用于复算核对，两个编码对应同一组正式数值。独立逐用户数组是下游统计的实际输入，其数值与正式数组完全相等，包内可从同一候选投影重新导出。

在本目录使用已有 Python 3 与 NumPy 运行下列命令。提取脚本只读取正式运行和冻结资产，在新目录生成审核材料。此轮未执行 GPU 生成、训练、resume 或原件写入。

```bash
(cd capture && sha256sum -c ../capture-files.sha256)
python3 -B recompute_metrics.py capture /tmp/beauty-ed-recomputed-metrics.json \
  --arrays /tmp/beauty-ed-recomputed-arrays.npz
```
