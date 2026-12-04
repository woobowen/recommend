# LETTER Beauty LLaMA ED 正式前收尾核心审核包

[当前报告](evidence/closeout-20261204/FINAL_REPORT.md)给出验收、复核和正式启动边界。正式实验尚未启动。最终网页二审和后续用户正式授权均待完成。

| 审核内容 | 包内入口 |
| --- | --- |
| 本轮用户原文、授权范围与最后报告 | `evidence/closeout-20261204/task-user-original.txt`、`task-provenance.json`、`FINAL_REPORT.md` |
| 固定执行源码、必要依赖、配置与部署入口 | `source/lc_rec/beauty_llama_ed/`、同一 `source/lc_rec/` 中的依赖和 `source/SOURCE.sha256` |
| 执行差异与历史绑定 | `evidence/closeout-20261204/closeout-vs-prior-execution.diff`、`server/prior.SOURCE.sha256`、`server/live-binding-and-assets.json` |
| 真实新服务器 dry-run、门禁拒绝与两阶段演练 | `evidence/closeout-20261204/server/`，测试原文在相邻的 `tests/` |
| 20 名用户 V2 原行及完整对照 | `results/replay-users.original-lines.jsonl`、`evidence/closeout-20261204/v2/`、`evidence/material-origins.json` |
| 原预跑候选、逐用户结果和数值审核 | `results/generation/final/`、`results/metrics/`、`evidence/final/`、`evidence/numerical/` |
| 实际非作者审查及发布回读 | `evidence/closeout-20261204/nonauthor/`、`publication-readback.json` |

当前包替代 13,630,585 字节的 `LETTER_Beauty_LLaMA_ED_core_review_20261204.zip`（SHA-256 `c494c0e43dd6deae450508ca4b547e77ac900cc9f19b7eebfa5696fccdbb007d`）。旧包、旧错误提取和历史报告各自保留原版本。旧核心入口原文在 `evidence/historical-core-readme.original.md`，旧完整修复报告原文为 `REPORT.original.md`。它们描述旧限额、旧 PARTIAL 和当时材料。

在解包根执行下列 CPU 复核命令。以 `MANIFEST.json` 核整包成员。相同字节的逻辑路径在 `evidence/closeout-20261204/content-aliases.json` 回指同一份原文。

```bash
python3 -B evidence/closeout-20261204/v2/prepare_core.py --core . verify
```

正式完整权重、optimizer、全数据集和全词表大矩阵在已存档案中，获取和身份见 `evidence/archived-assets.json` 及历史报告。整包收录两例 Q 见证、20 套同 logits 重放、全部 60 行历史预测、1,200 候选和 960 个逐用户指标，供本轮复核。
