# SID 顺序扰动：研究导航

[GRID 历史双向 Decoder-only](../../../experiments/grid_bido/README.md) 包含第四种架构的设计、seed 42 三域工程预跑和预算。预跑不计入正式结果。

[2026-12-12 历史资产与已有方法审核](history-audit-20261212/README.md)覆盖 GRID 三组配对、LETTER LLaMA 的 H-only 与匹配范围、逐次结果、证据缺口和复核记录。

这里组织同一个问题：在固定一条路线的模型和输入资产下，改变每个历史物品内部 Semantic ID（SID）码位的顺序，观察推荐输出。先读 [GRID 实现与结果](GRID.md) 或 [LETTER-LC-Rec 实现与结果](LETTER.md)，需要追踪具体运行时读 [21 条条件来源映射](sources.json)。历史训练和生成由固定 commit 与原 request 定位。保存结果、整包下载和 CPU 命令见[现行交付入口](https://github.com/woobowen/recommend/tree/wbw-grid/docs/delivery/2026-11-20)。

| 实现 | 数据域 | 条件 | 状态 |
|---|---|---|---|
| GRID A、GRID B | Beauty | 各 Normal、S3、S4 | 六组正式测试 |
| GRID B | Toys、Sports | 各 Normal、S3、S4 | B 路线六组正式测试；A 路线的后续正式结果见下方主题补证 |
| LETTER A0（LLaMA-7B）、A1（Qwen3-0.6B） | Instruments | 各 Normal、S3、S4 | 六组正式生成与评价 |
| LETTER A0 | Beauty | Normal、S3、S4 | 正式生成；原 paired 超时，S4 独立补充统计完成 |

这里是 21 个逻辑条件，不代表 21 次训练：各 Shuffle 使用对应 Normal 模型。GRID A/B 和 LETTER A0/A1 是独立编号；GRID 上游文本编码器 Qwen 与 LETTER A1 下游推荐器 Qwen3 不是同一模型。同属主题不意味着数据、SID、训练、模型、扰动分布或评价已经公平对齐，也不能据此将结果差异归因于单一因素。

## 本分支的研究组织

`wbw-sid-order` 是主题后续开发入口，从 `wbw-lc-rec` 的已验收文档提交 `2a7d193af47a533a8f0e1ab5691902ae3040970b` 派生；`wbw-grid` 固定来源 `9767729a5114e21b9c949892af3d759baca6a98e` 是该基点的祖先。旧分支和历史 RUN 不因新分支出现而改变。后续主题材料在本分支维护；跨分支同步、其他研究分支和新实验需单独授权。

阅读路径：研究主题 → GRID 或 LETTER 实现路线 → 基线/模型 → 数据域 → Normal/S3/S4 → 该条件在 [sources.json](sources.json) 的固定训练、生成、评价与结果记录。物理路径、共享代码、历史原件与维护边界见 [结构映射](STRUCTURE.md)；其他实验族见 [研究主题总览](../README.md)。这是一套逻辑组织，生产源码和历史目录没有移动或复制。

## 仓库角色与其他研究

- `experiments/` 是 GRID 桥接及实验入口；`manifests/` 保存 job、配置、结果与审核索引；`references/wmh-original/GRID/` 为历史作者原件；`GRID baseline/` 是另一条工作基线及其资产入口。
- `lc_rec/letter/`、`lc_rec/a1_qwen3_06b/`、`lc_rec/a0_beauty/` 是 LETTER 路线；`lc_rec/shuffle/` 是 Instruments 干预和共享核心。作者原 LC-Rec 在 `lc_rec/vendor/original/`，LETTER 原件在 `lc_rec/letter/vendor/LETTER/`，两者分别保留身份。
- GRID 的 [三域 MLP 正式结果和固定样本 Attention](https://github.com/woobowen/recommend/blob/9767729a5114e21b9c949892af3d759baca6a98e/manifests/grid-formal-20261015/FINAL_RECEIPT.md) 分别是聚合研究及关联观察；[Parallel 历史资料](https://github.com/woobowen/recommend/blob/9767729a5114e21b9c949892af3d759baca6a98e/docs/sid-extensions/experiments/parallel.md)未恢复真实非自回归正文。
- 原 LC 六任务 [有界技术审核](https://github.com/woobowen/recommend/blob/12eb8b176b156f3be7d7533ee8f443db02441303/lc_rec/six_task_lora/REVIEW_ENTRY.md)、[offload](https://github.com/woobowen/recommend/blob/12eb8b176b156f3be7d7533ee8f443db02441303/lc_rec/offload/REVIEW_ENTRY.md)、[Qwen 单任务预跑](https://github.com/woobowen/recommend/blob/12eb8b176b156f3be7d7533ee8f443db02441303/lc_rec/qwen_preflight_20261110/REVIEW_ENTRY.md)及[六任务 Qwen 预跑](https://github.com/woobowen/recommend/blob/12eb8b176b156f3be7d7533ee8f443db02441303/lc_rec/qwen_six_task_20261111/REVIEW_ENTRY.md)是不同阶段，不能当成正式 LETTER 单任务结果。

Git 中保存源码、轻量配置与结果/回执；大模型、数据、checkpoint 和预测常为服务器引用，Git LFS 指针也不等于实体。本次文档工作没有现场重验这些资产。历史报告的内部审查、原任务状态和之后的外部审核按各自时间保留。文档所示指标来自既有结果，不重跑模型或重算统计。

2026-11-17 针对旧版外审的角色来源修正及检查范围见 [R1—R4 收尾依据](checks/CLOSURE_R1_R4.md)；该记录不代表新版网页外审已通过。

用户转交的后续网页 GPT 结论为第一阶段文档 `PASS_WITH_DECLARED_HISTORICAL_LIMITS`；上方旧收尾依据保留当时“外审待进行”的时间边界，并非本次新分支外审结论。

## 2026-11-20 补证与后续运行

[主题补证](ADDITIONAL_EVIDENCE_20261120.md) 补接四条 Toys/Sports A 路线的 12 条已发布结果，以及独立的 Shuffle V2 运行。上面的 21 条清单对应 2026-11-17 的历史整理范围。

## 2026-12-07 材料核查

[本次报告、实验矩阵和后续诊断材料](audit-20261207/README.md)更新截至 2026-12-07 的证据。前文的 21 条条件和 2026-11-20 补证表保留对应历史版本。Beauty LLaMA Encoder–Decoder 正式完成。Instruments LLM Encoder–Decoder 当前未安排。

## 2026-12-08 可复用性核查

[主报告与能力检查表](audit-20261207/reuse-20261208/README.md)核对后续研究可用的代码、有效配置、数据、模型与保存输出，并给出两条优先路线及 14 项 GRID 补评的原件取得条件。
