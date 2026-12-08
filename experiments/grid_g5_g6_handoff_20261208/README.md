# GRID G5／G6 原件交付

2026-12-08（America/New_York）。两次训练均由我方项目账号在 new-server 的 zwlab-01 独立执行，两份最佳权重和本次缺件均已定位、读取和校验。交付 ZIP 供用户私下转交学弟。四项 G5 和两项 G6 待评条件仍按学弟专项验收安排。G1–G4 的八项已发布结果由学弟负责。此次范围内没有确认遗失的原件。

| 组 | 我方原 job、执行版本 | 正式最佳模型 | 待评 |
| --- | --- | --- | --- |
| G5 | `grid-letter-instruments-normal-20261124-formal-r0` · `390df9f508b7dc11eaa57b79a5a91fb5a7f99385` | seed 42，固定 LETTER Instruments SID，best 5200，159,007,534 B · `1bf78fe86100474887f1f5851b9e478cd772a7a45bff5997520946ed4da87a03` | S2、S3a、S3b、S4 |
| G6 | `grid-letter-rerun-20261125-formal-r0` · `b08c63940f5351dce63dc4cb8a0f9c6f1d8ac86e` | seed 42，LETTER 共同目录上重拟合 GRID SID，best 5700，159,007,726 B · `64817119df777563fc8ca84f246099c96d35854d7de0620e38932d5221192087` | S2、S3b |

[逐项资产身份与取得清单](asset-index.tsv)记录原件名称、来源、实际存在性、字节大小、SHA-256、公开入口、交付形态和使用边界。[核验记录](verification.json)记录两份原包身份、服务器查验、公开副本实际读取及语义配对。[非作者原件复核](NONAUTHOR.md)由另一名 Codex 执行并直接读取原件。

## 交接顺序

1. 将 `GRID_G5_G6_PRIVATE_HANDOFF_20261208.zip` 私下转交。用随包 SHA-256 校验整包，在新目录解压后做 `sha256sum -c MANIFEST.sha256`。包内 `private/` 为七份历史原件，两条路线各用自己的文件。包内 checksum 只覆盖该 ZIP 成员，固定公开输入仍按 [资产清单](asset-index.tsv)独立核对。
2. G5 私下包提供 `private/G5/checkpoints/checkpoint_epoch=000_step=005200.ckpt` 及 `private/G5/assets/codex/letter_official_downstream_20261116/inputs/instruments/mapping_audit.json`。回执为原正式派生数据的 3,420 B 文件。固定 LETTER SID、三份 TFRecord 可从学弟现有的同 SHA 文件取用，或运行 `python3 -B fetch_shared_letter_inputs.py NEW_DIR` 从公开 Release 抽取并校验四个原成员。本次通过匿名 HTTP Range 实际取得四份文件，只传输约 1.86 MB。学弟 G4 原正式 S2 绑定已证实其持有同 SHA 的 G5 SID 和测试分片。官方 index/inter/item 与作者 item2id 的固定入口在资产表。用 G5 正式 `run/request.json`、原有效配置、阶段回执、严格重载回执及冻结源码核验迁移。 [G4 正式绑定](https://github.com/woobowen/recommend/blob/130c400a0e83ed1b40c3deef921684323845df8e/Baseline%20Results/GRID%20SID%20Order/Seed%2042%20Shuffle%20Supplement/formal-r0/G4/S2/binding.json) · [公开原件](https://github.com/woobowen/recommend/releases/tag/justin-experiments-20261123) · [G5 冻结源码](https://github.com/woobowen/recommend/tree/390df9f508b7dc11eaa57b79a5a91fb5a7f99385/experiments/letter_instruments_grid_normal) · [G5 原正式回执](https://github.com/woobowen/recommend/tree/db776a06859852d8a4508a48656b551f3cf2ee8a/experiments/letter_instruments_grid_normal/evidence/formal-final)
3. G6 私下包提供 `private/G6/training/checkpoints/checkpoint_epoch=000_step=005700.ckpt`、`private/G6/bound/codex/letter_official_downstream_20261116/inputs/instruments/semantic_ids.pt`，以及 `private/G6/inputs/` 中的原 `user_axis.json`、`item_identity.jsonl`、`assets_manifest.json`。该 SID 来自正式重拟合，hash 以 `e1cc4d2b` 开头。包内共同输入 manifest 同时记录了正式上游文件身份，固定模型补评只用到下列资产。 [G6 冻结执行源码](https://github.com/woobowen/recommend/tree/b08c63940f5351dce63dc4cb8a0f9c6f1d8ac86e/experiments/letter_instruments_grid_rerun)
4. G6 用 [资产清单](asset-index.tsv) 的固定 GitHub 原件补齐以下文件。相同三份 TFRecord 只需取得一套，可分别布置到两条路线。

   | 学弟参数所指目录 | 放置经 SHA-256 校验的资产 |
   | --- | --- |
   | `--inputs` | 私下包的 `user_axis.json`、`item_identity.jsonl`，以及固定公开 `Instruments.inter.json` |
   | `--bound` | 目录根放公开 `binding.json` 和 `full_cpu_replay.json`。其 `codex/letter_official_downstream_20261116/inputs/instruments/` 放私下包的 refit `semantic_ids.pt`、公开 `catalog.json` 和共用 `data/{training,evaluation,testing}/part-00000.tfrecord.gz` |
   | `--sid` | 公开 `sid_gate.json` 和与 bound 相同 SHA 的 refit `semantic_ids.pt`。从包中同一个 refit SID 成员布置两处 |
   | `--training` | `checkpoints/checkpoint_epoch=000_step=005700.ckpt` 与公开 `best.json` |

   历史 `training/effective_config.yaml` 和 `evaluation/Normal/effective_config.yaml` 均有固定公开入口。学弟的 G6 评价实现从 `GRID_FROZEN_DOWNSTREAM` 所指的冻结源码调用 `run_normal.configure`。以原 Normal 有效配置作迁移对照。正式 Shuffle seed 42 与 native eval seed 2026 保持原角色。现阶段资产身份核查与后续严格加载、输入挂载和有界运行各自验收。 [学弟 G6 评价入口](https://github.com/woobowen/recommend/blob/130c400a0e83ed1b40c3deef921684323845df8e/Baseline%20Results/GRID%20SID%20Order/Seed%2042%20Shuffle%20Supplement/v2/implementation/evaluate_g6.py) · [G6 原正式配置与回执](https://github.com/woobowen/recommend/tree/db776a06859852d8a4508a48656b551f3cf2ee8a/experiments/letter_instruments_grid_rerun/evidence/formal/grid-letter-rerun-20261125-formal-r0/completion/terminal)

## 原件和验证范围

本轮通过既有 Windows OpenSSH，只读打开并完整哈希两份服务器权重和所列绑定文件。两份原 Windows 正式 ZIP 的整包哈希均已重算，七份私下交付原件从其中按成员流式提取，并与服务器原件、正式请求或终态绑定核对。G6 正式终态 export manifest 为 `4cf2023a…`，与原共同 inputs manifest 的 `6ce5d859…` 各有独立角色。

G5 四码和官方 index 逐值相符，9,922 项中有 9,897 个唯一四码。G6 refit 四码与正式 bound catalog 和带键物品表逐项一致，9,922 个四码均唯一。24,772 项用户轴与有序交互对应，三划分逐行重读共 74,316 条。TFRecord 可以共用，SID 分别绑定各自 checkpoint。完整公开原件已通过 HTTP 获取并和 Git 对象或正式输入 SHA 逐项比对。

一次核查修正依据冻结的正式记录识别 G6 历史严格重载回执在 `native_evaluation.json` 的 `reload` 字段，并按原 TSV 格式解析作者 `Instruments.item2id`。两项修正后的核验均通过。依赖安装数为零。模型载入和六项补评留待学弟的正式验收。量化器与 Qwen 权重属于上游生产资产，固定下游补评使用已经绑定的四位 SID。
