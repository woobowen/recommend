# V2 原行与有界生成输入核验

本轮核心包替代旧核心包 `LETTER_Beauty_LLaMA_ED_core_review_20261204.zip` 的审核入口。旧包 13,630,585 字节，SHA-256 为 `c494c0e43dd6deae450508ca4b547e77ac900cc9f19b7eebfa5696fccdbb007d`。其 `results/replay-users.original-lines.jsonl` 和来源说明保存在原包，旧程序与覆盖表见固定历史入口。 [旧核心包整理提交](https://github.com/woobowen/recommend/tree/2474677035bafcb0337a18926cd7cdc4cf6a33bf/lc_rec/beauty_llama_ed/evidence/core-review-20261204)

旧脚本按前 12 个行号取值，产生 20 行且仅覆盖实际 final 的 0、8。新脚本读取原始 `preflight_users.json`，并核对 `generation-spec.json`、生成摘要中的 assignment hash、五个实际预测文件的用户轴及生成完成回执。Calibration 和 heldout 从 `numerical_policy.json` 读取，并对照原数值审核的全部 10 个和 40 个实际案例。三个 cohort 的并集为 20 人。新旧都为 20 行，覆盖测试比较精确集合并检测重复。

| Cohort | 原行覆盖 |
| --- | --- |
| Final | 0, 8, 47, 734, 561, 6500, 16494, 5042, 21469, 3488, 6800, 9355 |
| Calibration | 0, 8 |
| Heldout | 123, 2345, 6789, 9012, 12001, 15003, 19007, 22001 |

旧提取缺少 `47, 561, 734, 3488, 5042, 6500, 6800, 9355, 16494, 21469`，额外提取 `1, 2, 3, 4, 5, 6, 7, 9, 10, 11`。 `extract.stdout` 记录实际执行覆盖检查对旧结果的拒绝。 `verify-old.stderr` 保存独立调用同一检查入口所得的退出结果。

## 来源与逐输入核验

- 完整 V2 `inputs.jsonl` 为 20,555,834 字节，SHA-256 为 `2e69ea72e47eb978e3d7375c47aa62cd3d3588fa633bdf7b6d1cf7000adc23b2`。脚本遵循既有完整修复归档的 `MANIFEST.json`，根据 `references/data/v2/inputs.jsonl` 的逻辑成员和 `stored_as` 读取，核对原文件 hash、字节数，并与 WSL 暂存原件逐字节比对。它按源文件顺序原样保留整行字节及换行。生成 `replay-users.original-lines.jsonl` 的 SHA-256 为 `bb22b8d1ebbcc488d7bebf8c91d5103d34ca2c3997a215253b302a2b0b84e407`。
- `preflight_users.original.json` 为原始 assignment 字节。历史 runner 的生成与指标阶段实际通过 `--assignment` 读取 `/data/bwwu/lc-rec/beauty-llama-ed-audit-20261203-r0/output/preflight_users.json`。`interactions.final.json` 保留 12 名 final 用户在冻结 `Beauty.inter.json` 中的完整取值和原文件身份。该文件为可核对的提取产物，用户轴及 22,363 行已与完整 V2 交叉核验。
- 对 12 × 5 条保存的实际预测逐行核对用户、target item ID、target SID、Prompt0、有效长度、原输入和实际 encoder IDs、mask、positions 及相应 hash。使用冻结 interactions、SID catalog 及 tokenizer SID 映射重算并比对 history SID 边界和 mask。对四个 Shuffle 条件独立重算 V2 排列、排列编号、`input_changed`、完整输入及 hash，与归档 V2 原行和实际预测双重比对。 `coverage.json` 保存逐行核对结果、三个 cohort、各原行 SHA-256 和旧提取错误证据。
- V2 replay 与 ED 历史记录的全词表 hash 使用不同 JSON 序列化。核验把 V2 的完整 SID token 映射按 ED 的 canonical JSON 序列化对比训练回执的 `token_to_id_sha256`，并从冻结 SID catalog 校验映射和全部 final 的实际输入。

## 复核入口

解压替代核心包后，令 `root` 指向包根目录。使用 Python 3 标准库执行覆盖和输入核验。

```bash
python3 -B "$root/evidence/closeout-20261204/v2/prepare_core.py" --core "$root" verify
```

在工作区可通过 `verify --rows <新原行文件>` 显式指出新提取位置。复做完整档案提取时，`--core` 指向解压的旧核心包，执行 `extract --archive <原完整修复ZIP> --replay-source <WSL的原inputs.jsonl> --output <临时目录>`。该模式也对旧包原行做同计数错误集合的回归。旧版 `tools/prepare_core.py` 和 `tools/verify_core.py` 仅用于说明其时整理方式与其余历史检查，本轮 V2 提取和覆盖以本目录程序为准。

新包在 `results/` 存放一份原行提取，由 `evidence/material-origins.json` 的相应成员记录其完整覆盖范围及来源。`coverage.json` 记录旧版的错误 scope。此步骤为 CPU 证据核对，实际候选、排序或指标直接沿用原运行。
