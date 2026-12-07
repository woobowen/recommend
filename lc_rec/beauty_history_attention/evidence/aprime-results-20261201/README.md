# LETTER Beauty A′／B 正式对照

A′ 正式 attempt 1 已完成，runner 退出 0 并通过清收。2026-12-01 在原作业产物上完成实验后验收。A′ 执行冻结提交为 `63682a62453219029f04919bac24a440baea1c0e`，B 为 `f35a06132c9a969b04b782f8d98f32de966da947`。A′ 与 B 共用匹配的训练和推理实现，研究干预为历史 SID 可见性。历史 A 是旧训练实现的描述性参照。 [启动与方法](../aprime-launch-20261129/README.md) · [B 正式结果](../formal-results-20261129/README.md) · [A 历史结果](../../../shuffle/results/v2-a0-beauty-letter/final-r0/README.md)

## 结果与审核

- 实验在 38 小时 45 分 42 秒后完成，A′ 通过四次完整验证并选中 step 6160。五条件各覆盖 22,363 人、每人 20 个原始候选。 [终态](complete.json) · [严格选模](training-result.json) · [生成回执](prediction-completion.json) · [评价](evaluation-summary.json)
- 三组全部 16 项指标、精确效应表和 5,000 次共同用户抽样的配对统计。A′ 和 B 的候选复算对官方逐用户指标及汇总均为零差异。 [结果与解释](RESULTS.md) · [完整指标](metrics.csv) · [全部差异与区间](effects.csv) · [复算回执](summary.json)
- A′ 与 B 四轮样本流的字节一致性、B 留存 312 个输入窗口、训练参数、初始化证据边界和实际 attention 后端。 [训练对齐](training-alignment.json) · [内部验收](postformal-internal.md) · [非作者验收](postformal-nonauthor.md)
- 服务器快照根为 `/data/bwwu/lc-rec/beauty-history-attention-20261127/aprime-releases/63682a62453219029f04919bac24a440baea1c0e`。冻结清单与终态回读给出源码和产物身份。运行源码保留在本分支，实际执行快照可按冻结提交直接读取。 [源码清单](APRIME_SOURCE.sha256) · [终态重新哈希](terminal-verification-20261201.json) · [冻结执行入口](https://github.com/woobowen/recommend/tree/63682a62453219029f04919bac24a440baea1c0e/lc_rec/beauty_history_attention)

## 原始数据与复算

正式 A′ 原件根为 `new-server:/data/bwwu/lc-rec/beauty-history-attention-20261127/formal-a-prime-letter-beauty-20261129/`。原 job 为 `letter-beauty-v2-history-attn-formal-a-prime-letter-beauty-20261129-r1`，申请记录、终态、进程清收和原日志在既有 runner 的 jobs 目录。完整 ZIP 保留 A′ 与 B 全量合并原始候选、逐用户指标、分块回执、固定 replay 和完整训练日志等。等同的字节内容通过清单关联。训练权重和 checkpoint 继续存放在服务器原路径。 [完整审核 ZIP](https://github.com/woobowen/recommend/releases/tag/letter-beauty-aprime-b-final-review-20261201)

解包后可运行包内 `tools/aprime_review_zip.py restore ZIP NEW_DIRECTORY` 恢复逻辑目录。进入恢复的 `A-prime/frozen`，运行其 `lc_rec.beauty_history_attention.aprime_results compare`，输入 A′ 与 B 的完整 `generation`、`metrics` 路径、`B/assets/Beauty`、`B/assets/test-replay` 及 `A/historical/metrics.csv`，输出到新目录。用相同 5,000 次 bootstrap 抽样验证完整差异表。runner 固定执行参数、原配置和选模信息亦在包内可核查。

## 2026-12-07 取回终态原件

[服务器原件字节清单](terminal-originals/MANIFEST.json)将本目录新增的历史作业终态和执行记录关联到服务器原路径、文件 SHA-256 与本分支已有同字节材料。日志为历史作业输出，本次读取与发布发生于 2026-12-07。
