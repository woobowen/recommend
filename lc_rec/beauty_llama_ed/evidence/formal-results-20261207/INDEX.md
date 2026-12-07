# LETTER Beauty LLaMA ED 正式验收

网页二审入口见[精简核心审核包](compact/README.md)。下文记录原完整结果及其归档。

该记录对应 2026-12-04 EST 接受、2026-12-07 EST 结束的正式 Beauty ED。训练 job 为 `letter-beauty-v2-ed-formal-20261204-formal-train-r1`，自动接续的评价 job 为 `letter-beauty-v2-ed-formal-20261204-formal-evaluation-r1`。服务器输出根为 `/data/bwwu/lc-rec/beauty-llama-ed-20261203/formal-20261204`，实际代码根为同级 `releases/00693c7b793a5f2e6528159efe1617155bc36e50`。

- 模型比较、配对统计及推论边界见 [结果分析](RESULTS.md)、[主指标表](PRIMARY_TABLES.md)、[全部 16 项指标](comparison/official/metrics.csv)、[完整效应](comparison/official/effects.csv)。
- 训练、完整验证、选模、运行接续、进程清收和时限见 [运行验收](runtime/RUNTIME_AUDIT.md)。两阶段 request、有效配置、工作日志与退出记录进入核心 ZIP。
- 五条件候选、V2 输入、目录约束、碰撞与 CCE、逐用户结果、重新计算及自然恒等行见 [候选和指标核验](metrics/REVIEW.md)。
- 历史 A、A′、B 全量配对与统计复核见 [对照审核](comparison/README.md)。
- 独立审核结论、接续历史与交付边界见 [复核记录](REVIEW.md)。

Git 分支 `wbw-lc-rec-shuffle-v2` 保留本目录的结果、脚本和可读证据。核心 ZIP 同时收录全量结构化候选、历史对照、逐用户指标、原始运行记录、统计重采样数据、关键源码和清单。ZIP 中的 `PUBLICATION.md` 和外部校验值绑定实际发布版本。核心 ZIP 从固定 Release 取得。[GitHub Release](https://github.com/woobowen/recommend/releases/tag/letter-beauty-llama-ed-formal-20261204)

此前通过的正式前与 T30 审核沿用固定入口。[执行说明](https://github.com/woobowen/recommend/blob/00693c7b793a5f2e6528159efe1617155bc36e50/lc_rec/beauty_llama_ed/FORMAL.md) · [收尾和 V2 补齐](https://github.com/woobowen/recommend/tree/6ef30673b1208d1a51b571ea7463bd03f4136b4b/lc_rec/beauty_llama_ed/evidence/closeout-20261204) · [启动及 T30](https://github.com/woobowen/recommend/tree/8c04ed283c04040214f4f79b576a8432c5a7e19e/lc_rec/beauty_llama_ed/evidence/formal-t30-20261204)
