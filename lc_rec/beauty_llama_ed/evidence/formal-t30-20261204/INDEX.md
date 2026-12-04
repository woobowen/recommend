# T30 核心材料导航

本目录对应已运行的正式链 `formal-20261204`，不是预跑，也不是后来修改的执行版本。执行固定在 [`00693c7b793a5f2e6528159efe1617155bc36e50`](https://github.com/woobowen/recommend/tree/00693c7b793a5f2e6528159efe1617155bc36e50/lc_rec/beauty_llama_ed)；准备证据固定在 [`6ef30673b1208d1a51b571ea7463bd03f4136b4b`](https://github.com/woobowen/recommend/tree/6ef30673b1208d1a51b571ea7463bd03f4136b4b/lc_rec/beauty_llama_ed/evidence/closeout-20261204)。

| 审核事项 | 包内入口 |
| --- | --- |
| 人读结论、实测窗及限制 | `REPORT.md` |
| 真实指令、网页判定、服务器 gate | `task-user-original.txt`、`gate/`、`raw/launch/start-r1.stderr`；两份文本从任务消息各自原样摘录，不代写 PASS |
| 部署与远端接受 | `raw/launch/`、`frozen/SOURCE.sha256`、`frozen/deployed-runner/`、`observations/objects/{plan,accepted,runner-request,controller-request,train-phase}.json` |
| 实际初始化、范围、数据、有效预算 | `observations/objects/effective.json`、`train-phase.json`、`runner-request.json`、`frozen/source/lc_rec/beauty_llama_ed/formal_limits.json`；原 config 内的预跑字段不是本链的生效限额 |
| 训中观测、独立性、原词和全部数值 | `observations/t0.observation.json`、`t15.observation.json`、`t30.observation.json`、`work-through-t30.log`、`window-analysis.json` |
| 自动接续及历史输入身份 | `frozen/source/` 下逐项匹配服务器清单的启动、训练、接续与评价相关源码；`raw/handoff-assets.json`、`frozen/inherited-preflight/`、`raw/source-hash-check.stdout` |
| 非作者审核 | `nonauthor/`；分为训练观察与门禁、账本、接续两项，以同一完整 T30 原件为基础，不冒充后续网页二审 |
| 采集及复算 | `tools/`：登记、原实际启动脚本与 round 0 旧副本、只读采集、监控调度、证据分析及打包验证 |

## 从整理记录还原原件

1. `*.observation.json` 的 `snapshots` 每项提供实际服务器路径、inode、逐文件 UTC 时间、长度和 SHA-256。`local_member` 是逐字节相同的文件；等内容的引用指向同一成员。`work.log` 从 `verified_prefix_of` 所指成员取前 `size` 字节后核对 SHA-256。T30 文件包含从启动到截止的连续原文，不用表格代替日志。`python3 -B tools/restore_capture.py observations t0`（同法 `t15` / `t30`）可逐字节复原独立审核所用的三个完整 capture wrapper；其摘要见 `raw/observation-transport/capture-wrapper.sha256`。
2. `query_stdout`、GPU、磁盘、已限定环境键及 `/proc` 结果保留实际读取；`work.log`、独立状态、GPU 用量等取得时间略不同。不采集其他用户的环境、argv 或凭据。`raw/launch/independent-reconnect.stdout` 是启动 SSH 已结束后使用新连接首次查询，发生在模型加载中，不能代替 T0。
3. `frozen/source/` 放的是经 `SOURCE.sha256` 逐项验证的必要选定成员，不是整个可运行环境；其余未变实现见固定提交。`deployed-runner/` 是服务器存活 runner 与 deployment 的逐字节回读，不混入本轮证据脚本。`inherited-preflight/` 保留原预跑的 12 用户验收文件及历史清单，V2 回放、实际资产、权重、历史基线的身份由正式配置和资产回读关联；不复制完整模型、checkpoint、数据和环境。
4. `tools/observe_remote.py` 仅只读采集，执行时通过一个 SSH stdin 传送短脚本；模型 stdin 始终 `/dev/null`。本轮无新安装、无系统或 Shell 配置修改。运行快照、门禁和输出根未被清理。

ZIP 中 `publication/` 是固定证据提交的推送及内容回读；`SHA256SUMS.txt` 是包内成员清单。ZIP 外部的 Release 字节校验不能写回同一个 ZIP，另见同一 Release 页面、最终交付和单独的发布校验回执。
