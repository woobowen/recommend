# 实验 E 启动前非作者审核

**非作者审核通过。** 对本轮正式方案、固定执行版本、模型状态接续与已验证的两种 GPU 调度，未发现未解决的启动阻断。审核由独立 reviewer 子代理 `/root/review` 执行，于 2026-12-08 16:32 EST 签核。审核从实际部署源码、固定资产、runner 原件、CUDA 采样和原生 beam 明细取证。

受审正式源码为 `7fee441bcebc86be64caefa5a2699420b30611c7`。同卡 GPU 实测作业 `e-joint-check-20261208-01` 使用 `c13d5bc0dfb0094a08d1dff18c708d8e8d2030cd`。两者的 E 目标、Int8 及 BF16 计算、训练状态保存与恢复协议相同。后续提交增加 checkpoint 指纹校验、未知进程记录、训练阶段回执和实际输出盘遥测。后续候选的真实子进程 CPU 测试及部署遥测见下表。

| 审核项 | 独立核验与结果 |
|---|---|
| 冻结输入和预算 | 从实际源数据独立重建两份 512 行验证轴，含 GRID 目标 SID 与 LLaMA prompt 0 token，逐值相同。GRID 600×16、G=10、30 warmup、每 100 步 Recall@5。LLaMA 384×4、G=20、24 warmup、每 64 步原生 `hit@5`。原 B0、SID 与数据配置逐字节继承 33a4。两路五条件正式配置为全测试。 |
| 训练复用与真并发 | 同卡真作业结束为 `SUCCEEDED`。两次完整 LLaMA 全量 batch update 区间内分别有 60、59 次完整 GRID update，重叠约 508.84 秒，覆盖完整候选生成、reference、可微候选和 gold NTP 反传、optim 更新。两路日志和实际梯度张量维数符合原参数范围。 |
| 双卡最终版本实测 | `e-dual-check-20261208-01` 以 `7fee441b` 结束为 `SUCCEEDED`。GRID GPU0 做完 108 步，LLaMA GPU1 做完 1 步，两路 exit 0。LLaMA 完整更新区间有 44 个 GRID 完整更新，重叠 198.53 秒，LLaMA 更新用时 207.195 秒。GRID 两次 Recall@5 均为 0.1171875，保留较早 step 54。LLaMA 512 行的实际原生 Hit@5 重算为 55/512。两条路线各自的同一 best 通过五条件，每条件 4 个相同验证样本。各评价在自己的卡上单进程。GPU0 used/free 极值为 1,034/23,050 MiB，GPU1 为 22,184/1,900 MiB。 |
| GPU 和阶段所有权 | 两轮 BF16 验证、GRID 与 LLaMA 五条件评价均在目标卡无计算进程时启动，随后 CUDA 样本只出现该阶段自有 evaluator。训练阶段实际同卡峰值 used 20,365 MiB、free 最低 3,719 MiB。512 行 BF16 使同卡峰值提高至 22,184 MiB、free 最低 1,900 MiB。设备 reserved 482 MiB，allocator 与设备口径独立。7fee441b 的输出盘遥测通过部署路径的 statvfs 实测。 |
| 进程独立性和隔离 | 同卡实测 supervisor PPID 1。工作进程与稍后只读 SSH 有独立 session，子进程作业标志与 start ticks 一致，终态 supervisor/workgroup/worker 已退出。7fee441b 的 CPU fixture 以真实子进程测试单路故障、未知 GPU PID、锁与已接受 checkpoint 被改动。单路错误的测试中另一条路线仍完成。 |
| 选模与五条件 | 独立从两次 LLaMA 的全部原始 512×20 beam 排序、目标与命中重算，step 2、3 均为 56/512，严格保留较早 step 2。GRID 重算三次完整 Normal 的 512 行，best step 104，last step 156。两路只用各自 best 路径完成五条件，每个条件 4 个相同验证样本。 |
| LLaMA 恢复 | 实际 BF16 正常退出并释放 GPU，新的 Int8 PID 连续做 step 3。CPU mmap 的两份实际状态显示 450 个 optimizer 计数均从 2 进到 3，完整顺序 hash 相同、窗口游标 8→12、warmup LR 8.333333333333333e−7→1.25e−6。实际复核预定四个 row index、checkpoint 指纹及 best 传递，新更新推进候选与 CUDA RNG 并改变实际 LoRA B。restore 回执报告参数、优化器和五路 RNG 逐值还原。 |
| 固定部署和 runner 终态 | 对双卡作业独立核对从 Git 7fee441b 至部署快照及实际 runner 请求的 395 文件，全部 SHA-256 相等。实际超参、样本轴、脚本、物理 UUID 绑定已核对，manifest SHA-256 为 `9ba91c90fe16050dac1d338e61468c161dbca09f50e6b28fa3c39023834b2a8f`。同卡、双卡终态均清理确认，leader 与工作组均已退出。 |

旧证据继续覆盖各自 B0 严格载入、E 候选和 loss 语义、原始参数范围以及此前 BF16 五条件小样本回归。本轮直接复核关键变更、固定验证轴和调度复用，并以新 GPU 原始记录证明生成选模、分段恢复和同卡实际运行。完整正式训练与测试的效应需等待正式作业。恢复验证的范围为同一 runner job 下的计划阶段间接续。

原始独立核验入口为 `review-same-card-terminal.json`、`review-dual-card-terminal.json`、`review-resume-state.json`、`same-card-runner-query.json`、`dual-card-runner-query.json`、`detached-runner-readback.json`、`scheduler_fixture_latest.stdout`、`recompute_axes.stdout`、`deployment-and-request-review.json` 和 `disk-telemetry-readback.json`。执行脚本与直接读取的 BnB 源码支撑附在同一审核目录。详查见 `NON_AUTHOR_REVIEW.md`。
