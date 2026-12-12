# GRID Instruments × Causal DO × QF，seed 42 非作者复核

复核人是 Codex 子代理 `/root/replay_review`。我未编写修复、部署或实验程序。2026-12-12 18:27 UTC 复核了两次 attempt 和截至 18:26:11 UTC 的五份 JSON 监视快照。以下路径相对于本轮采集的 `evidence/` 目录。

**结论**　本次复核支持修复、恢复方式、600 步训练和验证选模通过。已看到同一 worker 进入正式测试，采样时仍在运行。此处的证据覆盖至第 555 步开始后 369.276312581 秒，30 分钟观察、完整五条件测试、最终退出及交付包需要另验。

## 失败与修复

- 旧代码 `e73fd021ef48fcf033692c18a43312c65c304713`。我检查了 `attempt-001/worker.log`、启动记录、更新记录和配置，按 `original.sha256` 验证 19 份原件。第 555 步有启动记录，只有 1–554 步有更新记录。冻结序列下标 8871 对应训练行 124774，位于该步第 8 个窗口。旧前 554 步的最大偏差是第 521 步的 0.005596280097961426。
- `grid_route.Route.sample` 用 0–3 个候选前缀 token 分四次计算，旧 `action_logits` 一次传入 3 个前缀 token。二者均使用 eval 且关闭 KV cache。重演时共享前缀的 embedding、mask、位置一致，序列宽度分别为 106、107、108、109。核对 `reproduction/diagnostic/failure-replay.json` 可见模型摘要一致，采样结束至错误之间候选及 CPU/CUDA 随机状态未变，未启用 dropout。
- 触发值来自第一个候选第 3 位 token 121，采样 logp 为 -2.2918379306793213，全长重放为 -2.30194091796875。计算 `abs(exp(current-old)-1)` 得原 GPU 记录的 0.010052144527435303。medium 下切换梯度记录不影响越限，同形逐前缀重放误差为 0。highest 仅作诊断，按同一精度比较全长和逐前缀时偏差为 0。证据支持序列宽度相关的浮点差异，未定位到特定 CUDA kernel。失败行候选来自受控重演，原失败进程没有单独落盘该行的候选张量。
- 新提交 `618acea26328a3b4555c1d536a72ab47ca9dd186` 仅在指定单元的正式模式对完整十候选分别重算 current 与 B0 的逐前缀 logits，current 保留梯度。检查了 `grid_route.py`、`probe.py`、`formal_grid.py`、`qf_recovery.py` 和沿用的目标函数。没有改采样、奖励、全局组中心化、gold NTP、256 动作 forward KL 或 0.01 门槛。回归记录的负控偏差为 0.019801318645477295，105 个梯度张量有限，未做 optimizer 更新。正式 `attempt-002/replay-555.json` 和诊断重演的候选及 old logp 逐项相同，40 个 ratio 全为 1。

## 恢复与训练计数

- 现场 `last.pt` 对应 550。查阅旧 `runtime.restore` 与 `qf_diagnose.py` 的参数、Adam、候选生成器、Torch CPU/CUDA、Python 和 NumPy RNG 校验，核对 `restore.json` 的 105 份 Adam 状态。学习率按 step 与 30 步 warmup 计算，没有单独的有状态 scheduler。逐行对照旧更新与诊断的 551–554，只有进程、计时、阶段和显存峰值字段不同。重建 554 在第 555 步采样前封存，`recovery-audit.json` 中 SHA-256 与诊断重建记录相同，游标为 8864 个窗口。旧配置和新配置的唯一差异为 source_commit，资产身份及冻结训练序列相同。
- 我独立解析两份 `updates.jsonl`，依次核查 1–554 与 555–600，未将诊断重演和失败的 555 步计入。600 个 step 连续，合计 9600 个不同的窗口索引，顺序与冻结序列逐项一致。每步 16 组，每组 10 个候选，640 个系数。逐步核算 `actor + 0.04 × forward_kl + 0.025 × gold_ntp` 等于记录的 loss，分量和裁剪前梯度范数有限。每步均有 105 个可训练张量带梯度，冻结张量无梯度。新增 46 步的最大 replay 偏差为 0。555 和 600 步 loss 分别为 0.19431477125734092 与 0.21637273488007489。
- 独立核对六个验证文件的哈希、512 行冻结身份与目标、分数 FP32 十六进制值，按原 topk_indices 和 SID 命中位置重算 Recall、NDCG，核对每行及均值。100 至 600 步每百步的 Recall@5 依次为 0.12109375、0.12109375、0.125、0.125、0.119140625、0.119140625。按严格大于才更新的规则，best 为 300，last 为 600。旧 best 在加载时要求路径、SHA-256、原配置、step 与资产身份一致。`end-training.txt` 显示 600 的 checkpoint 与 last.pt 摘要一致，正式测试从 best 300 的 Normal 开始。

## 独立执行与发布映射

- 任务 `ipa-formal-instruments-do-qf-42-20261212-02`。将原请求与 `runner/request.json` 作 JSON 等值比较，重新计算规范化摘要并对照 accepted 与 attempt 两个回执。检查 runner 的提交锁、请求复用与独立会话，以及新目录排他创建、GPU lease 和子进程退出码传递。
- 五份快照均显示 supervisor 127480 的父进程为 1，launcher 127482 与 worker 127490 在会话 127482 中，无控制终端，标准输入为 /dev/null，输出写入服务器日志。后两者持有 GPU0 锁，工作目录与部署物理路径一致。快照中 GPU0 已用显存 1974–2016 MiB，GPU1 为 22316 MiB。记录从 step 558、576、598 推进到 600 及 best/Normal 评价，最后一份快照中预测文件已写出 4334856 字节。该证据支持当时可独立持续执行。
- 我以本地 Git 对象分别验证旧、新服务器清单的 209 和 216 份 SHA-256，并核对新清单与部署回执、runner 输入一致。`source-comparison.json` 指定的 109 个共有文件中有 3 个不同，分别是 formal_grid.py、grid_route.py 和 probe.py。`code-readback.json` 回执的 GitHub 分支、远端 ref、部署 commit 一致，14 份回读文件与本地字节哈希匹配，其中两个 shell 脚本不属于正式运行源码 export。

本次依据采集原件和本地 Git 对象独立复算，未使用主控汇总脚本，未另行登录服务器或访问 GitHub。大型 checkpoint 身份及 RNG、优化器内部值依据服务器实测记录与校验代码，未在本地另行加载权重。运行状态以所述时间截面为限。
