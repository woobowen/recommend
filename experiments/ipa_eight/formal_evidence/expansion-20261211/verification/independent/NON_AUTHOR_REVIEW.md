# 八方法正式队列独立源码与定向复核

复核者未参与生产源码编写、远端提交和运行作业操作。源码阅读包括本轮 `formal_matrix.py`、`formal_llama.py`、`formal_llama_worker.py`、`formal_dispatch.py`、`formal_handoff.py` 及调用的原 runner、`formal_grid.py`、`probe.py`、`objective.py` 和 E runtime、LETTER 路线。旧执行基准为 `e73fd021ef48fcf033692c18a43312c65c304713`。

- `matrix.json` 对照原 Git 对象核实前 73 行完全保留。当前 80 行、8 个方法的候选／奖励标志、独立生效身份和共享 A0 原件相符。四类错绑各方法分别拒绝。实际裁剪阈值核对为 1.0，0.2 为 PPO clip epsilon。旧启动文档表对两者有混淆，按实际原配置沿用。
- `pipeline.json` 使用真实 CPU 子进程和合成产物核实子进程退出码 37、已提交阶段复用、worker 已成功结束但回执尚未入 pipeline 时的恢复、跨方法恢复拒绝、同分最早选模。合成场景运行 6 段训练逻辑、6 段验证逻辑及 5 条件，验证调度与身份，生成内容不代表模型评价结果。
- `dispatch.json` 使用实际 CPU 进程和 Linux flock，输入模拟双卡显存及主机 RAM。覆盖原 UUID 锁冲突、真实 worker 首次启动顺序、两卡独立槽位、GPU 子进程阶段空档、BF16 前两次逐个安全暂退、稳定期原 attempt 补位、正常结束触发下一项、损坏终态隔离及禁止队列重初始化。
- `handoff.json` 以独立 Linux 进程验证 pidfd 与 SIGSTOP、GRID 真正以退出码 0 成为旧协调器的僵尸子进程、PU 无批准令牌的持久阶段边界、迁移覆盖校验、原矩阵和队列字节保留及两类执行版本。检查过程使用合成 checkpoint 和预测，旧队列的正式状态由真实服务器证据另外核对。
- `recovery.json` 验证协调器丢失后的独立接续。拒绝 workgroup 未清空，保留之前的队列字节和已领取记录。GRID checkpoint、PU pipeline 以及 CLAIMED 窗口前已知 checkpoint 指针均可接续。缺真实退出状态的成功外观产物保持 BLOCKED。
- `formal_handoff` 在同一 Python 进程直接调用调度入口。Python 的 `sys.argv` 列表更新保留 runner 所比对的内核命令行和进程身份。正式旧队列停止仅在所有活动任务达到边界后由旧 detached runner 收尾，状态仍按旧 runner 实际结果记录。
- 向主控和作者报告了 RAM 准入字段、损坏回执隔离、无当前 checkpoint 时此前恢复指针、切换中断后的接续，以及旧程序清理信号和退出状态的核验要求。回读本轮实际部署和原始监视记录后另行给出最终范围。

本次独立动作用本地 Python 标准库执行，未安装依赖。Linux 进程和文件锁为实测，GPU 用量、模型权重、训练指标及原生验证输出在本地定向测试中为合成输入。

本轮生产执行 commit 为 `242bb992b8a23805e0b3f64518c3d6a80ecda026`。`reviewed-source.json` 绑定本地源码和提交中的八个文件。2026-12-11 10:12:47 UTC 在新的 SSH 连接中从服务器物理发布目录重新计算八个 SHA-256，均与提交相符。`deployed-source.tsv` 保留原始读回。`acceptance-live.json` 同时证实新 runner 已脱离提交连接等待旧任务边界，旧 runner 与原 73 格队列当时仍处活动状态。

## 生产切换核验

独立读取了 2026-12-11 10:25:44 UTC 成功落盘的 `handoff-live.json` 和 10:27:03 UTC 的 `after-handoff-live.json`。PU 第 384 步正式训练在切换前已持久提交，共 1,536 个窗口。旧 runner 保留真实 INTERRUPTED 终态，最后检查确认 workgroup 为空。信号记录逐 PID 核对，只涉及已冻结协调器和在未批准 BF16 验证门等待的 PU 包装进程。四个 GRID worker 均已经正常退出，旧协调器未恢复调度，实际 wait exit code 为 0。Instruments QU、Toys QU、Beauty Beam-QU、Instruments Beam-QU 分别在 581、545、482、381 保存 checkpoint。新的服务端 runner 在独立连接中保持 RUNNING，队列已使用新 job 身份。

## 正式 QU 首步

主控 T00 采集于 2026-12-11 10:33:26 UTC，独立 SSH 采集结束于 10:34:11 UTC。QU attempt-001 的正式训练进程 PID 86706 在 GPU1 完成第一步和四个窗口，耗时 239.93250807 秒。448 个 LoRA 张量全部改变，冻结计数保持，所有目标和梯度健康字段有限，最大重放 ratio 偏差为 0。训练下标符合冻结等价训练轴，QU 初始固定 B0 reference digest 及训练轴 SHA-256 分别与原 PU 初始训练记录相同，且 QU 没有上一次训练 attempt 或 checkpoint 恢复指针。GPU0 同时运行原 PU 的第 384 步 BF16 验证，三条已读取 GRID 从各自原 checkpoint 恢复。见 `QU-first-live.json` 和 `QU-first-health.json`。

主控 T15 在 10:48:27 UTC，独立采集结束于 10:48:47 UTC。QU 的同一正式进程已到第 4 步，优化器更新中位 248.87461751 秒，四步的最大 ratio 偏差保持 0。PU 已进入 GPU0 的 BF16 正式评价，同一时点三条观察到的 GRID 均完成 600 步并在本身的正式测试条件处继续。

## 生产窗口最终判定

通过。主控三次服务器读回为 10:33:26.252202、10:48:27.207741、11:03:27.318536 UTC，覆盖实际 1,801.066334 秒。QU 的同一正式 attempt-001、同一进程与同一 GPU 完成步数分别为 1、4、8。第 8 步共消耗 32 个固定排程窗口，逐步 loss、gold NTP、KL 和裁剪前梯度有限，最大 replay ratio 偏差为 0，训练步时中位数为 252.9711754795 秒。三次独立 SSH 原始采集分别完成于 10:34:11.860298、10:48:47.948950、11:03:44.153079 UTC，训练日志逐行与主控记录一致。T30 仍在第 1 段训练，QU 第 64 步验证与全量评价尚未发生。

窗口结束时，PU 已进入 BF16 正式评价，GRID 有 52 格完成、3 格活动、1 格在等待恢复、16 格待派发。正式观察和本地接续 fixture 的范围独立。

独立原始记录见 `QU-first-live.json`、`QU-mid-live.json` 和 `QU-final-live.json`。复算见 `QU-independent-health.json`、`QU-official-window-reviewed.json` 及其脚本；报告与生产源码同属固定 242bb992b8a23805e0b3f64518c3d6a80ecda026。
