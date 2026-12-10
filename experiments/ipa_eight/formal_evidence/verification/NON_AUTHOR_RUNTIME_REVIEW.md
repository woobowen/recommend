# 正式队列运行现场独立复核

我用新的 Windows OpenSSH 连接查询原 `ipa-formal-20261210-01`。2026-12-10 01:53:15 EST／14:53:15 北京时间的原始 observation，以及同次 runner query，确认固定执行 commit `e73fd021ef48fcf033692c18a43312c65c304713` 对应的 supervisor PID 4154616、调度器 PID 4154618 与独立 workgroup 均存活。队列已登记 73 项，72 个 GRID 与一个 PU-LLaMA 均为 `PENDING`，GRID GPU 回归也为 `PENDING`。服务器已接收且正在独立调度。

该次观察中，GPU0 `GPU-dfff0e95-1db6-e2f4-3431-55bb852fa0ae` 有外部计算进程，free 13,820 MiB，调度器处于外部资源等待。GPU1 `GPU-59cac3bd-3645-668b-79c8-839e0d878893` 由旧 `e-formal-20261208-01` 的 BF16 evaluator 占用，free 1,768 MiB，E 调度器 PID 3821631 仍持该卡 canonical FLOCK。原 E 五条件测试连贯写出 59,882／123,860 条，约 48.35%。这是原 E 的结果进展。

截至本次独立取样，新增 optimizer update 数为 0，可计入关键验收的训练监视为 0 分钟。正式 loss、梯度、验证、实际共卡吞吐及 30 分钟正式运行监视需以后续新 optimizer update 和对应原始记录核验。`independent-runner-query.json`、`independently-observed-formal.json` 保存该次原始回读，`independent-live-observations.json` 保存核验输入和时间边界。报告截止时间晚于本独立取样时，以之后的原始观测时间与实际更新记录为准。

我随后直接核对了 01:59:12 EST／14:59:12 北京时间的 `waiting-05.json`。73 项和 GRID GPU 回归仍在等待，实际新增正式更新仍为 0。GPU0 的外部 CUDA PID 在两次观察之间发生变化，仍有占用。GPU1 的 E evaluator PID 保持 4022370，原 E 预测继续推进到 60,454／123,860 条。

该份原始快照内的 append-only 调度事件显示，06:57:51.885587 UTC 进入 GPU0 空档确认，06:58:11.871220 UTC 恢复外部进程等待，用卡身份从旧 launcher 切换为新的 launcher 和 CUDA PID。观测空档约 20 秒，短于所需的 90 秒，PU 始终 `PENDING` 且尝试数组为空。这个真实现场验证了短暂空档的拒绝路径。资源满足时的 PU 自动启动通过受控模拟复核。

我核对归档截止原件 `cutoff.json`，其采样于 02:01:29 EST／15:01:29 北京时间开始。runner 仍为 `RUNNING`，73 项和 GRID GPU 回归保持 `PENDING`，`worker_evidence` 为空，新增正式更新和有效训练监视仍均为 0。GPU0 free 15,082 MiB，外部 CUDA 进程仍在运行。GPU1 free 1,768 MiB，原 E 的有效 FLOCK 与 evaluator 仍在，已写预测 60,676／123,860 条，约 48.99%。
