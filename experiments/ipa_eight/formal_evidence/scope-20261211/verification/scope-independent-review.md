# IPA 74 格执行范围的非作者复核

复核者是独立子代理 `/root/review`。控制代码提交为 `4ee3510ba191eb644c8c3a619d7e1cfe264745a9`，原生产协调器版本为 `242bb992b8a23805e0b3f64518c3d6a80ecda026`。我直接读取源码、运行隔离夹具，并从新的 SSH 连接查询生产。生产操作均为只读。本复核覆盖派发、恢复、终态和活动任务保护。

## 独立现场读回

2026-12-11 12:54:51 UTC 从 `zwlab-01` 读回运行目录和 `ipa-formal-eight-20261211-01`。持久策略在 12:54:22 UTC 生效，现场运行矩阵仍有 80 格并带 `execution_scope_required=1`。六个暂缓 LLaMA 的 job 根是同 UID 的空目录，权限均为 0500，inode 各异，队列中尚无 attempt。独立连接未发现这六项已启动的例外。保护生效后原协调器仍使用原提交读写队列，目录 guard 与矩阵保护提供过渡期启动拦截。

现场当时 GRID 为 57 COMPLETE、3 ACTIVE、12 PENDING。PU 维持 GPU0 的正式 Normal 全量评价，12:54:51 读到 10,819 条完整行，较部署前同一进程的 10,567 条增长。QU 保持 GPU1 的同一 train-64 进程，从已完成 update 34 增至 35。此观察同时核对三项 GRID 的步数／评价阶段、原来源发布路径和 canonical 锁 inode。进一步的 12:55:31 现场捕获给出 PU 10,876 行及 QU 已完成 update 35。原始提取见 `scope-independent-observation.json` 和 `scope-independent-observe-live.json`。

13:02:16 UTC 的独立新连接把服务器发布的六个控制文件 SHA-256 与当地 Git 工作副本逐一对应。新 runner `ipa-formal-scope-20261211-01` 由 PPID 1 的 supervisor 独立承载。其 worker 命令、版本、旧 runner 参数和 `scope_handoff_waiting` 日志对应。旧协调器仍在运行。原始输出见 `scope-independent-deployment.txt`。

## 代码和隔离验证

- 旧 `Queue.launch` 先持久记录 CLAIMED，再尝试创建 attempt 目录，随后才调用 Popen。在旧实现上逐项模拟六个 0500 目录，均在 Popen 前 EACCES。旧实现会留下 `spawn_failed`，新恢复仅在 guard inode 匹配、路径为空、确有 EACCES 且从未生成 process 时，将它记为围栏拒绝，保留原尝试记录。旧 `recover` 需整份活动矩阵与旧冻结计划相等，矩阵 guard 会拒绝旧恢复，旧 `launch` 的独占目录创建也会拒绝本 campaign 的重建。原始结果见 `scope-independent-legacy.py` 和 `scope-independent-legacy.json`。
- 新 `formal_dispatch` 在首次选择、已启动重试优先、等待重试、Popen 前以及阶段 token 准入都核对持久范围。两种互相先完成的情况均调用真实 `Queue.admit`，空闲卡的显存低于 LLaMA 启动阈值依然能够选择 GRID，并且原 GRID 没有收到 pause request。仍运行的另一种 LLaMA 可取得正式评价阶段 token。旧 RETRY、未启动 CLAIMED、缺失策略、允许工作失败及 74 格收尾均通过独立控制流夹具。原始结果见 `scope-independent-controller.py` 和 `scope-independent-controller.json`。
- `formal_scope_handoff` 通过 PID、start ticks、UID、boot ID 和 argv 验证旧协调器，pidfd 只冻结旧协调器。独立用真实 CPU 子进程分别模拟 PU 的 Normal→S2 与 QU 的 train-64→validation-64，核实两个 wrapper 在冻结后仍可到达未准入 gate。只有双 gate 均提交后才产生 GRID 合作暂停，保留 step 531 checkpoint。事先写入 pause intent 但未写 pause request 的恢复情形也通过。旧组剩余进程检查拒绝额外成员，手尾检查后才调用原 runner 的退出路径。原始结果见 `scope-independent-handoff.py` 和 `scope-independent-handoff.json`。
- 新恢复核对 predecessor 请求、已清空工作组、冻结 queue 的 SHA-256、scope 内容、每个 drained attempt 身份和 LLaMA pipeline SHA-256。恢复继承各任务状态和固定 worker source commit／release，协调器单独更新。再次运行作者的 `formal_scope_check` 和原 `formal_dispatch_check` 成功。作者夹具的作者身份与本复核独立，另一个源码级 subprocess 夹具覆盖双 gate。
- 后续开放通过 `extend`，需要新方法列表、明确审批文本、一致的 scope revision，并持有 campaign 与 policy 的排他锁。每个待开放根按原 UID、inode、device 和空目录核验后解锁，仅写入指定新方法。普通恢复拒绝较旧 scope revision，已收尾后相同 revision 也拒绝重复启动。仅在 CPU 夹具测试此路径。

## 审核结论与保留项

代码、定向验证和生产围栏读回通过。静态矩阵、训练及评价实现与活动 worker 的固定源保持原身份。生产观察中的两种合法 LLaMA 和 GRID 按原任务推进，没有重跑已结束格。

生产接管仍需双 LLaMA 到达已保存边界。隔离验证无法证明现场已发生 `execution_scope_adopted`、后续实际 step／评价行增长或 74 格自然终态。旧协调器中的显存预留分支位于 attempt 目录创建前。过渡期两张卡的合法 LLaMA 都在正常计算，未观察到为暂缓方法预留显存。若合法 LLaMA 在交接前异常退出，目录仍会在 worker 启动前拦截暂缓方法，旧协调器的短暂预算判断需从现场日志核查。接管完成后由新调度器的选择和准入过滤覆盖这一路径。

估算和现场实测各自保留。按 12:55:31 UTC 观察和现有 4／3／2 GRID 槽位模型复算得中心 ETA。它假设后续没有长资源中断，交接实际等待需要另计。原始脚本和结果见 `scope-independent-eta.py`、`scope-independent-eta.json`。
