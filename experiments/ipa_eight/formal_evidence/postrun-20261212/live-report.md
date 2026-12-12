# GRID／LLaMA IPA 生产状态、显存与预计收尾

截至 **2026-12-12 09:16:41 EST（14:16:41 UTC）**，74 个获准格中 **72 个运行终态完成、1 个运行中、1 个失败、0 个待派发**。完成项含 71 个 GRID 与 LLaMA PU。新版协调器正在推进 LLaMA QU。74 格之外的六个暂缓 LLaMA 均未启动。

| 数据集 | 普通 ED | token-causal ED | causal DO |
| --- | ---: | ---: | ---: |
| Beauty | 8/8 | 8/8 | 8/8 |
| Toys | 8/8 | 8/8 | 8/8 |
| Instruments | 8/8 | 8/8 | 7/8 |

## 实际作业、交接与失败

- 生产 campaign 为 `ipa-72-grid-1-pu-20261210`。新版 runner `ipa-formal-scope-20261211-01` 的 supervisor PID 91570 由 PID 1 承接。协调器 PID 91572 持有 campaign 独占锁和 GPU1 规范锁。生产队列记录新版 commit `4ee3510ba191eb644c8c3a619d7e1cfe264745a9` 和 2026-12-11 10:28:58 EST 的实际接管。交接 receipt、前任 runner 终态和 `execution_scope_adopted` 事件相互对应。前任 runner `ipa-formal-eight-20261211-01` 按既有交接机制退出为 `INTERRUPTED`，最后记录 `verified_empty=true`。
- Beam-QU、Beam-PU、PF、QF、PLU、QLU 六项 LLaMA 在已生效 scope revision 1 中为 `DEFERRED`。六格目录 inode 对应原围栏，均为 mode `0500`、无写权限、无文件及无 attempt。现场 GPU 和该工作组仅显示当前 QU。
- GRID Instruments causal DO 的 QF `attempt-001` 完成 554/600 次优化更新及 100、200、300、400、500 步验证。第 555 步已开始，worker 抛出 `old/current candidate replay differs by 0.010052144527435303 at row 124774`。队列于 2026-12-11 11:11:39 EST 记录退出码 1、`FAILED`、`worker_or_artifact_failure` 和 `cleanup_needed=false`。核查时 PID 94705 已退出，未取得测试终态。
- 当 QU 退出且清空工作组时，如果当前状态保持，`formal_dispatch.Queue.terminal()` 对含 FAILED 的授权集合返回 `BLOCKED`，协调器退出码 2，外层 runner 预期为 `FAILED`。若所有授权项均完成，代码会因仍有暂缓项返回 `COMPLETE_WITH_DEFERRED`。当前失败项无已安排重试，**74/74 成功完成时间无估计**。

## QU 当前进度及 ETA

- `attempt-002` 基于上一个 attempt 的 train-000064 已提交阶段恢复。六段训练收据和选模记录确认 **384/384 更新、1,536 训练窗口、6/6 验证**。验证步为 64、128、192、256、320、384，各 512 用户。步 64、128、192 的验证 Hit@5 均为 0.107421875，按最早最佳规则选中 64，末次 checkpoint 是 384。
- QU wrapper PID 94385 的子进程 PID 118093 从 06:55:20 EST 在 GPU1 测试所选 checkpoint 的 Normal 条件。09:12:38 至 09:16:41 EST 的两个只读样本中，完整 JSONL 尾部 row index 表示 **11,833 → 12,207/24,772 用户**，增加 374 行。09:16:41 的覆盖约为 Normal 的 49.3%，或五条件 123,860 个应评用户－条件对的 9.9%。S2、S3a、S3b、S4 尚未开始，已提交完整测试条件为 0/5。覆盖来自完整尾行的连续索引，最终全量检查需等测试完成。
- 以本次 QU Normal 发出测试阶段后的平均 0.694 秒/用户估计该条件余量，短窗口实测约 0.649 秒/用户。后四个条件用同一生产 campaign 已完成 PU 的相应实测耗时，按 QU 与 PU 的 Normal 速度比缩放。预计 Normal 于 **12 月 12 日 11:42 EST** 左右结束，QU 五条件结果及协调器收尾的中心估计为 **12 月 13 日 05:46 EST**，约剩 20.5 小时。快慢情景为 **12 月 13 日 03:39–09:58 EST**。区间考虑速率与课题原有阶段门等待，假定 GPU1 持续可用且无新失败。计算脚本为 `estimate_live.py`，详细输入和逐条件预测见 `live-eta.json`。

## GPU 和历史资源

| 设备 | 09:16:41 EST 总量 | 已用 | 可用 | 利用率 | 现场 GPU 计算进程 | 历史采样最高已用／最低可用 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| RTX 4090 GPU0 | 24,564 MiB | 1 MiB | 24,082 MiB | 0% | 无 | 23,561／523 MiB |
| RTX 4090 GPU1 | 24,564 MiB | 22,316 MiB | 1,768 MiB | 41% | QU Normal PID 118093，22,306 MiB | 23,349／735 MiB |

- 上表是本轮现场读数，GPU1 在 09:12:38 EST 的同样显存状态下利用率为 42%。没有观察到其他当前 CUDA 计算进程、GRID worker 或外部竞争。服务器的数据卷在 09:11:45 EST 采样可用约 2.0 TiB。
- 历史峰值来自同一 campaign 的 9,791 条原始采样，UTC 区间为 12 月 10 日 06:51:11 至 12 月 12 日 14:14:40。按已登记 attempt 标识汇总，GRID 峰值为单进程 1,242 MiB，每卡同时最多 2 个、两卡合计最多 4 个。LLaMA 峰值为单进程 22,306 MiB，每卡同时最多 1 个、两卡合计最多 2 个。各峰值来自对应采样时点。历史原始记录的哈希、行号、采样截取方式及峰值当时的进程计数见 `resource-history.json` 和 `read_resource_history.py`。
- 未对应本 campaign attempt 的进程历史采样最多为每卡 1 个，占用峰值分别为 GPU0 12,192 MiB、GPU1 22,306 MiB。事件记录有两次外部用卡导致的 GRID 暂停，也有为既有 LLaMA 留显存而进行的协作暂停。历史采样中内核 OOM 计数为 0，现有事件将当前 QF 回放失败归为 worker 错误。生产锁和 PID 回读未见前任或该失败 worker 残留。
- GPU0 空闲时的余量可匹配历史每卡最多两个 GRID 的用量，也能容纳一个具有既有同条件峰值的 LLaMA。GPU1 当前余量无法容纳第二个 BF16 LLaMA。单个 GRID 的历史峰值低于该余量，但稳定并发仍依赖原资源门和安全余量，预计收尾无额外并发需求。队列两卡均为 `no_dispatchable_grid_in_active_framework`，只剩现有 QU 的后续测试条件。

## 证据入口

- `live-observation.json`、`live-observation-latest.json` 是现行 `capture_scope.py` 的两次原始观测，含 queue、scope、worker 日志尾部、实际 GPU 数据和最近事件。采样是有时间戳的非原子读取。
- `process-lock-readback.txt` 包含只读 `ps`、锁和失败格最后两次 update 启动记录。`predecessor-terminal.json` 提取了各 runner 已有清理字段。
- `resource-history.json` 记录固定字节范围内资源和事件历史的机读整理产物。`live-eta.json` 记录 QU 的量化进度、时间预测和预期终态。
