# 2026-12-11 执行范围收敛

本次用户授权完成所有 72 个 GRID 和 PU、QU 两个完整 LETTER Instruments LLaMA-7B A0 实验。Beam-QU、Beam-PU、PF、QF、PLU、QLU 保留研究矩阵、预跑、配置与历史身份，暂缓新领取、重试和阶段准入。重新开放需要用户另行明确指定方法。GRID 全部完成、GPU 空闲和协调器接续均不提供新授权。

| 对象 | 格数 | 说明 |
| --- | ---: | --- |
| 研究矩阵 | 80 | [冻结矩阵](../../formal_matrix.json)和原顺序 |
| 当前执行范围 | 74 | 三种 GRID 框架各 24 格，加 PU-LLaMA 与 QU-LLaMA |
| 用户暂缓 | 6 | 仅限上述 LLaMA 方法，同名 GRID 继续 |

## 生产控制

初次限制于 2026-12-11 12:54:22 UTC 写入，对应纽约 07:54:22 和北京 20:54:22。先核对六项均为 PENDING、无领取和目录，再为每个正式 job root 建立同 UID 的 0500 空目录。旧入口必须创建其下的 attempt 目录才可启动 wrapper，因此旧入口在模型加载前就会被拒绝。运行时矩阵加 `execution_scope_required`，原冻结 80 行、顺序、预算保持原字节，旧恢复入口要求运行时矩阵等于旧冻结矩阵而拒绝继续。运行时授权文件 `execution-scope.json` 绑定研究矩阵摘要及前一 runner。没有期限、自动扩展、指标触发或资源触发。

旧协调器 `ipa-formal-eight-20261211-01` 的队列与准入状态驻内存。新 runner `ipa-formal-scope-20261211-01` 于 13:00:24 UTC 进入服务器端受控交接过程，读取相同 campaign 和已持久化的范围。等待期间旧协调器继续处理活动作业，目录围栏拦截旧入口。在正式接管前，旧协调器自身仍有旧的预留决策。如果允许的 worker 意外提前退出，旧代码可能短暂尝试预留显存。这段风险由阶段接续窗口及物理围栏限制，新协调器过滤后消除这一分支。

交接在合法边界附近仅冻结旧协调器。PU、QU 的在途阶段先完成，阶段回执和 checkpoint 已落盘、下一阶段尚未获准入时才登记停留点。两者均安全后才请求活动 GRID 合作保存。旧 runner 验证不存在仍计算的子进程，并负责收尾旧协调器及已停在新阶段门口的 wrapper。新协调器验证同一矩阵、旧队列 SHA-256、源 commit、阶段记录及真实旧 runner 清理证据，然后恢复原有尝试；始终使用相同 canonical GPU UUID 文件。接续创建新 attempt，以原 checkpoint、游标、优化器状态、RNG 和阶段回执继续，历史尝试保留。

新版选择器在首次派发、RETRY 探测、真正创建 attempt 和未获准入的阶段都检查范围，暂缓方法也无法触发新版显存预留。生命周期状态沿用原有状态，`dispatch_eligibility=DEFERRED` 另行表达用户暂缓。已有尝试记录保留。六项实际在安装前均未开始。前置的目录围栏如果令旧代码写出 `spawn_failed`，只将已核实为无 Popen、同围栏 inode 的拒绝恢复成可理解的暂缓状态，保留旧尝试事件。

当前 74 格都通过技术验收后，`COMPLETE_WITH_DEFERRED` 退出码为 0，runner 校验进程组收尾，每个空闲 GPU 释放原租约。当前范围内真正失败或阻塞仍进入 `BLOCKED`。启动时必须读回范围，旧版本或缺失、回退的 policy 无法代替它。相同授权版本不能重开已收尾队列。

## 当前观察、定向验证与复核

最终现场读回为 2026-12-11 13:54:06 UTC（纽约 08:54:06，北京 21:54:06）。普通与 token-causal GRID 各 24 格完成，decoder-only 10 格完成、3 格活动、11 格待派发。活动 GRID 中 Beauty PF 训练至 593，Instruments 与 Toys Beam-PU 正在 last 评价。PU 已完成 384 次训练更新及六次验证，Normal 评价有 15,907／24,772 条完整用户记录，后续四条件由原 pipeline 继续。QU 首段已完成 49／64 次更新，本项完整目标为 384 次。没有当前失败或待恢复项，六项 LLaMA 均无 attempt、无计算进程、无已启动例外。两个原 UUID 锁仍由原协调器持有。逐格机读数据见 [生产摘要](production-summary.json)，生效回执见 [持久范围](execution-scope.json)。

截至最后观察，生产启动围栏已生效，旧协调器仍主写队列。安全阶段边界是替换旧协调器、保全在途进度所必需的条件。服务器已独立承载接续，新协调器实际接管、接管后的生产进度和 74 格自然终态尚待发生。按用户最新指令交付并结束在线监视。验证只走 CPU 进程和隔离的资源／队列模拟。项目非作者独立检查回执、源文件、模拟后的进程和部署身份。正式科学配置、模型、数据、SID、seed 和评价实现保持与各原 worker 版本一致。

已发布的 Beauty decoder-only Beam-QU 勘误保留，step 532 暂退，从 532 续完 68 步后进入评价。此历史事件与本轮范围无关，原始记录见 [八方法交接审核](../expansion-20261211/README.md)。

## 查询和接续

从 `wbw-sid-order` 的发布工作副本调用现有 Windows OpenSSH 入口。当前控制源码 commit 为 `4ee3510ba191eb644c8c3a619d7e1cfe264745a9`。原 GRID 和 PU worker 继续使用 `e73fd021ef48fcf033692c18a43312c65c304713`，QU 使用 `242bb992b8a23805e0b3f64518c3d6a80ecda026`。实际工作路径保持 `/data/bwwu/ipa-eight-20261209/formal-runs/ipa-72-grid-1-pu-20261210`。

```bash
python3 -B -m experiments.ipa_eight.formal_server query 4ee3510ba191eb644c8c3a619d7e1cfe264745a9 ipa-formal-scope-20261211-01
PYTHONPATH=. python3 -B experiments/ipa_eight/formal_evidence/scope-20261211/capture_scope.py 4ee3510ba191eb644c8c3a619d7e1cfe264745a9 ipa-formal-scope-20261211-01 scope-readback.json
```

运行期间只用查询入口。接续期间若新 runner 真实退出且外层状态证实其工作组为空，先核对原 runner、切换日志与已有交接回执，再以新 job ID 调用 `scope-handoff <commit> <new-id> ipa-formal-eight-20261211-01`。接管已经完成时，普通恢复用 `recover <commit> <new-id> <现有已清空的runner-id>`。这两个入口都沿同一 campaign 和持久授权。

将来仅在用户明确指定开放方法后，并且 campaign 无协调器独占锁时，才可从固定服务器 release 调用 `formal_scope <campaign> extend --revision <现版> --approval <明确授权记录> <明确方法>`。该入口检查排他锁、保留旧版本、核对原空目录的 inode 并只解除新授权方法的围栏，然后提升版本。更新后按恢复入口处理。隔离验证已覆盖只开 Beam-QU 时 PF 继续暂缓；生产上未调用。

ETA 使用 `estimate_scope.py` 复用原发布估算器，输入限定为 72 GRID 和两个授权 LLaMA，依据生产最近的训练更新和评价行数。GRID 快／中／慢假设取 4／3／2 个有效槽位，LLaMA 用已测训练速度与同域 E 的 BF16 五条件耗时。资源等待及交接暂停会进入最新观测或单列，区间为情景敏感度。技术产物就绪后的科研审核与下一方法由用户另行决定。

### 交付时点的中心估算

| 里程碑 | America/New_York | 北京时间 |
| --- | --- | --- |
| PU 五条件技术产物就绪 | 12 月 12 日 04:16 | 12 月 12 日 17:16 |
| QU 完成 384 次训练更新 | 12 月 12 日 09:22 | 12 月 12 日 22:22 |
| QU 完成末次验证并开始完整测试 | 12 月 12 日 09:42 | 12 月 12 日 22:42 |
| QU 技术产物就绪及 74 格收尾 | 12 月 13 日 07:40 | 12 月 13 日 20:40 |
| 全部 GRID 技术产物就绪 | 12 月 11 日 15:23 | 12 月 12 日 04:23 |

以上按 08:54 的观测外推，当前接续等待时间尚未实测，若下一阶段或 GRID 补位因接续延后，须另计实际等待。速率及快慢情景见机读摘要。首次启动、阶段提交与实际完成时间仍由服务器原始回执记录。
