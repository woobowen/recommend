# LETTER Beauty LLaMA ED：T30 独立控制层复核

**结论：`PASS`（限独立 control T30 复核）。`T30_CONTROL_OBSERVATION: PASS`；`GATE_MECHANICAL_BINDING: PASS`；`FORMAL_AUTHORIZATION_PROVENANCE: PASS_FROM_FULL_TASK`；`EVALUATION_HANDOFF: NOT_YET_OBSERVED`。** 完整当轮任务独立支持正式执行授权，三次原件支持首次接收、脱离客户端及同一 attempt 连续运行至 T30。程序实际只绑定指定摘录，未把完整授权纳入 gate 或实收请求输入；不把本次复核结论外推为评价已接收或正式实验完成。

本复核直接解码、复算本阶段 `gate/`、`raw/`、`frozen/` 中的原件，不以主作者分析作结论依据。初审未读取完整任务，故当时只能认定指定摘录单独不足；补核在首启前保存的 `task-user-original.txt` 后收口，并核对包内副本。未 SSH、重跑模型、修改现场或使用 Git。本篇不复算全量训练数值，不认证 T30 截止之后的现场。

## 1. 固定绑定与准入

- 执行提交 `00693c7b793a5f2e6528159efe1617155bc36e50`；`frozen/SOURCE.sha256` 为 `d138b79c03f424215be46cfe7808cbe0b44e7b1140f8c8a05ca5334806dfe2a5`。清单 331 项，本地存在的 27 份源码/配置逐字节命中；其余核的是清单及实收请求中的摘要，不是本轮重读远端文件。前代清单交叉对比为 322 项相同、9 项仅控制/说明变化；旧 12 人 preflight 的两个回执和旧清单均匹配 readiness 引用，不是本轮正式结果。
- `gate/` 六份原件的字节 SHA-256 与 `raw/launch/start.stdout` 的部署回读一致；该回读显示目录 `0700`、记录 `0600`。程序的 `raw/launch/start-r1.stderr` 给出 `formal_execution_gate: PASS`。三角色摘要形成 readiness → 网页复审 → 用户登记的依赖链；源提交、SOURCE 摘要、正式 output 和 GPU UUID 与实际计划/请求一致。网页复审原文明确写有 `WEB_SECOND_REVIEW: PASS` 并给出对应执行提交、SOURCE 和 readiness 摘要。
- **当轮直接授权已独立核实。** 启动前保存的 `task-user-original.txt`（23,482 字节，SHA-256 `1636655ce7be9637ef72571c4c585fd7446fff5006ac3cbd85aefa1d3857425e`）第 3、7、17、21、386 行要求本轮直接执行（不只给计划）、授权固定版本的完整正式链及正常自动接续，并要求 T30 后结束的是本地主动监视，不是服务器计算。第 36–37 行的执行提交及 SOURCE 摘要与实际计划一致；第 112–132 行的批准预算与冻结配置一致。它是直接授权的证据，不靠网页 `PASS` 或登记字段替代。
- **指定摘录与实际门禁边界。** `task-user-original.txt:25` 与 `:27` 的标记之间，第 26 行原始 737 字节（保留行尾）与 `gate/formal-authorization-original.txt` 逐字节一致，SHA-256 `36b5b7736c26b1434facddaaeb30c2a85b194b5d6271ce76b934577ad9da921d`；其字面确是请求生成提示词的历史段落，单独不足以证明当前直接授权，但它正是完整任务指定保存的摘录。网页复审指定段（第 55–65 行）亦逐字节匹配对应 gate 原件。三次实收请求的 342 项输入均含授权摘录摘要，不含完整任务的路径或摘要。冻结 `formal_gate.py:140`–`146` 验证登记字段、绑定与原文非空，不验证自然语言授权。保留完整任务作为独立审计证据，保留历史 gate、实际请求和接收回执，**不得回填、替换或声称完整任务当时已入 gate inputs**。

## 2. 首次接收、round 0 与 detach

- `raw/launch/start.exit` 为 `1`，staging 中对应的 `start.stderr` 为空、包内省略；`raw/launch/start-r1.stdout:1` 记录 round 0 是非交互服务器 PATH 无 `jq`、未调用 `chain start`。根因来自后续启动回执的说明，并非 round 0 stderr 直接记录。r1 启动包装的 `raw/launch/start-r1.exit` 为 `0`，在 `10:30:12 UTC` 只返回 controller 已启动、`WAITING`、尚无 runner；**首次实收以其后的 runner 原件为准**。没有证据表明 round 0 已产生一次正式 runner 消耗；实收请求的 prior ledger 为空，r1 包装并非训练的第二次 attempt。
- 正式 `letter-beauty-v2-ed-formal-20261204-formal-train-r1`：`accepted_at=10:30:13.307961Z`，`received_at=10:30:13.311262Z`，`claimed_at=10:30:13.414697Z`，`started_at=10:30:13.417119Z`（2026-12-04）。三次原件中 `accepted.json`、`attempt.json`、计划、两份请求和训练 phase journal 均逐字节稳定。`raw/launch/independent-reconnect.stdout` 在 `10:30:31Z` 独立查询到同一 job 已 `RUNNING`，也列出实际接受与状态文件。包内 `raw/launch/` 的非空回执与 staging 原 `raw/` 文件逐字节相同。
- 两份请求原字节 SHA-256 分别为 runner `436aaacf099bfb5c1681cea549f6260c7658cf1bba6f89462167a5542a5232f4`、controller `e49dca49fa8d20434e66c626abe2c3cd6cbe7d9e9a9d43b17049701489ff09e8`；JSON 内容相同，重算 canonical 请求摘要为 `4e1571df3c113a0232ed2cf7e4d0e022a12398e5a8d0632a5264f7f92c0b4a04`，匹配接受、claim 与 query。raw `runner-status.json` 不含 canonical 字段，勿误作第三份原件摘要。342 项输入包含固定源码/清单、实际 gate 六份记录、旧预跑证据、持久计划。实收请求的 deployment 摘要和接受回执的 runner 摘要分别命中 `frozen/deployed-runner/` 对应原件；cwd、解释器、formal/train/attempt 1、GPU、gate 和 config 与实际 phase/effective 记录交叉一致。训练子入口无 `--resume` 或 `--bounded-interrupt`。
- 三次 `/proc` 捕获的 boot ID、PID、start ticks、PGID 和 SID 保持一致：controller `3688228` 与 supervisor `3688236` 各自 `PPID=1` 且是自己的会话首进程；pipeline `3688238` 是 supervisor 的子进程但另建会话；训练 `3688247` 是 pipeline 子进程且在同一 worker PGID/SID。四进程无控制终端，stdin 为 `/dev/null`，stdout/stderr 同目标。与 `chain.py:306` 和冻结 runner `submit`/`supervise` 的拆离方式一致。此结论不外推服务器重启或控制进程异常退出后仍自动恢复。

## 3. 同一 attempt、观察窗口与保护

staging 的三个 `raw/*.capture.json` 各 15 个嵌入成员，均重新解码并复算大小/SHA-256；包内对应 `observations/{t0,t15,t30}.observation.json` 及引用的成员，原包装按 `INDEX.md` 的方法复原。三份日志的早期字节为后续捕获的前缀。三次控制及运行查询均为 train `RUNNING`、controller/supervisor/worker/workgroup 活跃、无 stop、evaluation `WAITING` 且无评价 runner 接收记录；运行中 `cleanup_verified=false` 不等于已发生清收故障。

| 原件 | 停止纳入起点 UTC（2026-12-04） | 自首个更新 | 最末更新 step | 已绑定卡显存 |
|---|---|---:|---:|---:|
| `raw/t0.capture.json` | 10:32:07.491286 | 0.857 s | 1 | 16,990 MiB |
| `raw/t15.capture.json` | 10:47:07.135655 | 900.502 s | 52 | 17,072 MiB |
| `raw/t30.capture.json` | 11:02:41.842621 | 1,835.209 s | 108 | 17,074 MiB |

`work.log` 首个 optimizer update 为 `10:32:06.633867Z`（05:32:06.634 EST）；step 108 本身也在该起点以后约 1,832.407 秒。窗口不计模型加载，捕获为三次有独立时间范围的快照，不把它们称为原子观测或逐秒资源采样。三次绑定 RTX 4090（PCI `86:00.0`）的实际 CUDA compute PID 都是训练 `3688247`。submit/worker 首启记录的绑定卡 compute 清单为空，可用约 2.416 TB，超过 28 GiB；窗口内 `/data` 可用 `2415674064896` 字节，runner 日志所在 `/` 最低 `545087070208` 字节。冻结代码在 controller 提交和 worker 子阶段边界复查 GPU 与共享锁，使用 28 GiB 首启/8 GiB 运行阈值；运行保护约每 15 秒检查，磁盘越界或超时分别走退出 75 或 124，runner 独立负责进程组清收。窗口没有触发保护；没有现场故障注入，也未直接观测共享锁 FD。

## 4. 预算、后续交接与异常边界

- 事实：三次实收训练请求 `219600 s`（61 h）；训练 phase journal 的启动限额 `216000 s`（60 h，含四次验证）；无 prior attempt、无预扣 CPU。未结束，不把启动限额或 T30 活跃时间写成最终耗时。冻结限额为评价 runner `176400 s`（49 h），生成 `172800 s`（48 h），metrics/comparisons 各 `600 s`，全链累计 `396000 s`（110 h）。评价数值是冻结配置，不是已接收评价的实测账。
- `formal_budget.py:57` 按同一提交/输出、连续 attempt、canonical 请求与已证实清收的终态入账。runner 预算取本阶段与全链剩余较小者；子阶段用各自 journal 扣减，硬杀缺尾记由阶段启动到 runner 终态计；CPU 子预算独立并留足未完成 CPU 与清收余量，CPU 又已在评价 runner 墙钟内，不额外重复加一次。无活跃 runner 的等卡/暂停不计此账。不跨阶段借额；异常终止后的真实超时和清收耗时仍须以最终账本实查。
- `chain.py:227`、`pipeline.py:48`：正常交接要求训练 `SUCCEEDED`/exit 0、supervisor/worker/worker group 均退出并完成清收、四次完整 Normal 验证（各 44,726 真样本）、最低 loss 选中状态与冻结评价资产 hash 通过。`raw/handoff-assets.json` 是已有无 GPU 的资产回查记录，可佐证准备情况，不能代替实际交接重检或正式选模。评价提交复用同一输出、GPU、gate、持久计划，并将 `training/complete.json` 摘要加入实收请求；无额外 T30 网页审核门槛。卡忙进入 `WAITING_FOR_GPU`，约 900 秒复查；stop 阻止未来提交，不杀已接收 worker。T30 尚没有完整训练验证或评价接收；以后应补训练终态/清收和选模、评价实际请求与首次接受及其剩余账本，禁止用旧 preflight 或 dry-run 充当正式交接。
- 没有观察到训练中途重启、换 GPU、stop 或 supervisor 消失。controller 消失可能不打断已接收训练，但不能保证未接收评价自动推进，须先核原计划/原 job；runner 丢失监督或清收不明不会自动重试。另有一个发布用语边界：冻结 runner `query` 在 `:270`–`:276` 遇已接收/运行但 supervisor 消失时，会写 `control-loss-observation.json`；它不提交/恢复计算，但不能标成任何分支都零写入。此次已捕获的查询是健康分支，未调用任何新查询。

发布时区分「完整任务独立证实直接授权」与「实际 gate 只绑定指定摘录」，并保留两份请求原字节和 canonical 摘要口径。原始捕获内的 `bytes_b64` 不是脱敏；须解码审查请求、日志、进程参数和授权原文，不发布凭据、全环境、无关私人内容或嵌套传输包；若须出公开脱敏副本，保留范围、来源、摘要及与受限原件的映射。
