# LETTER Beauty LLaMA ED 正式执行

最终执行版本由[收尾报告](evidence/closeout-20261204/FINAL_REPORT.md)和部署回读给出。2026-12-04 收尾授权涵盖实现、验证和发布。最终网页二审与正式启动授权各自等待真实记录。

## 冻结和用卡

执行快照部署在 new-server 的 `/data/bwwu/lc-rec/beauty-llama-ed-20261203/releases/FULL_COMMIT`，目录只读并逐项核对 `SOURCE.sha256`。从 WSL 项目 Git 根调用 `bash lc_rec/beauty_llama_ed/tools/deploy_snapshot.sh FULL_COMMIT` 可重现固定源码部署。已有快照用同一清单回读。程序沿用接受过验证的 Beauty runner、LETTER 解释器、LLaMA revision、Beauty 数据、V2 replay 和固定 A/A′/B 结果。正式状态从固定 LLaMA、原 tokenizer 和确认的 seed 初始化。

在 new-server 的执行快照根运行以下入口。未来收到正式启动指令时，由执行方登记已审阅的两份真实原文，核实际空闲 RTX 4090 UUID，固定一个 `formal-*` 输出根，并发出这一条启动命令。

```bash
/usr/bin/python3 -B -m lc_rec.beauty_llama_ed.chain start \
  --commit "$ED_COMMIT" --gpu "$ED_GPU_UUID" --output "$ED_OUTPUT" \
  --formal-gate "$ED_GATE" --formal-gate-sha256 "$ED_GATE_SHA256"
```

`start` 保存计划并在服务器启动独立会话。控制进程使用冻结的 LETTER 解释器，持有文件锁，stdin 关闭，日志写入 `$ED_OUTPUT/chain/controller.log`。两个实际作业通过既有 runner 管理。控制进程确认原训练 job 的成功终态、退出码、进程组清收、四次完整 Normal 验证、最小 loss 对应状态与评价输入身份，然后以同一门禁交评价。绑定的卡暂忙时进入 `WAITING_FOR_GPU`，保留计划和原 job，每 15 分钟复查实际资源。存储、产物、版本、门禁及不明确的 runner 终态都会阻断提交，并保存原因。服务器重新启动或控制进程丢失时按原计划恢复观察，已有 runner 请求原地识别。

```bash
/usr/bin/python3 -B -m lc_rec.beauty_llama_ed.chain query --output "$ED_OUTPUT"
```

`query` 只读返回链状态和正式 runner 观察值。实际请求、阶段状态和资源读取在输出根与 `chain/` 下保存。runner job ID 为 `letter-beauty-v2-ed-${ED_OUTPUT##*/}-formal-{train,evaluation}-rN`，日志位于 `/home/bwwu/grid-audits/sid-extensions-p0/jobs/JOB_ID/work.log`。同一计划可重复调用 `start`，提交响应丢失先按原请求字节与 ID 查询。确认干净失败后需要恢复计算时，由操作方针对同一输出根调用 `chain resume`，使用该计划现存授权及剩余预算。动作 `chain stop` 写入停止后续提交的持久标记，已接受 worker 由 runner 继续执行至退出或其已设限额。普通观察间隔为 15 分钟。只有训练和评价均通过产物校验和清收，整链才标记成功。

### 准入记录

`gate.json` 位于私有服务器目录 `$ED_SERVER_ROOT/authorizations/$ED_COMMIT/${ED_OUTPUT##*/}/`，补充记录和原文与其同目录。所有记录包含字节 SHA-256，门禁在构造真实请求和 worker 执行时再次复核。生产入口使用 trusted server operator 对真实用户指令和网页结果的来源核验，以及 owner-only 目录、摘要和精确运行绑定。

| 记录 | 必要绑定 |
| --- | --- |
| `gate.json` | `schema: 2`、`experiment: LETTER-Beauty-LLaMA-ED`、`source_commit`、`source_manifest_sha256`、`formal_output`、`gpu_uuid`，三种角色各为 `{path, sha256}) |
| `implementation_ready` | `kind: IMPLEMENTATION_READY`、`status: PRE_FORMAL_READY_PENDING_WEB_REVIEW`、相同源码和清单、实测 `preflight_equivalence` |
| `web_second_review` | `kind: WEB_SECOND_REVIEW`、`status: PASS`、相同源码和清单、`reviewer`、`implementation_ready_sha256`、网页原文 `evidence: {path, sha256}) |
| `formal_authorization` | `kind: USER_TASK_FORMAL_RUN`、`formal_run_authorized: true`、相同源码清单及 `formal_output` / `gpu_uuid`、`web_review_sha256`、最新授权原文 `evidence: {path, sha256}) |

内部准备记录来自本轮实测。上一轮原回执仍指向 `d372569b26a377db598d5e6cdc9b57b195e1ca71`。新启动只接受经原始部署清单与新快照实查证明的相同研究载荷，及固定旧预跑提交的原始生成和完整发布回执。模型、配置、数据编排、生成、评价或外部依赖漂移需要重建证明。门禁还要求最终版本的网页审核和未来正式指令。用 `launch formal --scope formal --stage {train,evaluation}` 加实际 commit、GPU、输出根和 attempt 可打印 dry-run；真实正式提交唯一入口为 `chain start`。

## 资源、恢复和历史口径

| 限额 | 时间 |
| --- | ---: |
| 训练及完整 Normal 验证子阶段 | 60 h |
| 训练 runner 全部 attempts | 61 h |
| 五条件生成子阶段 | 48 h |
| metrics 和 comparisons 子阶段 | 各 600 s |
| 评价 runner 全部 attempts | 49 h |
| 全链累计有效 runner wall time | 110 h |

盘空间起步 28 GiB，运行低于 8 GiB 时触发保护。子阶段和 runner 分开扣减。每一轮 prior attempt 的实际墙钟耗时只在整链扣一次，生成和 CPU 的内部时钟分别从各自额度扣减。被硬停止且缺最终阶段记录时，从原阶段启动时间计至已证实 runner 终态。等卡和显式暂停期间没有活跃 runner，继续保留其服务器状态。剩余额度必须覆盖待运行的 CPU 预算和 runner 清收；无剩余的未完成阶段拒交。各内部限额保持独立。按完整 checkpoint 恢复，采用正常原子发布确定的训练状态、预测块及 CPU 结果。正式 GPU 超时可以中断写入，部分文件留做诊断。

旧内部 58/46、runner 59/47、整链 106 小时保留在历史报告。修复路径约 75.7713 小时是有界实测外推，历史保守训练 59.3275 h、生成加原 CPU 余量 47.7181 h。新配额解决该历史配置约束，未增加训练轮数或生成规模。

ED 四轮 Normal 选模每轮聚合 44,726 条真样本。尾批保持 8 行 forward，来自 6 条真样本的 30 个监督 token 进入 loss 与分母。历史 Beauty A′/B 用旧尾批聚合，缺对应逐行 loss，选中 checkpoint 是否受差异影响无法从现存记录确定。参考[实验语义及证据限制](README.md)。
