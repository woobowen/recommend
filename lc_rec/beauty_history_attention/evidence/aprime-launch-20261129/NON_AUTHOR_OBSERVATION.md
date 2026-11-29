# A′ 正式作业启动后非作者审核

**启动及持续运行阶段通过。** 审核者 `/root/review` 在 2026-11-29 12:32:56 EST 重新连接 `new-server`。正式 attempt 1 仍为 `RUNNING`，最新记录为 optimizer step 650 / 8,214。11:18:44 EST 服务端启动后，runner 保持同一个 job、请求和进程组。

| 观测 | America/New_York | 最新 step | 训练 loss | 梯度范数 | GPU 显存 MiB |
|---|---|---:|---:|---:|---:|
| T15 | 11:33:58 | 110 | 4.2081 | 3.2102 | 18,862 |
| T30 | 11:49:00 | 250 | 3.7584 | 2.9266 | 18,862 |
| T45 | 12:04:02 | 380 | 3.3365 | 2.9650 | 18,862 |
| T60 | 12:18:55 | 520 | 2.9600 | 2.9264 | 18,862 |
| 非作者复查 | 12:32:56 | 650 | 2.7715 | 3.1165 | 18,862 |

T15 到 T45 的原始观测相隔 30 分 04 秒。T15 到 T60 对应 optimizer 事件相隔 45 分 11 秒，step 110 增至 520。直接读取服务器 rank0 日志，核对了 step 10 至 650 每 10 步的 65 条记录。记录时间严格递增，梯度范数及学习率均为有限值。首条 optimizer 事件到独立复查对应事件相隔 70 分 53 秒。四次原始观测及独立复查均对应 GPU 1 的同一 RTX 4090 UUID 和训练 PID，复查时工作卷可用空间为 2,573,887,619,072 字节。当前能与 B 正式日志逐项对应的 40 个 micro-batch，其 input IDs、labels、历史 mask 和形状摘要一致。

## 断线后继续运行的证据

- 直接读取已部署 runner 和 deployment 回执并校验 SHA-256。提交入口和 supervisor 分别用 `start_new_session=True` 启动下一层，关闭继承的文件描述符，stdin 指向 `/dev/null`，输出写入服务端 `supervisor.log` 和 `work.log`。
- 用新 SSH 连接检查实际 PID、PPID、PGID、SID、TTY 和标准文件描述符。supervisor 3606464 的 PPID 为 1，worker 3606465 处于独立会话，训练子进程 3606494 属于同一 worker 进程组。三者均无 TTY，fd 0 为 `/dev/null`，fd 1/2 指向对应服务端日志。原提交 SSH 已结束，其后各次连接持续观察到同一进程身份和更新进展。
- 核对原始请求、`accepted.json`、runner 查询和服务器留存的训练 argv。规范化请求 SHA-256 为 `a9eec2e2242d9741dcb1d3f61f8153d52f8900fd2c1e60c21de25d5e51013e81`，冻结提交为 `63682a62453219029f04919bac24a440baea1c0e`。当前 GPU 进程的 `/proc` argv 与训练执行回执完全一致，使用相同预训练基座和 causal 配置从头训练。请求启用离线模型和 tokenizer 加载，服务器持有源码、输入、写入路径和超时监督。
- 当前证据支持关闭本地 Codex 或 SSH 后由服务器独立续跑。接手时按原 job ID 和 attempt 1 查询。服务器重启或运行失败时，依据该作业终态和实际完整 checkpoint 确定接续点。

## 尚待正式验收

作业处于第一 epoch，首个正式验证和 checkpoint 边界为 step 2,053。复查时尚未进入选模、五条件生成、全量 CPU 复算和配对统计。正式结果、A′／B 对照、终态退出与清收、最终审核包仍待各自的证据。

原 job ID 为 `letter-beauty-v2-history-attn-formal-a-prime-letter-beauty-20261129-r1`。证据见 [独立检查明细](nonauthor-stage-checks.json)、[实时 SSH 复查](nonauthor-refresh.json) 和 [rank0 原始日志完整行前缀](nonauthor-events-prefix.rank0.jsonl)。
