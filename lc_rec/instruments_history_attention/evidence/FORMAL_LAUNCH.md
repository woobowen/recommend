# Instruments B 正式执行入口

本轮预跑与正式输出各自拥有独立身份。网页 GPT 二审及用户正式授权均须绑定下述计划。正式作业使用现有服务器 runner。

- 固定执行版本 `6a80a381b867ccfc1faada494edb01af48bedbc2`
- 固定 `SOURCE.sha256` 摘要 `6467fb12cb68bcf0dbd3f277f6a1f6cf6e72b66b5b1dd429c5ed1ce26d570143`
- 计划 SHA-256 `aa730d107b9c273d133cc06977f953ef3fb52950eb9b0e6477c66cbb8c2601ea`
- GPU 1，UUID `GPU-59cac3bd-3645-668b-79c8-839e0d878893`，进程内 `cuda:0`
- 首个正式 job `letter-instruments-history-b-formal-20261201-r1`

## 经网页二审并收到正式授权之后

保存真实网页审核和用户授权的引用，计算两个 JSON 文件的 SHA-256。两个文件均置于本任务的 new-server `inputs` 目录，使用绝对规范路径和当前账号权限。以下列出脚本读取的字段。

| 文件 | 必要字段 |
|---|---|
| 网页审核 JSON | `experiment_id`、`run_commit`、`plan_sha256` 与固定计划同值。 `web_second_review` 为真实通过的 `PASS`，`review_reference` 指向实际二审。 |
| 正式授权 JSON | `experiment_id`、`run_commit`、`plan_sha256` 与固定计划同值。 `formal_run_authorized` 为用户明确同意后的 `true`，附实际 `user_authorization_reference`、`web_review_path` 和 `web_review_sha256`。 |

通过既有 Windows OpenSSH 登录 `new-server`。下面的命令在服务器执行，`authorization` 指向真实授权文件。先执行 `gate` 复核固定版本与资源。 `submit` 再次核对载荷、资源、历史结果和授权，才登记正式 runner 请求。

```bash
set -euo pipefail
root=/data/bwwu/lc-rec/instruments-history-attention-20261201
commit=6a80a381b867ccfc1faada494edb01af48bedbc2
plan="$root/inputs/plan-$commit.json"
plan_sha=aa730d107b9c273d133cc06977f953ef3fb52950eb9b0e6477c66cbb8c2601ea
authorization="$root/inputs/<已核实的正式授权文件名>.json"
auth_sha=$(sha256sum "$authorization" | cut -d ' ' -f 1)
python=/data/bwwu/envs/letter-20261110/bin/python
cd "$root/releases/$commit"
entry=("$python" -B -m lc_rec.instruments_history_attention.formal)
args=(--attempt 1 --plan "$plan" --plan-sha256 "$plan_sha"
      --formal-authorization "$authorization" --formal-authorization-sha256 "$auth_sha")
"${entry[@]}" gate "${args[@]}"
"${entry[@]}" submit "${args[@]}"
"${entry[@]}" observe --attempt 1
```

收到 `ACCEPTED` 后，重新 SSH 连接并用 `observe --attempt 1` 核对实际 worker。正常每 15 分钟只读查看同一个 job 的阶段、进程、日志尾和 GPU。若提交回执丢失，先查询原 job。runner 状态及日志目录为 `/home/bwwu/grid-audits/sid-extensions-p0/jobs/letter-instruments-history-b-formal-20261201-r1/`。输出目录由计划固定。

同一个 attempt 重复提交只回读原请求。发生清收完成的失败后，在同一计划与授权下用下一 attempt 接续。恢复训练加载最近完整 checkpoint 和原训练状态。若训练已完成，严格校验所选 adapter，并从已提交的生成分块或已完成的评价继续。正式成功须检查 `complete.json`、runner 终态、保留的 adapter、各条件完整候选、逐用户评价和比较统计。
