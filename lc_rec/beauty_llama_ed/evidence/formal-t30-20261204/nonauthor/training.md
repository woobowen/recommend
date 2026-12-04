# Beauty LETTER LLaMA ED：训练 T30 非作者复核

**结论：PASS（仅正式训练 T30 过程）。** 固定执行提交 `00693c7b793a5f2e6528159efe1617155bc36e50`；job `letter-beauty-v2-ed-formal-20261204-formal-train-r1`，attempt 1。三次观察为同一训练进程，实际 T30 截面为 `RUNNING`，评价阶段为 `WAITING`。训练从 step 1 连续走到 step 108 / microbatch cursor 864；日志内的 LR、边界计数和有限性均符合固定 trainer。此 PASS 不代表训练、评价、网页审核或整链完成。

## 原件与独立方法

本轮输入仅为以下三份原始 capture。用 Python 标准库直接读取原件，按严格 Base64 解码全部 45 个内嵌快照，逐项复算字节数和 SHA-256；再逐行解析原始 `work.log`、检查所有非 JSON 行，并独立解析请求、状态、`effective.json`、`train-phase.json`、`/proc` 和 CSV。没有使用主代理分析脚本或结论，没有连接服务器，也没有启动任务。

| 原件 | 原文件 SHA-256 | `work.log` 字节数 |
| --- | --- | ---: |
| `raw/t0.capture.json` | `e576f582ac32a9e80f7b770e052ce08714badfec1cbea1a242203730da086680` | 2,180 |
| `raw/t15.capture.json` | `990127ea019710124fad26962dccf61a3e9c74219fb2f22c1518e39142250fac` | 16,542 |
| `raw/t30.capture.json` | `3c12036def24ac0fc075b3fb907e78a384eaa1f09b7d79b045894d33904bf7eb` | 32,326 |

三个 `work.log` 路径及 inode `5787332` 相同；较早原件的全部日志字节均为下一原件的精确前缀，三个截面都以完整事件结束。T30 日志 SHA-256 为 `9292639499b116a619e7b32360d20ef8c241a4995cb4898af6eb0801bf5e9bdd`；三次 `effective.json` / `train-phase.json` 字节各自不变。将 runner 请求按排序键、紧凑 UTF-8 JSON 重新序列化，得到 `4e1571df3c113a0232ed2cf7e4d0e022a12398e5a8d0632a5264f7f92c0b4a04`，与 acceptance、attempt 及三次 live query 一致。controller 请求与 runner 请求内容相同；请求绑定的 chain plan、source manifest、trainer 与两份配置的摘要对应预审锁定版本。

## 时间与真实进度

时间均为 **2026-12-04**；纽约为 `America/New_York`（EST，UTC−05:00）。以各 capture 的 `work.log.observed_at` 为日志截点，不拿整个 capture 的开始或结束替代。

| 事件/截面 | UTC | 纽约 EST | 累计 step / cursor |
| --- | --- | --- | --- |
| Runner 开始 | 10:30:13.417119 | 05:30:13.417119 | — |
| Train phase 开始 | 10:30:13.868996 | 05:30:13.868996 | — |
| `loaded` | 10:31:48.877246 | 05:31:48.877246 | — |
| 第一对事件完成 | 10:32:06.633947 | 05:32:06.633947 | 1 / 8 |
| T0 | 10:32:07.491551 | 05:32:07.491551 | 1 / 8 |
| T15 | 10:47:07.135812 | 05:47:07.135812 | 52 / 416 |
| T0 + 精确 30 分钟 | 11:02:07.491551 | 06:02:07.491551 | 106 / 848 |
| 实际 T30 | 11:02:41.842831 | 06:02:41.842831 | 108 / 864 |

T0→T15 为 899.644 s，增加 51 step（3.401 step/min）；T15→T30 为 934.707 s，增加 56 step（3.595 step/min）。T0→实际 T30 为 **1,834.351 s（30 分 34.351 秒）**，不是恰好 30 分钟；采用 `(T0, T0+1800 s]` 时新增 105 step，最后是 step 106。若从 runner 或 train phase 启动分别算精确 30 分钟，两者都只到 step 99 / cursor 792，不与采样 T30 混用。最后一对事件为 11:02:39.040954 UTC / 06:02:39.040954 EST，距离 T30 截点 2.802 s；相邻更新最大间隔 18.335 s（step 6→7）。

## 初始化、计数及数值复算

- `train-phase.json` 的 argv 与 trainer `/proc` argv 相同，并与 `effective.json` 的执行参数对应：`formal`、attempt `1`、固定 release cwd 和配置、无 `--resume` / `--bounded-interrupt`，日志无 `restored`。正式 phase / runner 限额分别 216,000 / 219,600 s。`loaded` 报告 79.648 s 模型构建时间（不是从 runner 启动到首步的时间）。`effective.json` 记录 LLaMA revision `4782ad278652c7c71b72204d462d6d01eaaf7549`、Beauty 数据/SID 文件身份、词表 32,965 / 新增 SID 965、recipe seed 42、cross seed 314159、int8 backbone；这些是本次执行记录，不是本轮重新读取远端资产字节的证明。
- AdamW 两组与 `model.parameters` 的 trainable 集合精确相等、无重复：FP32 470 个张量 / 323,608,576 个元素，466 个 regular，4 个 exempt（cross layers 7/15/23/31 的 `norm.weight`）；配置中的基准 LR 为 `2e-4`、weight decay 为 `0.01`。本轮不读取 optimizer state 或实测参数差值。
- 131,413 行按两个逻辑 rank 补到每轮 131,424 次呈现（11 次重复），每批 8 行得到 16,428 个微批；4 轮用 GAS 8，得到 8,214 step。epoch 边界 `(cursor, step, pending)` 为 `(16428,2053,4)`、`(32856,4107,0)`、`(49284,6160,4)`、`(65712,8214,0)`。T30 仍在第 1 轮，已记录 1.315% 的总更新、5.259% 的第 1 轮微批；没有跨 epoch 或 `selection` / `checkpoint` 事件，符合边界。
- 1 次 `loaded` 后有 108 对完整 `update`→`microbatch`，step 从 1 至 108，`cursor = 8 × step`，时间顺序正确。所有已记录的 LR、loss、裁剪前 grad norm 和微批计时均有限、非负；`critical_grad_norms` 均为空，符合正式路径。日志 loss 仅为每个更新边界最后一个微批，不是 8 批平均；两次边界之间未单独记录的微批没有直接观测值。
- `ceil(8214 × 0.01) = 83`，以 step 减 1 为 scheduler 索引。逐条复算了线性 warmup 与 cosine，全部 108 个 LR 在 `rel_tol=1e-13`、`abs_tol=1e-16` 内匹配。step 1/2/83/84/85/108 的实际 LR 分别为 `0`、`2.409638554e-6`、`1.975903614e-4`、`2e-4`、`1.999999925e-4`、`1.999957007e-4`；实际观测到 warmup 完成及进入 cosine。step 1 为 LR 0，不据此声称参数在首步发生变化。

| 观察段 | 边界微批 loss：均值 / 中位数 | 裁剪前 grad norm：均值 / 中位数 |
| --- | ---: | ---: |
| step 1–52 | 6.5269 / 5.7148 | 69.0086 / 34.0657 |
| step 53–108 | 4.4460 / 4.4790 | 10.4128 / 6.8744 |

两段均值和中位数均下降，并非逐步单调。全段 loss 为 3.4711–11.0022，grad norm 为 3.6637–695.2757；step 17 出现 695.2757 的有限裁剪前峰值，随后更新持续，不能把裁剪前值解释为裁剪后越限。T30 最后一项 loss / grad norm 为 4.0873 / 4.2027；这些短窗观测不代表收敛或验证改善。

## 进程、GPU、异常与限制

- 三次 boot ID 相同；controller `3688228`、supervisor `3688236`、pipeline `3688238`、trainer `3688247` 的 PID 与 `/proc` start ticks 均不变。trainer 的父进程为 pipeline，PGID/SID 均 `3688238`，runner 工作组记录吻合；pipeline/trainer stdin 为 `/dev/null`、stdout/stderr 指向同一 `work.log`。三次 live query 均报告 controller、supervisor、worker 及 workgroup 存活，未请求停止、无退出码；观察不到重启或换 attempt。
- 绑定 index 1 RTX 4090，UUID `GPU-59cac3bd-3645-668b-79c8-839e0d878893`。提交/启动资源快照无该卡 compute apps；T0/T15/T30 唯一列出的该卡 compute PID 为 trainer `3688247`，进程显存 16,980 / 17,062 / 17,064 MiB，整卡 16,990 / 17,072 / 17,074 MiB（总 24,564 MiB）；瞬时利用率 18% / 42% / 14%，温度 35 / 47 / 43 °C。`/data` 三次可用 2,415,674,064,896 字节，远高于 8 GiB 运行保护线。资源值是采样，不是连续极值。
- 读完三个截面的原日志：同样的 12 条非空非 JSON 启动行只有信息、分片加载进度、legacy tokenizer、PEFT 弃用和 bitsandbytes 局部 BF16→FP16 量化转换提示；后两次没有新增非 JSON 行。各次 `supervisor.log` 为空；无 Traceback、OOM、非有限数报错或退出记录。bitsandbytes 提示不等于全程纯 BF16，也不构成本窗口失败。
- 未审：T30 后的行为、四次完整 Normal 验证、checkpoint/最佳 epoch/恢复、生成/评价/结果、长时资源极值、逐参数初始化或梯度数值、所有远端资产字节及授权原文。未基于两段短窗外推 60 小时内完成或保证最终成功。
