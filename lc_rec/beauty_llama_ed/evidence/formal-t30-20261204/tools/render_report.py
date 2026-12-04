import json
import sys
from pathlib import Path


stage = Path(sys.argv[1])
window = json.loads((stage / 'observations/window-analysis.json').read_bytes())
assert window['duration_seconds'] >= 1800
assert not window['completed_validation_events'] and not window['resume_events']
points = window['points']
table = '\n'.join(
    f"| {point['label'].upper()} | {point['updated_ny'][11:23]} | {point['step']} / {point['epoch']} | "
    f"{point['observed_cursor']:,} | {point['sample_presentations_at_cursor']:,} | {point['loss']:.6f} | "
    f"{point['grad_norm']:.5f} | {point['lr']:.8g} | {point['vram_used_mib']:,}/{point['vram_total_mib']:,} | "
    f"{point['utilization_percent']}% | {point['output_disk_free_bytes'] / 2**30:,.1f} |"
    for point in points)
loss = window['loss']
grad = window['grad_norm']
last = points[-1]
seconds_to_validation = (16428 - last['observed_cursor']) / 8 * window['stable_seconds_per_update']
text = f'''# LETTER Beauty LLaMA ED｜正式启动与 T30 观察

**本轮结论：`FORMAL_STARTED_T30_OBSERVATION_PASS`。** new-server 真正接收 attempt 1，正式训练在同一次 attempt 连续更新超过 30 分钟。完整验证和正式推荐结果均未到时；这里的 PASS 只覆盖启动与训练健康窗口，不是全链完成或研究效果通过。

## 准入与服务器接收

- 执行 commit `00693c7b793a5f2e6528159efe1617155bc36e50`；`SOURCE.sha256` 摘要 `d138b79c03f424215be46cfe7808cbe0b44e7b1140f8c8a05ca5334806dfe2a5`。准备证据 commit `6ef30673b1208d1a51b571ea7463bd03f4136b4b`，原 readiness 摘要 `67b9a6d074f32b6ae6f79f195b347e2e7c4297565e20192aa08632c16a73e483`。本次不修改执行快照、研究配置或历史证据；报告发布提交不作为执行载荷。
- `task-user-original.txt` 是当前用户消息的原始 UTF-8 文本，含明确的「我现在正式授权」和本轮直接执行要求。`gate/*-original.txt` 来自同一消息的两对指定标记间连续字节，保留源 Markdown 的反斜线、换行与空行。授权门禁哈希绑定用户指定的原文摘录（其出处是历史提示词请求），并未把整个当轮消息作为 gate input；本次执行授权的直接原文见完整当轮消息，两者未回填或替换。网页 GPT 的最终准入判断与用户正式指令各自独立。门禁在真实 `chain start` 前及后续请求/worker 检验，非本地模拟 PASS。`raw/launch/` 保留准备检查与启动原文；`gate/` 可复算返回的摘要。
- `zwlab-01`，输出根 `/data/bwwu/lc-rec/beauty-llama-ed-20261203/formal-20261204`；训练 job `{window['job']}`；runner 持久 `accepted.json` 的 `accepted_at` 为 `2026-12-04T10:30:13.307961+00:00`，接收后进入 `RUNNING`。请求 canonical SHA-256 `4e1571df3c113a0232ed2cf7e4d0e022a12398e5a8d0632a5264f7f92c0b4a04` 将实际请求和接收原文绑定，与请求文件的字节 SHA 不同；controller 与 runner 的两个请求文件语义相同，序列化字节不同。
- 物理 GPU 1：RTX 4090，PCI `00000000:86:00.0`，`GPU-59cac3bd-3645-668b-79c8-839e0d878893`；`CUDA_VISIBLE_DEVICES` 只暴露该 UUID，训练进程内映射到 `cuda:0`。首启前该卡 1 MiB、无 compute 进程；GPU 0 有其他作业，未触碰。本轮无等卡，未宣称另有预约回执。
- 启动 SSH 于 05:30:12 退出；不同 SSH 会话 05:30:31 读到相同 plan、已接收 runner 和服务器持久训练日志。T0/T15/T30 的 `/proc` 原文：controller `3688228`、supervisor `3688236`、pipeline `3688238`、trainer `3688247`；三组会话无控制终端，四进程 stdin 均为 `/dev/null`。trainer 的 PID 也是目标 GPU 上唯一采集到的计算进程；controller/runner/worker 均不靠本地供给文件。

## 观察数据

NY 时间（2026-12-04、EST，UTC−05:00）。T0 为首个 optimizer 调用，时间 `{window['first_update_ny']}`；最后成对更新 `{window['last_update_ny']}`，同 attempt 窗口 **{window['duration_seconds']:.3f} 秒**。最终日志采集起点 `{last['cutoff_utc']}`；各观察点逐文件采集时间及 SHA-256 在 `observations/*.observation.json`。不同文件是分别读取，**不是原子全局快照**。

| 观察点 | 更新时间（NY） | Step / epoch | 日志微批 cursor | 样本呈现（cursor×8） | Loss | 裁剪前 ∥g∥ | 当前更新用 LR | GPU 总显存已用/上限 (MiB) | 瞬时利用率 | 输出盘余量 (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{table}

- Loss 是每个更新边界记录的第 8 个微批标量，**不是** 8 个微批的平均，也不是 epoch loss。全部 **{loss['all_logged']['n']}** 组均有限：loss min/max `{loss['all_logged']['minimum']:.6f}/{loss['all_logged']['maximum']:.6f}`；前 10 / 后 10 均值 `{loss['first_10']['mean']:.6f} → {loss['last_10']['mean']:.6f}`，中位数 `{loss['first_10']['median']:.6f} → {loss['last_10']['median']:.6f}`。裁剪前梯度范数范围 `{grad['minimum']:.6f}`–`{grad['maximum']:.6f}`；不是训练后的参数变化量。无 NaN/Inf 或异常退出；相邻更新最长间隔 `{window['gap_seconds']['maximum']:.2f}` 秒。
- `cursor` 为真实训练日志累计微批位置，与连续 step×8 一致；未记录边界之间正在处理的微批因此不计。每步 64 次呈现，首轮 131,413 个原始训练样本经补齐为 131,424 次呈现；四轮 525,696 次，计划 8,214 次更新。LR 第一个 step 为 0，83 步 warmup 后 step 84 首达 `2e-4`，之后 cosine；窗口内的每步均与有效公式吻合。`critical_grad_norms={{}}` 是正式模式，不用正式日志声称逐层 Q/K/V 梯度实测。
- `observations/objects/effective.json`、训练 argv 和 `loaded` 事件确认正式 r1 无 `--resume`、不是预跑起点；seed 42、cross seed 314159、共享的 32 层 int8 冻结主干、FP32 trainable（包括完整 embedding/head、LoRA 和 4 个 512 维跨注意力模块），既定 BF16 autocast。AdamW 466/4 个张量分组，正常训练 formal scope。当前材料不声称逐张量梯度取样或样本质量实测。
- `work-through-t30.log` 是原 `work.log` 从字节 0 到 T30 长度的稳定前缀，包含启动、全部已记录标量与提示。T0/T15 前缀的原始长度与哈希在观察记录中；按长度从 T30 前缀可逐字节复原，不重复打包。PEFT API 弃用、tokenizer legacy、bitsandbytes 的量化内部 BF16→FP16 转换警告保留；没有据此更改被审精度。未见显存、磁盘、竞争或数值保护触发。

## 预算、未到期工作与外推

- 实测稳定区间 step `{window['stable_first_step']}`–`{window['stable_last_step']}`（去掉首个更新后的前 300 秒），更新事件墙钟差 / step 差 = **{window['stable_seconds_per_update']:.3f} s/update**。不计完整验证和保存，至首个验证边界约 `{seconds_to_validation/3600:.2f}` 小时，8,214 步剩余纯更新约 `{window['remaining_update_hours']:.2f}` 小时。外推不含未来等待、故障、checkpoint 开销与实际吞吐变动。
- 完整 Normal 验证尚未到计划时间：首轮在 cursor 16,428（完成 step 2,053 后另有 4 个待累积微批），每轮 44,726 真行、尾部填充不计；无正式验证 loss、Recall/NDCG、正式候选、最终 checkpoint 或选模结果。五个条件各 22,363 用户及 CPU/对照后处理仍属已授权的将来阶段。
- 历史有界外推：全链约 75.77 h（更新 38.32 h、四次验证 4.33 h、生成 32.91 h，其余为加载、保存和 CPU 等）；不是正式实测，不与本次纯更新 ETA 叠加后当作完成承诺。有效硬限：训练+验证 60 h / runner 合计 61 h；生成 48 h / 评价 runner 合计 49 h；metrics、comparisons 各 600 s；累计有效 runner 110 h；28 GiB 首启、8 GiB 运行保护。原请求 `prior_attempts=[]`，没有恢复和跨阶段借额。
- controller 在 T30 仍正常，无 stop，evaluation `WAITING`。训练退出 0、进程组清收、四次完整验证与最小 loss 状态、资产与剩余预算均通过后由服务器接评价；卡忙按 900 秒复查。失败、产物漂移、资源/预算保护或控制器丢失才需要后续诊断；实际交接未到时。T30 网页二审是提交后新审核，非已启动计算的门禁。

## 修正、独立审核与接续

- Round 0：外层登记已成功，但 noninteractive server 没有 `jq`；`command -v jq` 退出 1，尚未执行 chain start，无 plan/job。Round 1 用已安装的 `/usr/bin/python3` 做同一 dry-run 请求的 job、GPU、超时校验；不同文件身份保留旧脚本，远端 SHA 回读、门禁和唯一一次 `chain start` 均成功。证据分析初测另辨认并修正请求原文件摘要和 canonical 摘要区别，未改服务器执行或重新提交。旧准备阶段的三轮与退役 self-cache 沿用历史记录，本轮未再开展 GPU 预跑，无实验恢复、源码修改或新增依赖/配置。
- `nonauthor/` 收录本轮独立读原件的完整窗口复核；内部复算脚本与快照采集脚本见 `tools/`。源对照和执行证据路径见 `INDEX.md`。包外的 Release 下载回读单独固定，不在 ZIP 内自引用自身摘要。
- 主动训练监视止于 T30。交付前另做了一次相同的查询，证据在 `raw/late-live-only/`，未加入既定 T30 窗口。该查询不启动、恢复或停止计算；若 supervisor 已异常消失，现有 runner 的 `query` 可能追加控制丢失观察回执，本次健康查询未触发。验证过的同一任务接续命令：

```bash
/mnt/c/Windows/System32/OpenSSH/ssh.exe -T -o BatchMode=yes new-server 'cd /data/bwwu/lc-rec/beauty-llama-ed-20261203/releases/00693c7b793a5f2e6528159efe1617155bc36e50 && /usr/bin/python3 -B -m lc_rec.beauty_llama_ed.chain query --output /data/bwwu/lc-rec/beauty-llama-ed-20261203/formal-20261204'
```

持久训练日志：`/home/bwwu/grid-audits/sid-extensions-p0/jobs/{window['job']}/work.log`。
'''
print(text, end='')
