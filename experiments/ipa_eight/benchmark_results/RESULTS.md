# IPA 单卡并发与收尾实测

**交付状态：部分完成。** LLaMA 收尾及两组混合负载完成。8 个 GRID 通过稳态并发，完成训练保存和代表性恢复评价；部分计划内生命周期复核被外部占用中断。12／16 未发起。

[测量方案](../BENCHMARK.md) 固定代表负载、步数、验证样本和资源范围。实测来自 new-server 上同一张 RTX 4090，物理 UUID `GPU-dfff0e95-1db6-e2f4-3431-55bb852fa0ae`。GPU1 有外部计算作业，目标 worker 映射在 GPU0。

## LLaMA 收尾

旧记录缺少历史遗留 PID 4013043 的命令行和父进程。重放历史 QLU evaluator 时，队列 leader 退出后确实仍有一条存活成员，调用栈和父子关系将其识别为 `torch._inductor.async_compile.AsyncCompile.warm_pool()` 创建的 TorchInductor 编译池。原 runner 在这个时间窗内立即发送 TERM。新入口在退出时调用已加载运行时的 owner API，关闭并等待编译池。新版 runner 给正常收尾最多三秒宽限，再按已确认身份与 pidfd 流程清理，并核实僵尸和未确认成员。

真实 QLU BF16 复核中，编译池先于 evaluator 退出，runner 首次扫描为空，清理信号数为 0。两次复核的 20 条结果和 400 个原生 20-beam 候选记录均与历史数值一致。实际失败评价的退出码 1 正常传递。详细进程、固定 runner 和复算见[收尾审核](../lifecycle/README.md)。

## 测量与有效配置

六个代表负载用同一 benchmark worker 取得单跑对照，保留有效 B、G、chunk、精度、学习率日程、Normal 输入和原生长历史处理。性能 profile 取消逐候选与窗口转储、单参数分项梯度探针，并缩短步数。CPU 定向 fixture 验证 QLU 与 Beam-QU 四步的损失、梯度范数、权重、Adam 及 RNG 一致。六种代表负载的头两个真实更新均与旧排程逐项对照。12 条记录中的训练下标、历史长度、actor、KL、gold NTP、总损失、重放误差和裁剪前梯度范数均精确一致。历史及本轮 QU 第 2 步 Torch 预留峰值分别为 23,028 和 18,896 MiB。多种诊断开销的显存贡献未单独拆测。

共同窗口从全部 worker 的真实首步开始时刻中的最晚值起算。吞吐只计时钟边界完全包住的 CUDA 同步更新。跨边界更新保留在日志中。串行耗时按各类型对应单跑中位步时乘完整更新数求和。两种模型各自报告窗口吞吐，混合总效率使用各自的单跑秒数折算。板级峰值取同一时刻的采样值。

## 运行身份与中断

- `ipa-eight-bench-20261209-r0` 使用 `7d982dbfa7ce906294af9c7e9ff39d1f761b5de6`。QU 单跑完成三次计时更新、保存和独立 BF16 评价。两个子阶段最终均记录退出 0。协调器在评价进程退出过程中读取 `/proc/<pid>/io` 时收到 EACCES，因此本次作业退出 1。原终态和证据保留。runner 清场确认无余留，未发送信号。QU 对照有效，接续未重复训练。
- `ipa-eight-bench-20261209-r1` 使用 `418af296409bf31ea03362fc99402f35fd5fd1c8`，对退出时不可读取的 I/O 计数做有界容错，保留可读取的同一 PID 的采样并记录缺失。其余十个场景沿用原方案。两版快照和 Git 文件哈希对应见[运行证据](raw/)及[验证材料](verification/)。
- 持久输出位于 `/data/bwwu/ipa-eight-20261209/benchmarks/<job>`，runner 状态位于 `/home/bwwu/grid-audits/sid-extensions-p0/jobs/<job>`。完整参数和优化器 checkpoint 留在服务器，证据保留其步骤、路径和哈希。

## 单跑锚点

| Workload | 完整计时更新 | 中位秒/步 | 板级峰值 MiB |
| --- | ---: | ---: | ---: |
| LETTER Instruments A0 QU | 3 | 218.364 | 19,524 |
| LETTER Instruments A0 Beam-QU | 3 | 224.901 | 19,520 |
| Beauty decoder-only Beam-QU | 10 | 3.499 | 1,168 |
| Toys token-causal ED PU | 10 | 4.373 | 908 |
| 原生 GRID Instruments ED QLU | 10 | 4.328 | 908 |
| Toys 普通 ED Beam-PU | 10 | 4.313 | 908 |

## 1 LLaMA＋2 GRID

LLaMA 使用 LETTER Instruments A0 seed42。两个 GRID 为 Beauty decoder-only Beam-QU 与 Toys token-causal ED PU，使用对应 seed42 的原生 B0。LLaMA 训练 B=4、G=20、候选 chunk=5，Int8 装载并用 BF16 计算。GRID 训练 B=16、G=10、chunk=10，FP32 路线。对应分组及截断历史写入每个 worker 的日志。

| LLaMA 方法 | 共同秒数 | 完整更新 LLaMA／Beauty／Toys | 窗/秒 LLaMA／合计 GRID | 中位秒/步 LLaMA／Beauty／Toys | 相对各自单跑 | 同样工作量串行估计／并发 | 训练板级 MiB |
| --- | ---: | --- | --- | --- | --- | --- | ---: |
| QU | 1,005.726 | 3／258／226 | 0.01193／7.69991 | 249.642／3.882／4.414 | 1.143／1.110／1.009× | 2,546.030／1,005.726 s | 21,592 |
| Beam-QU | 946.761 | 4／252／215 | 0.01690／7.89217 | 235.322／3.733／4.366 | 1.046／1.067／0.998× | 2,721.448／946.761 s | 21,588 |

QU 的首个稳态步在两个 GRID 全部开步前约 13 ms 开始，完整更新计算排除这一跨界步。共同区间内，三个 PID 全部同卡的 GPU 样本数分别为 958 和 903。逐个 LLaMA 更新内的 GRID 完成数可由原始时钟复算。按对应单跑等效时间计算，等工作量加速为 2.53× 和 2.87×。这一调度适合要并行完成这两类混合工作量的情况。单独追求 LLaMA 的单任务时延时，混合运行的中位步时分别增加 14.3% 和 4.6%。

两种方法均实际保存 step 5，进程退出，新的训练进程核对参数、Adam 与 RNG 后恢复并完成 step 6。该进程退出后再由独立 BF16 evaluator 读取同一 step 6 的参数。QU 与 Beam-QU 的恢复更新阶段，分别有 401 与 364 个样本同时观察到 LLaMA 恢复进程及两条 GRID。两条 GRID 在两个恢复阶段分别完成 116／96 和 103／86 步。固定验证下标为 0、6193、12386、18579，历史长度 17、4、18、5，均为原生 beam 20。QU 与 Beam-QU 原生生成各耗时 4.154 和 4.253 s，较各自单跑为 1.195× 和 1.237×。每个原生窗口内两条 GRID 各完成一次真实更新，并在各自窗口内观测到同卡三 PID。两组均完成直接评价与正常收尾，未触发错峰。两组 GPU 板级峰值与 CPU、RSS、可用 RAM 和进程资源明细见[可复算汇总](combined.json)。

## GRID 单卡并发

每个四 worker 块包含 Beauty decoder-only Beam-QU、原生 Instruments ED QLU、Toys token-causal ED PU、Toys ED Beam-PU。8 档复制两块。各原生 GRID 资产都实际覆盖最大 29 项历史，所有进程独立训练。

| 目标 | 实际共同训练 | 测量秒数 | 完整更新／训练窗 | 窗/秒 | 单 worker 慢倍率 | 板级峰值 | 主机资源 | 保存、恢复、评价与退出 |
| --- | ---: | ---: | --- | ---: | --- | ---: | --- | --- |
| 8 | 8 | 180.040 | 314／5,024 | 27.905 | 1.027–1.160× | 7,751 MiB | 可用 RAM 最低 224.20 GiB，worker RSS 合计峰值 15.43 GiB | 八个 train 正常保存和退出。Beauty 完成恢复更新和短验证，Toys causal 完成恢复更新，随后其短验证受外部任务中断 |
| 12 | 未测 | — | — | — | — | — | — | 计划三块，r1 未启动 |
| 16 | 未测 | — | — | — | — | — | — | 计划四块，r1 未启动 |

8 档有 171 条样本同时观察到八个实际训练 PID 在目标 GPU。每 worker 在共同窗口完成 37–43 次更新。对应串行工作量估计 1,289.839 s，实际共同时间 180.040 s，等工作量吞吐比 7.16×。共同训练期无 OOM 或数值异常，最终八份训练 checkpoint 齐全。保持批、精度与历史的这个代表组合实际达到了 8 个，具备可用的并发吞吐。12／16 仍需实测才能比较推荐档位。

Beauty decoder-only 从 step 47 恢复到 step 48，独立的原生短验证退出 0。Toys causal 从 step 41 恢复到 step 42 并保存。随后目标 GPU 出现外部 PID 4124978，首个引发停机的样本中占用 3,468 MiB。协调器仅用已核实的身份向自己的 Toys evaluator PID 4124831 发送 TERM，保留其退出码 -15 及此前产物。后续两个型号未启动生命周期核验，runner 的最后一轮检查为空。停止保护满足共享资源约束，实际中断发生在短评价阶段。12／16 的同卡容量仍未实测。中断后持续检查两张卡，至 2026-12-10 00:12 EST，GPU0 已有新的外部 PID 接续计算，GPU1 的既有占用持续。逐次观测在 [资源可用性记录](verification/observations/gpu-availability-after-r1.tsv)。

## 核验入口

- [逐 worker 汇总、所有场景及采样统计](combined.json)
- [终态的无损原始捕获](raw/)
- [非作者复算、定向回归和运行部署](verification/)
- [本轮自审](SELF_REVIEW.md)
