# 并发统计非作者复核

复核人 `/root/worker`。汇总代码作者为 `/root`。本复核人参与 benchmark worker 的实现，训练入口的语义核验由另一非作者复核。统计检查直接读取 `benchmark_summary.py`、冻结配置、历史原始更新和已完成的真实更新记录。

- 共同窗口采用同机单调时钟。稳态更新须在窗口内起止并具有有效窗口数，跨边界、预热和恢复更新均未计入。按代表负载使用同 profile 单跑的步耗时中位数估计等量串行时间。LLaMA 和 GRID 吞吐分别以各自的有效窗口计数，确定性分位数用有序样本线性插值。
- 独立构造纳秒边界 fixture，经 `check_summary_independent.py` 手算并核对。LLaMA／GRID 单跑中位数为 5.0／1.5 秒。共同 20 秒的 GRID 为 128 输入窗、6.4 窗／秒，同工作量估计串行 12 秒。LLaMA 为 8 输入窗、0.4 窗／秒。各 LLaMA 步内 GRID 完整更新数为 1／2，BF16 窗分别与 GRID 第 6／7 步相交，板级峰值为 500 MiB。合成样例分别核对全体 PID 同时采样、另一卡 PID 拒绝、错误协调器计数拒绝、评价 PID 与训练 PID 同窗采样。源码 SHA-256 和输出见 `summary-independent.sha256` 与 `summary-independent.log`。合成样例无 GPU 运算。
- 真机首个 QU 单跑，从生效配置核对 B=4、G=20、chunk=5、学习率及 warmup、AdamW、gold、KL 和 clip。前两次真实更新的批次索引、历史长度、actor、KL、gold、总损失、replay delta 和 preclip 梯度范数与旧 IPA QU 逐值相同。新 profile 第一步／第二步为 216.01／218.48 秒，旧详细诊断为 247.28／253.62 秒。第一次更新新／旧 allocator reserved 峰值为 18,200／19,162 MiB，第二次为 18,896／23,028 MiB。第一次更新新／旧 allocated 峰值为 14,142.83／16,089.29 MiB，第二次为 15,742.78／20,774.71 MiB。这个对照衡量两个 profile 的组合差异，单项开销没有隔离。正式 slowdown 使用稳态单跑锚点。详见 `real-first-anchor-config.json`、`real-qu-first-two-updates.jsonl` 和本目录对应复算。
- 历史 BF16 原生四条验证约 3.45 秒，比 GRID 历史完整一步还短。评价共存报告须同时给出原生窗内完整更新计数、与真实训练步的相交、同一采样记录上的评价与训练 PID。复核时区分完整评价进程和具体生成评价区间。
- 对实际 R0 QU 单跑的原始协调记录、逐步日志、CUDA 进程和资源采样做独立复算。与主汇总代码一致。653.269170491 秒内覆盖第 2 至 4 步共 12 个有效输入窗，吞吐 0.018369150944289547 窗／秒，中位步耗时 218.364067533 秒。共同窗口内 626 条采样确认 PID 4072703 在目标卡，板级峰值 19,524 MiB。复算代码与结果见 `check_real_anchor.py` 和 `real-qu-standalone-recomputation.log`。
