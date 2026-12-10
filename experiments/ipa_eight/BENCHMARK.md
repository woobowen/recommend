# 单张 RTX 4090 的 IPA 短程并发测量

本次按 LLaMA 收尾验证、单跑与 1 LLaMA＋2 GRID、8／12／16 GRID 的顺序执行。测量对象是用已验收配置做真实优化器更新时的单卡容量、进程与权重交接、有效吞吐。使用独立 benchmark 输出及验证子集。checkpoint 仅用来验证本次恢复与评价，原两步预跑及历史 104 格报告见 [预跑结果](results/RESULTS.md)。

## 负载与依据

[benchmark_plan.json](benchmark_plan.json) 固定方法、每档人数、准备及运行时间上限。单跑和并发用同一个 worker、线程设置和每个数据域的排程规则。历史参考来自 [逐配置资源表](results/matrix.csv) 的第 2 次更新和各格实测峰值，精确 slowdown 使用本次单跑。

| 工作负载 | 历史第 2 步 | 历史 Torch 预留峰值 | 本次角色 |
| --- | ---: | ---: | --- |
| LETTER LLaMA A0 Instruments 42 · QU | 253.62 s | 22.49 GiB | 采样类第 2 步最慢，采样组显存处于高位 |
| LETTER LLaMA A0 Instruments 42 · Beam-QU | 218.62 s | 22.48 GiB | beam 类预留显存较重 |
| Beauty GRID decoder-only 42 · Beam-QU | 3.65 s | 0.70 GiB | 高预留的单栈 GRID，两个混合场景与三档 GRID |
| Toys token-causal ED 42 · PU | 4.12 s | 0.47 GiB | Toys 因果编码和采样，两个混合场景与三档 GRID |
| 原生 Instruments 普通 ED 42 · QLU | 4.41 s | 0.41 GiB | 原生商品轴，普通 ED 与逐位信用，三档 GRID |
| Toys 普通 ED 42 · Beam-PU | 4.36 s | 0.41 GiB | 普通 ED 的 beam，三档 GRID |

GRID 四种组成按相同比例复制，每个副本独立加载配对的 B0，独立持有 actor、reference、Adam、随机状态和输出。复写相同 seed 只代表重复工作负载。混合场景使用两个既定 GRID 负载，并分别测两个 LLaMA 方法。共同评价若出现 OOM，保留直接尝试，并在允许的场景测试 GRID 保存退出、BF16 评价、GRID 恢复。混合训练在 checkpoint 前失败时，匹配的单跑 checkpoint 可用于独立检验 BF16 阶段的同卡共存。

### 保持的优化与评价语义

训练输入使用 Normal 的真实数据，固定长度分层训练排程覆盖短、中、长历史，并保存可重建排程的索引身份。每个工作节点配置由原 `probe_config` 提取生效值。GRID 用 FP32、B=16、G=10、chunk=10、LR warmup 30、Adam。LLaMA 用量化训练加 BF16 计算、B=4、G=20、chunk=5、LR warmup 24、AdamW 和原生至多 20 项历史。每个原始学习率日程按实际步号继续。保留原 actor、reference、前缀 KL、gold NTP、候选方法、评分和优化器计算。

LLaMA 评价在训练进程退出后开始，使用独立 BF16 模型、固定 4 条验证输入、原生 beam 20 与碰撞口径。GRID 使用原生验证 batch 8、beam 10 和固定 8 条验证输入。保留验证下标／历史长度、每步损失及数值检查、参数变化、学习率、CUDA 同步计时、Torch 峰值、checkpoint 和恢复身份。性能窗口取消详细逐候选转储和单参数分项梯度探针，保留实际 loss/backward、梯度有限性与 optimizer 更新检查。单跑对照采用同一配置。

### 时限、采样与共同窗口

- 两个 LLaMA 单跑各含 1 次实际设备预热和 3 次计时更新。混合训练在预热后最多执行 4 次更新，以取得至少 3 次完全落在共同窗口内的更新。混合训练用完成 LLaMA 三步且两个 GRID 同时推进的共同窗口。LLaMA 退出后，在 GRID 继续更新期间覆盖恢复一步与独立评价；这两个阶段分别记账。LLaMA 计划单 worker 约 15–22 分钟，混合 1–2 小时量级，争用可增大耗时。单场景超时以计划中秒数为准。
- GRID 单跑 2 次预热和 10 次计时更新。三档均先执行 2 次预热，然后要求目标人数均推进、共同稳态至少 180 秒且每个 worker 在窗口内完成至少 10 个更新。退出前保存，每种构成至少一份 checkpoint 做错峰恢复、继续更新及短验证。各档预算 1,950 秒，准备预算 650 秒。各档独立从 B0 开始。
- 每 worker 设两条 CPU 计算线程。单卡协调器持有现有 GPU UUID 锁，子 worker 继承同一个物理 UUID。准入依据是目标卡的外部计算占用及宿主端安全资源。约 1 秒一条板级、GPU PID 与宿主采样。端点采用同机 CLOCK_MONOTONIC，训练步完成前同步 CUDA；加载、预热、稳态、保存、恢复、评价与退出单独记录。
- 共同窗口只计入开始与结束均落在该窗口的真实更新。报告每 worker 更新数、输入窗口数、中位步耗时及分位数；同等工作量的串行时间估计为各代表负载实测单步中位时间乘其工作量之后求和。整体同批加速以这段等工作量串行时间与共同壁钟之比计算，另列端到端生命周期。LLaMA 和 GRID 的输入窗口吞吐分别报告。
- 不等待 OOM 档达到目标更新数。失败阶段保留完整记录，验证本任务进程已退出、卡上资源恢复、没有外部进程干扰后才继续独立场景。主机内存、swap 或磁盘触发保护时保存现场。所有测量都在 new-server 的固定快照内完成。

## 运行与核验

部署独立 runner 版本后，用如下命令生成固定源码回执、提交和查询。项目 GPU 锁路径仍是既有 `/data/bwwu/experiment-e-prep/<GPU UUID>.lock`。

```bash
python3 -B -m experiments.ipa_eight.benchmark_server deploy "$commit" deploy.json
python3 -B -m experiments.ipa_eight.benchmark_server submit "$commit" "$job" "$gpu_uuid" \
  --timeout-seconds 18000
python3 -B -m experiments.ipa_eight.benchmark_server query "$commit" "$job"
python3 -B -m experiments.ipa_eight.collect "$job" "raw/$job"
python3 -B -m experiments.ipa_eight.benchmark_summary "raw/$job" benchmark-summary.json
```

持久结果根为 `/data/bwwu/ipa-eight-20261209/benchmarks/<job>`，runner 原始状态位于 `/home/bwwu/grid-audits/sid-extensions-p0/jobs/<job>`。固定提交、实际部署、原始日志、同卡证据、汇总和复核见[实测结果](benchmark_results/RESULTS.md)。同一工作负载跨尝试的统计可将两个原始捕获按实际顺序传给 `benchmark_summary`，首个位置为 r0，随后 r1，末尾为输出 JSON。
