# Instruments × Causal DO × QF 失败复现与恢复

本次只处理 `grid-instruments-decoder-42-qf`，seed 42。旧失败记录原样保留。执行版本为 [618acea26328a3b4555c1d536a72ab47ca9dd186](https://github.com/woobowen/recommend/tree/618acea26328a3b4555c1d536a72ab47ca9dd186/experiments/ipa_eight)，原 worker 为 [e73fd021ef48fcf033692c18a43312c65c304713](https://github.com/woobowen/recommend/tree/e73fd021ef48fcf033692c18a43312c65c304713/experiments/ipa_eight)。本说明配合本目录 README、核验数据及审核包阅读。

## 失败是什么

旧协调器 `ipa-formal-scope-20261211-01` 启动 PID 94705。旧 `attempt-001` 于 2026-12-11 16:11:39 UTC 退出 1，没有正式测试。正式模式在 `probe.train_update` 只记逐步汇总，未把失败时的候选张量单独持久化。原件中有 555 次 step 开始、554 次已写入的 optimizer 更新、五次验证、`last.pt` 和指向训练行 124774 的异常。第 555 步在第 8 个窗口的 backward 后、此次 optimizer.step 前抛错。当时的部分梯度没有用于恢复。本文中的失败候选、逐 token 概率和状态摘要来自原代码定向重演。

`formal_grid.training_schedule` 固定 186,440 个训练窗口中的 9,600 个。失败行在零基位置 8,871，即第 555 步 slot 7。该行包含 21 个历史 item。候选组宽为 10。原实现只采样一次，current 不另抽候选。旧概率来自 `grid_route.Route.sample` 的四次独立长度前向和每次有放回的 multinomial。当前概率来自 `action_logits` 对同一批 SID 前三位的整体前向。两路都在 policy eval 下，无活动 dropout，`use_cache=False`。B0 参考通过独立实例临时切换，随后恢复 actor。gold NTP 仍用训练模式。

| 检查对象 | 观察 |
| --- | --- |
| 采样宽度与位置 | 序列宽 106、107、108、109，取 105、106、107、108。与旧整段计算的相应前缀逐元素比较，embedding、有效 mask 和绝对位置均一致。 |
| 参数与 RNG | 采样前和原检查失败后模型 SHA-256 一致。采样专用 generator 按预期推进，采样结束后重放未再消耗候选、Torch CPU 或 CUDA RNG。 |
| 误差位置 | 第 1 个候选 `[208,16,121,0]` 的第 3 位 121。old logp 为 -2.2918379306793213，原 current 为 -2.30194091796875。 |
| 原始检查 | 对每个选中动作计算 `abs(exp(current_logp - old_logp) - 1)`。最大值 0.010052144527435303，大于 0.01。这里比较概率比偏差。 |
| 四种控制 | 原 matmul 策略 medium、TF32 允许时，整段有梯度和无梯度均精确复现越限，匹配长度的逐前缀重算两者均为 0。只在诊断中切到 highest，对同一组候选重新计算两路，二者同精度互比为 0。highest 对原 medium old 的差仍为 0.0034546852111816406。 |

因此，触发因素是因果等价的前缀使用了不同的实际张量长度，原 GPU matmul 策略下产生了与形状有关的浮点差异。能定位到计算路径和精度策略的交互，未跟踪到特定 cuBLAS kernel 或单一算子。前 554 步每步都过检，最大偏差为第 521 步的 0.005596280097961426。第 555 步首次遇到上述可复现的越界组合。没有证据表明量级随训练单调增长，也不能凭 21 个历史 item 就断言所有同长样本都会触发。原作业从 B0 启动，未走中断恢复。Adam 尚未更新，checkpoint、恢复位置、dropout、候选重抽和 KV cache 均不能解释这一对照结果。

## 工程修复与验证

仅对这个正式 QF 单元，`Route.action_logits` 用 `rollout_step` 为固定的 10 条 SID 重算长度 0、1、2、3 的前缀。每次重新计算对应的 256 维 logits，current 保留梯度，冻结 B0 走同形状的无梯度计算。原始 old 分数仍由原采样独立产生并 detach。没有用 old 替代 current，没有按误差筛选样本，未重抽、改阈值或改训练精度。第 555 步的 40 个动作均记录在 `replay-555.json`。直接读取旧分数不具有本实现的 actor 梯度。

- QF 用合法 SID 的累计前缀命中，位置奖励依次为 0.4、0.3、0.2、0.1。保留重复候选。组内奖励减均值后全局广播到四位。梯度分母仍为 16 × 10 × 4，clip ε 为 0.2。
- 总损失仍为 actor + 0.04 × forward KL + 0.025 × gold NTP。KL 在候选自己的前缀对全部 256 个动作求和，NTP 保持原生 gold 四位 CE。ratio 为 1 时组中心化可使 actor 标量近 0，独立计算的 current 仍可导。
- 新代码回归使用相同候选及 old 分数，最大偏差 0，105 个训练张量梯度有限。只在负控副本给一项 old logp 加 0.02，触发判据的偏差达 0.019801318645477295。负控没有 optimizer 更新。正式第 555 步另行核对全部候选与 old 分数，和诊断重演逐项相同。555–600 共 29,440 个动作，46 个 step 的最大偏差均为 0。
- 成本是多次独立前缀前向。原 554 步平均约 3.78 秒，续跑 46 步平均约 6.76 秒。两次在不同物理卡和时段运行，不能据此做受控速度比较。修复改变了有限精度的计算路径，后续数值轨迹可能有差异。未为比较而改跑其他单元。

## 恢复状态、选择与独立运行

- 设备为两张 RTX 4090。旧 QF 使用 GPU 1，恢复时该卡已有别的实验，改用空闲 GPU 0（同型号），持有项目 canonical GPU 文件锁。未停止另一个任务。主实验机为 new-server，解释器为 `/data/bwwu/envs/grid-20261009-e61baf3/bin/python`。实际环境版本、原生模型配置和训练参数形状见两次 identity 记录。
- 原始匹配权重 decoder-instruments step 5300 的 SHA-256 为 `6ddb6fa50101b4870176e5b0d3002bd97f3d81652b88b1d3b7a87e202f2fe2c5`。严格加载 105 项。Qwen SID 为 4 × 10,611，哈希 `0f12825d1de428e8cba9d9827537be229446f0f076effbf6bd695efa42c83015`。item mapping 与三个 split、训练轴和验证轴全部与原始记录相同。冻结参考状态的训练前后哈希相同，无参考梯度。
- 按原配置对 `last.pt` 执行 `restore(..., audit=True)`。参数、105 组 Adam 状态与 step 550、LR、Torch CPU/CUDA、候选、Python、NumPy RNG、游标和五轮选模历史均核验。LR 由每步 `5e-5 * min(1, step / 30)` 给出，无另存状态的 scheduler。原代码重演 551–554，排除计时、PID、阶段、显存峰值后所有字段与原始日志精确相同。在触及第 555 步前另存重建状态。没有历史 554 权重原件可直接逐字节比对。
- 正式账本采用旧 checkpoint 至 550，已验证的 551–554 重建状态，随后新 attempt 的 555–600。核验时也可对照同值的旧 551–554。失败步和诊断计算不另计数。新 effective 配置只有 source_commit 变化。旧配置严格匹配、文件摘要固定和游标核验都保留。对旧 best 仅允许固定 step 300 与其 SHA-256，未解锁其他旧 checkpoint。
- 每 100 步在完全相同的 512 条 Normal 验证行上按 Recall@5 取最大值，同分取早。六个分数依次为 0.12109375、0.12109375、0.125、0.125、0.119140625、0.119140625。best 为 300，last 为 600。最终测试分别使用 27,530 名用户，原生 beam 10，Normal、S2、S3a、S3b、S4 依次执行。只有完整 receipt、预测及轴通过复核时才计入结果。
- 服务器使用已有版本化 runner。固定 ID、请求校验、排他 claim、进程组、日志和终态均在服务器。任务本身不依赖连接。原矩阵由另一个活动协调器维护，本次没有改写其 FAILED 条目。新尝试独立存放，在 job.json 中绑定父 attempt。必须按本轮 job 查询，不能因旧矩阵显示失败而重复提交。
- 训练代码不依赖本地文件。网络断开后重连只运行下方查询。任务有 16 小时 runner 上限。没有宣称主机重启后会自动恢复。

```bash
ssh.exe new-server '/usr/bin/python3 -I -S -B /home/bwwu/grid-audits/sid-extensions-p0/scripts/runner-ipa-formal-ca171be788212a16.py query /home/bwwu/grid-audits/sid-extensions-p0/jobs/ipa-formal-instruments-do-qf-42-20261212-02'
ssh.exe new-server 'cd /data/bwwu/ipa-eight-20261209/qf-recovery-20261212/grid-instruments-decoder-42-qf/attempt-002 && cat progress.json && ls -l test-*/*/result.json'
```

## 版本、复核与局限

初查与复现为 round 0。round 1 是逐前缀修复、状态核验、GPU 回归和正式恢复。round 2 只涉及审核材料。补齐静态入口通过共享 registry 读取的 `llama_assets.json` 依赖，重跑包内静态验证通过。非作者检查同时区分物理独占与实际运行健康。原先附加的物理独占假设在末段不成立，报告保留进程、余量和检查差异，未改变研究门槛。没有启动 LLaMA 或改动其他方法。四项排名指标均可用预测重算。loss 为原生逐 batch CE 的均值，复用运行回执，无法仅由 top-10 预测重算。

部署先校验两次实际 release 的 SOURCE.sha256，分别核 209、216 个文件。109 个直接相关的历史与现行文件中，差异集中在 `grid_route.py`、`formal_grid.py`、`probe.py`。新增脚本负责复现、回归、运行与核验。诊断脚本从旧 release 的 cwd 导入原模块，脚本自身另有固定哈希。部署使用已有 `formal_server.deploy`，检查脚本经 bash 标准输入调用，`qf_submit.py` 仅提交这一个 ID。为保持固定 ID 防重，既有请求不得原样重新提交。模型大文件、原始 TFRecord 与环境在授权服务器内，路径见 identity、job 和 recovery-audit。审核 ZIP 保留必要源码与实测记录，不附完整模型权重及原始训练语料。
