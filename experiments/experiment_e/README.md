# 实验 E

E 在 Beauty GRID 普通 encoder–decoder seed 42 的 B0 best 6500、Instruments LETTER-LC-Rec LLaMA A0 的 B0 best 8240 上分别建立新优化器阶段。正式训练只使用 Normal 训练数据。评估一次选定的 E checkpoint，运行 Normal、S2、S3a、S3b 和 S4 共五种条件。本轮在内部审核通过后联合启动两路 E。两张可用卡分置，单卡按下面的阶段规则衔接。上一轮准备证据保留原有运行身份。 [上一轮实测](RESULTS.md) · [证据索引](evidence/INDEX.md)

## 目标和实现

`train.py` 逐历史输入生成 10（GRID）或 20（LLaMA）个四位 SID，按位置上的合法 token 支持做 T=1 categorical 有放回独立抽样。候选使用自身前缀。真实目标在四位完成后按精确命中及目录有效性得二元奖励。重复候选保留并计入组内算术平均，碰撞按 SID 奖励。每一步重新生成候选，其 old logp 固定。当前策略重算时 dropout 关闭。逐 token ratio 的 clipped surrogate 与访问前缀上的全 categorical 正向 KL 均按 `batch × G × 4` 平均。KL reference 包含完整 B0。候选和 reference 计算不读 gold 前缀。

```text
R_i = 1[候选四位与 gold 完全相同，且候选属于目录]
A_i = R_i − mean_group(R)
r_ij = exp(logp_current_ij − stop_grad(logp_old_ij))
L_candidate = −mean_i,j min(r_ij A_i, clip(r_ij, 1−epsilon, 1+epsilon) A_i)
L_reference = mean_i,j KL(p_current(. | H, z_i,<j) || p_B0(. | H, z_i,<j))
L_total = L_candidate + lambda_NTP × L_gold_NTP + beta × L_reference
```

old/current 使用位置合法集合内的 T=1 归一化。序列优势用于四个位置，组间独立。KL 全量覆盖访问前缀上每个位置的合法动作。该 surrogate 采用 GRPO 风格的 ratio 和 clipping，组中心化、reference 和更新频率按本项目定义。 [DeepSeekMath](https://arxiv.org/abs/2402.03300)

独立 gold 分支调用原生 teacher-forcing NTP，保持各自训练模式。GRID 原四位置平均 CE 相加，batch 按训练窗口平均。LLaMA 完整词表 T=0.8、prompt label mask，四个 SID 和 EOS 共五个监督 token，按监督 token 平均。梯度累积结束后执行一次 optimizer step。候选分块只影响暂存与反向执行。训练和抽样使用不同 RNG 流，均以 42 初始化。Shuffle 采用各自原协议，GRID 2026、LETTER V2 42。

## 推荐正式配置

[GRID](grid.json) 使用 FP32、Adam 5e-5、weight decay 1e-4，有效 batch 16 个窗口，每个窗口分别算 gold 和 G=10 候选。保持原训练范围。600 步、30 步线性 warmup 后常数 LR。每 100 步在同一固定 512 行 Normal 验证样本上按 native Recall@5 选最高值。

[LLaMA](llama.json) 使用现有 Int8 冻结基座、BF16 计算、FP32 启用训练的 LoRA 及 untied 全 embedding 和 head master 参数。AdamW 1e-5，weight decay 0，有效 batch 4，单 prompt gold，G=20 以 5 候选为一个 loss 分块。Int8 候选解码逐唯一前缀独立执行，重复前缀在同一输入内共享计算并按出现次数还原。384 步、24 步 warmup 后常数 LR。每 64 步退出 Int8 训练进程，启动独立进程在固定 512 个 Normal 验证用户上生成 20 beam，并按原生指标 `hit@5` 选最高值。验证与最终评价都采用原 BF16 非量化基座、FP32 LoRA、BF16 embedding/head 和完整词表 beam 打分。gold NTP 继续用于训练和日志诊断。

两个优化器的 betas 都为 (0.9, 0.999)，eps 1e-8，合并梯度 global norm clip 为 1。较原起点保守的 LR 用于训练完成模型的小步额外阶段。epsilon 0.2 定义 surrogate，新样本单次使用时 ratio 约为 1，稳定性还须看独立梯度、实际步长和 reference。beta 两路 0.04，按每 SID token 的平均 KL 加权。lambda NTP GRID 0.025、LLaMA 0.1，考虑 GRID 四个 slot CE 之和与 LLaMA 五 token 均值之间的归约尺度差异。本轮固定 9,600 个 GRID 窗口和 1,536 个 LLaMA 窗口，均为有限预算的额外训练。验证分数相同保留早一步。GRID 滚动写 last 并保留每次严格改善的 best。LLaMA 保留六个训练段的 last，每段对应独立验证及不可变选择收据。两路 `selected.json` 记录实际选中 checkpoint 和最后训练 checkpoint 的路径及 SHA-256。非有限损失或梯度、参数路径缺失、存储降到配置保留量、GPU 预检被占用或 runner 超时均停止，保存真实终态。

## 有界验证

`probe` 固定从各自训练集选 48 或 12 个长度分层、不重复样本，包含扫描所得最长样本。三次完整 optimizer update 后保存并在新进程重新加载最后一个 checkpoint 的模型、优化器和 RNG。使用选定 checkpoint 做验证集上的五条件小样本生成，GRID 每条件 8 行、LLaMA 每条件 4 行。Normal 选模链路另有 16 行验证。预跑保留所有候选、reward/advantage 和完整更新记录。单参数分支梯度只代表该测量参数。诊断额外反向与同步单独计时。最多占用 GRID 30 GPU 分钟、LLaMA 45 GPU 分钟，包含保存、重载和评价。超时按原 ID 读终态。

`capacity` 用三次同规格更新测量单副本吞吐，或以 `--replicas 2` 测同卡双 GRID，并用 `--paired-grid` 测同卡 LLaMA + GRID。双进程逐步同步开始，并保留驻留至双方更新完成，使用各自的解释器和输出目录。跳过选模与最终评价。GRID 和混合容量的上限分别为 20 与 30 分钟，按占用检查即时执行。它仅提供 E 短训练负载的容量证据。

`check_objective.py` 是 CPU 回归，包含全 0、全 1、混合、重复、无效 SID、old/reference detach、ratio clipping、完整支持 KL、零 actor 标量下非零梯度及候选自己的前缀条件。它只验证目标函数及采样，不提供真实训练信号。

## 正式验证轴与阶段

[GRID 验证轴](validation-grid.json) 沿用 Native GRID 评估文件顺序的前 512 个 TFRecord 交互行。每行记录用户、截尾历史、验证目标 item 和目标 SID。[LLaMA 验证轴](validation-llama.json) 在 24,772 个验证用户原有顺序上按 `floor(i × 24772 / 512)` 取样，用验证目标 `history[-2]` 及其前最多 20 件历史生成 native prompt 0。每个用户使用一次。登记具体 item、SID 和模型输入 token。两个轴均由 `freeze_axis.py` 在 CPU 产生。原生输出逐行核对冻结轴，正式选模仅使用 Normal。

两路训练 worker 都在 runner 管理的单次提交中，各有自己的 PID、输出、阶段和退出码。联合入口持有物理设备 UUID 锁，允许这次联合任务的两条训练在同卡共驻，允许 GRID 的轻量 Normal 验证留在其训练进程内。同卡时，GRID 的五条件评价与 LLaMA 的 BF16 验证或评价独占设备，任务等待已经启动的训练段正常检查点退出。GRID 较早结束时，五条件评价在 LLaMA 当前训练段结束后优先执行。双卡时，各自独占自己的设备，GRID 评价可与另一张设备上的 LLaMA 训练或验证并行。

LLaMA 在每 64 步保存当前参数、AdamW、候选/Python/NumPy/Torch CPU/CUDA RNG、全训练排程 SHA、已消费窗口和前一轮 best。训练段正常退出后，独立生成进程读取该训练段 checkpoint。验证成绩与同一验证轴、候选 checkpoint 路径及 SHA 绑定，原子保存选择收据。下一训练段重建已核验的 Int8 B0 与 reference，严格映射该检查点的当前参数和训练态，按原更新序号继续 warmup/LR 与数据游标。首段使用 B0 和新优化器。异常退出后的原输出保留，已接受 job ID 不可覆盖或自动重提。

独立验证或评价前检查设备没有 CUDA 进程，并在阶段入口再次验证对应 checkpoint 哈希。检测到未知进程时等候资源，保留队列耗时及未知 PID 变化记录。单路进程退出错误仅标记该路，另一条按其阶段继续。两路固定后期测试条件为 Normal、S2、S3a、S3b、S4，每路全部条件加载同一个获选 checkpoint 一次。正式阶段资源与时限见 `grid.json`、`llama.json` 及 `joint_schedule.json`。

## 运行入口

`server.py deploy <完整 Git SHA> <deployment.json>` 取 Git 对象中该实验的源文件，经 Windows SCP 部署，服务器逐文件 SHA-256 验证。每个提交使用不同 release 路径。既有独立 runner 负责防重、进程组清理、超时、状态和错误传播。设备输入写物理 GPU UUID，作业启动时现场重检，在子进程映射为 CUDA 0。GPU 锁只协调本实验作业。有任一已存在的 CUDA 进程即停止本次启动。通过 `server.py query <原 job ID>` 重查同一作业，以及查看作业内 `work.log`、`output/gpu.jsonl` 和子进程日志。未来正式启动后前 30 分钟按启动确认、+10、+20、+30 分钟观察资源和更新。停止本地监控不影响服务器运行。

使用同一部署提交运行 `server.py submit-joint <SHA> <job-id> formal <GRID-UUID> <LLaMA-UUID> --authorize-formal`。同卡时填写相同 UUID。实测调度路径使用 `joint-check`（同卡、包含真实分段接续）及 `dual-check`（双卡）。有界模式的训练预算为验证专用，五条件仅在验证集小样本运行。保留完整阶段状态、原始日志、固定输入及监控采样，以 `server.py query <job-id>` 查询原任务，`job_evidence.py` 观察服务器 job 目录内的实时阶段和更新。正式测试在训练和选模完成后由服务器依序执行。

GPU 记录同时保存 NVML 设备 total / used / free / reserved 及进程占用，PyTorch allocated / reserved 由 worker 单独记录。联合运行监视使用两路首次完整正式 optimizer update 作为 30 分钟窗口的共同起点，任务在独立 runner 下继续执行。
