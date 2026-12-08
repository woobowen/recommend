# 实验 E

E 在 Beauty GRID 普通 encoder–decoder seed 42 的 B0 best 6500、Instruments LETTER-LC-Rec LLaMA A0 的 B0 best 8240 上分别建立新优化器阶段。正式训练只使用 Normal 训练数据。评估一次选定的 E checkpoint，运行 Normal、S2、S3a、S3b 和 S4 共五种条件。正式执行按 GRID → LLaMA 的顺序等候二次审核和另行启动授权。 [本轮实测与取舍](RESULTS.md) · [证据索引](evidence/INDEX.md)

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

[LLaMA](llama.json) 使用现有 Int8 冻结基座、BF16 计算、FP32 启用训练的 LoRA 及 untied 全 embedding 和 head master 参数。AdamW 1e-5，weight decay 0，有效 batch 4，单 prompt gold，G=20 以 5 候选为一个 loss 分块。Int8 候选解码逐唯一前缀独立执行，重复前缀在同一输入内共享计算并按出现次数还原。384 步、24 步 warmup 后常数 LR。每 64 步用同一固定 512 行 native Normal 验证样本的 gold NTP 选最低值。最终 beam 采用原 BF16 非量化基座、FP32 LoRA、BF16 embedding/head 和完整词表的 beam 打分。

两个优化器的 betas 都为 (0.9, 0.999)，eps 1e-8，合并梯度 global norm clip 为 1。较原起点保守的 LR 用于训练完成模型的小步额外阶段。epsilon 0.2 定义 surrogate，新样本单次使用时 ratio 约为 1，稳定性还须看独立梯度、实际步长和 reference。beta 两路 0.04，按每 SID token 的平均 KL 加权。lambda NTP GRID 0.025、LLaMA 0.1，考虑 GRID 四个 slot CE 之和与 LLaMA 五 token 均值之间的归约尺度差异。这些数值是最终审核前的技术配置，不依据测试指标选取。验证分数相同保留早一步，滚动写 last 并以独立文件保留每次严格改善的 best（两路各最多 6 次），额度用尽停止。非有限损失或梯度、参数路径缺失、存储降到配置保留量、GPU 预检被占用或 runner 超时均停止，保存真实终态。

## 有界验证

`probe` 固定从各自训练集选 48 或 12 个长度分层、不重复样本，包含扫描所得最长样本。三次完整 optimizer update 后保存并在新进程重新加载最后一个 checkpoint 的模型、优化器和 RNG。使用选定 checkpoint 做验证集上的五条件小样本生成，GRID 每条件 8 行、LLaMA 每条件 4 行。Normal 选模链路另有 16 行验证。预跑保留所有候选、reward/advantage 和完整更新记录。单参数分支梯度只代表该测量参数。诊断额外反向与同步单独计时。最多占用 GRID 30 GPU 分钟、LLaMA 45 GPU 分钟，包含保存、重载和评价。超时按原 ID 读终态。

`capacity` 用三次同规格更新测量单副本吞吐，或以 `--replicas 2` 测同卡双 GRID，并用 `--paired-grid` 测同卡 LLaMA + GRID。双进程逐步同步开始，并保留驻留至双方更新完成，使用各自的解释器和输出目录。跳过选模与最终评价。GRID 和混合容量的上限分别为 20 与 30 分钟，按占用检查即时执行。它仅提供 E 短训练负载的容量证据。

`check_objective.py` 是 CPU 回归，包含全 0、全 1、混合、重复、无效 SID、old/reference detach、ratio clipping、完整支持 KL、零 actor 标量下非零梯度及候选自己的前缀条件。它只验证目标函数及采样，不提供真实训练信号。

## 运行入口

`server.py deploy <完整 Git SHA> <deployment.json>` 取 Git 对象中该实验的源文件，经 Windows SCP 部署，服务器逐文件 SHA-256 验证。每个提交使用不同 release 路径。既有独立 runner 负责防重、进程组清理、超时、状态和错误传播。设备输入写物理 GPU UUID，作业启动时现场重检，在子进程映射为 CUDA 0。GPU 锁只协调本实验作业。有任一已存在的 CUDA 进程即停止本次启动。通过 `server.py query <原 job ID>` 重查同一作业，以及查看作业内 `work.log`、`output/gpu.jsonl` 和子进程日志。未来正式启动后前 30 分钟按启动确认、+10、+20、+30 分钟观察资源和更新。停止本地监控不影响服务器运行。

正式入口有两个独立提交，按计划授权后分别调用 `server.py submit <SHA> <job> <grid|llama> formal <GPU UUID> --authorize-formal`，以及对选定文件调用 `server.py submit <SHA> <eval-job> <grid|llama> formal-eval <GPU UUID> --checkpoint <best.checkpoint 中的绝对路径> --authorize-formal`。训练恢复仅使用同一生效正式配置的 `--resume <last.pt>` 与新 job ID，严格恢复候选 RNG、CPU/CUDA/Python/NumPy RNG、参数和优化器。正式续接时，若原 best 仍领先，新尝试的终态 JSON 保留原选中 checkpoint 的绝对路径。选中权重路径以终态的 best.checkpoint 为准。正式首次提交无需历史优化器。预跑和正式状态在 checkpoint 内标记不同 mode，正式入口拒绝加载预跑态。正式 E 的测试只发生在选模后。验证用作业 ID、版本、配置和原始输出另有本轮记录。
