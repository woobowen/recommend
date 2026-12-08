# 实验 E 本轮授权与验收

本轮为一次性任务。补齐联合调度、选模和训练状态接续，完成有界验证和真实非作者审核，发布所需 GitHub 内容并回读。冻结实际执行快照、重查现场资源后直接正式启动两路。两卡可用优先分置，单卡使用已验证联合调度。服务器任务包含 Normal 训练、验证选模、Normal/S2/S3a/S3b/S4 全测试和汇总。网页 GPT 事后复核。本轮不启动 PU、QU、Beam-QU。

| 路线 | B0 与模型 | 更新、有效 batch、G | 优化器与 warmup | Normal 验证选模 |
| --- | --- | --- | --- | --- |
| GRID-E | Beauty GRID SID，普通 encoder–decoder，B0 seed 42 best 6500，FP32 | 600、16、10，共 9,600 窗口 | Adam 5e-5，30 步，weight decay 1e-4 | 每 100 步，同一原生 512 个有序验证交互行，最高 Recall@5 |
| LLaMA-E | Musical Instruments LETTER SID，LETTER-LC-Rec A0 causal decoder，B0 best 8240，Int8 冻结、BF16 计算、FP32 LoRA/完整 embedding/lm_head 可训练态 | 384、4、20，共 1,536 窗口 | AdamW 1e-5，24 步，weight decay 0 | 每 64 步，同一原生 prompt 0 的 512 个不同验证用户，原生 BF16 beam 的最高 `hit@5` |

两路 Adam betas (0.9, 0.999)、eps 1e-8、grad clip 1、beta 0.04、epsilon 0.2，lambda_NTP 分别 0.025、0.1。独立从各自原 B0、新优化器及正式随机态起步。相同验证分数保留较早步。每路五种测试都使用同一个选中权重。gold NTP 继续用于 LLaMA 训练与诊断。预算固定，不因零奖励或指标改变。预跑五条件使用验证集小样本。

保持每位置 T=1 合法 SID 位置支持内独立有放回、使用候选自己的前缀。完整四位精确一致给 1，其他为 0。每组优势为奖励减组均值，四位置共享序列优势。current logp 可微，old logp、奖励、优势和离散选择 detach。每批刷新后更新一次，固定完整 B0 的访问前缀 categorical KL 加独立原 gold NTP。无 gold 注入、无完整目录 trie、保留重复候选。LLaMA 每个唯一前缀独立 Int8 算概率，恢复候选出现权重。资产绑定、参数范围和原生生成、排序、碰撞及重复口径保持。

同时核训练更新、真实设备 free 与峰值、阶段退出释放、未知进程保护、独立故障隔离、固定样本生成选模、完整状态接续、best/last 和最终同 checkpoint 测试。设备 total/used/free/reserved、每进程占用与 PyTorch allocated/reserved 分开记录。重阶段独占或在不同设备。预期等待分开记录。恢复参数、优化器、候选和各 RNG、数据顺序、游标、LR/warmup、best 身份。

正式接收、进程启动、入循环和首次完整 update 各自记录。以两路均有完整正式更新的时刻为共同监视起点，取约 +10/+20/+30 分钟快照。检查更新、窗口、LR、梯度/loss 有限性、分项、奖励和候选统计、验证、资源、异常和后台作业状态。异常只处理受影响的己方任务。监视结束后服务器继续固定预算，网页 GPT 一般审核意见仅报告给用户。交付固定 GitHub 链接与单 ZIP，提供包外 SHA-256。

来源为用户当轮授权、冻结准备提交 `aa1bbeda37ad67828689af181f4d4807ea477591` 和上轮建议执行提交 `33a4b7b5bc7ed2d33cabd5e5bf532c514e875546`。现行规则从 `/home/addaswsw/recommend/` 实际读取。运行树为 `/home/addaswsw/recommend-worktrees/experiment-e-prep`，发布范围为 `woobowen/recommend` 的 `wbw-sid-order` 实验 E 目录。
