# LETTER Beauty＋LLaMA A′ 阶段审核

本次审核范围为正式方案、实际源码、实验前验收和启动后的连续运行。A′ 的正式模型仍在训练。首轮验证、最终选模、全量生成、正式评价和研究结论以原作业的后续产物验收。

## 实际方案和证据等级

历史 A 用旧双卡 FlashAttention 2 训练并采用标准因果注意力。A′ 与 B 用同一新训练实现，分别从同一原始预训练基座独立微调。A′ 的有效 key 必须满足 j ≤ i。B 在相同 causal 图上开放 H[i] 与 H[j] 同时为真时的附加边，H 标记有效历史 SID token。本次测量该干预对 Normal 推荐能力及物品内部 SID 扰动敏感性的影响。历史 A 用于解释整体执行条件差异。A′／B 是 mask 效应的直接对照。

| 条件 | A′／正式 B 实际值和证据 | 截至本轮的判断 |
| --- | --- | --- |
| 数据与划分 | 固定 Beauty 已映射资产，源提交 8d0154e28de37dbb6e24871c508ad8ddb1921cda。官方 SID 对应 12,101 个物品、12,088 个不同 SID、11 个碰撞组、965 个新增词元。训练 131,413 条，验证 44,726 条，测试 22,363 名用户。采用原 LETTER 留出和原 item/SID 映射。 | 资产 SHA-256、实际基座及 tokenizer 类型、词表和 32,965 词元身份已直接核对。 |
| 模型及初始化 | huggyllama/llama-7b revision 4782ad278652c7c71b72204d462d6d01eaaf7549，8-bit 加载、相同 SID 词表扩展与 seed 42，LoRA-B 零初始化。r=8、alpha=16、dropout=0.05，q/k/v/o_proj 和 gate/down/up_proj，加完整可训练 embed_tokens 与 lm_head，总计 450 个张量、290,037,760 参数。 | 正式 A′ rank0 从 step 0 启动，基座、tokenizer、可训练参数及 optimizer 成员与正式 B 对齐。A′ 预跑与早期 B-mode 冷启动预跑的 450 项 step-zero 哈希逐项相同。B 正式运行未保存逐张量 step-zero 哈希。 |
| 训练输入和提示 | 最近 20 个历史物品，最大长度 2,048，原 17 个 seqrec 训练提示，两个逻辑 rank 各自按 seed 42 抽取。验证每用户两种提示，测试 Prompt 0。原 tokenization、位置、padding、重排顺序及 response-only 目标 SID 与 EOS。 | 共享数据构造与提示 RNG 实现；20 个预跑 micro-batches 和本阶段可直接比较的正式输入窗口与 B 哈希相同。双快照独立 CPU 重放全部 44,726 条验证输入一致。正式 B 没有归档所有提示张量。四轮完整采样流及正式日志中的全部共同窗口在训练完成后核验。 |
| 优化及训练预算 | BF16，ZeRO-2，AdamW；LR 2e-4、weight decay 0.01、β=(0.9, 0.999)、epsilon 1e-8、cosine、warmup ratio 0.01、裁剪 1.0。Micro-batch 8、累积 8、有效 batch 64，8,214 步；temperature 0.8。 | 实际 rank0 生效参数和 DeepSpeed 对齐，预计的预算来自已接受计划。80 micro-batches、10 次真实预跑更新验证梯度、调度、冻结参数及全部可训练族。 |
| 更新边界和选模 | 四轮各 131,424 样本位置，含 11 个补齐位置。全局累积跨轮，验证与保存步为 2053、4107、6160、8214。按最小完整验证 loss 选模，同分取早，以严格权重重载和导出核验接续。 | 有界运行已通过对应机制。正式 A′ 的完整验证和最佳 checkpoint 尚待产生。 |
| 训练与推理后端 | 同一 LLaMA stack 和 RoPE。训练为 BF16 efficient SDPA，使用对齐的显式偏置。生成复用 Transformers 4.31 原生 eager、相同 prefill、cache、位置规则、候选约束和 beam/返回数 20/20。 | A′ 真实首批记录 64 次 efficient forward、32 次 efficient backward。生成真实 GPU 从 A′ 有界权重严格重载，causal native mask、200 次 cache 重排、零次 B mask 调用。B 共享源码字节一致。 |
| Shuffle 与评价 | Normal 保留原序；Shuffle2 重排第 3/4 位；Shuffle3a 重排第 1/2/3 位；Shuffle3b 重排第 2/3/4 位；Shuffle4 重排全部。允许恒等排列，复用固定 replay 和 3a/3b 配对。每条件 22,363 用户、20 候选，使用 SID Hit/NDCG/MRR 和碰撞校正 item 指标，共 16 项。 | 五条件各 8 名有界用户的实际前缀、位置摘要、目标和对应 B 原始输入逐项一致。正式全用户及独立指标复算待产物。A′ 的描述修正为 Beauty.inter.json 插入顺序。 |
| 配对统计 | 共享 NumPy PCG64 用户重抽样，seed 20261113、5,000 次，报告 B−A′、各组 Shuffle−Normal 和差中差 D，使用同次用户索引及无调整百分位区间。 | 独立复算已用 B 的完整正式候选验证。A′ 正式全量分数和研究归因仍待数据。 |
| 运行身份与环境 | A′ 与 B 使用同一物理 GPU UUID、解释器及冻结框架版本。A′ 有独立运行名、计划、授权、输出目录、checkpoint、日志及产物。 | 实际不同的研究条件是 mask。两组预算、有效初始化过程相同。路径、运行名、日志身份、B 历史缺失的哈希与 A′ 演算结果分别处理。 |

## 实际实现与约束

- `attention.py` 的 `allowed_edges` 在有效 query/key 的因果坐标上选择 H×H 附加边。安装函数通过带对齐 stride 的 bias 传入 `scaled_dot_product_attention`，把 CUDA kernel 约束为 efficient。两组共用 Q/K/V、RoPE 和训练 loss。 `inference_attention.py` 保留原生 attention layer，只在 B 的多 token prefill 对历史交集改动原生 bias。缓存解码校验归属和前缀，beam 重排同步处理 KV cache 和 history prefix。
- `formal.py` 的 `plan_fields`、`validate_plan`、`verify_b_reference` 与 `gate_records` 绑定实际 B 基准、A′ 的固定快照及当前真实授权。当前 A′ 授权区分用户授权、内部审核、非作者审核和同一预跑回执。 `verify_training_launch` 验证已接受的 runner 请求、模式、GPU、训练 argv、输出及恢复点。 `verify_selected_adapter` 验证完成的训练、选模、同一快照、mode、config 和权重哈希。 `completed_output` 还要求正式比较回执。
- `evaluate.py` 的 `_authorized_plan`、`_formal_generation_guard`、`_formal_metrics_guard` 及 `_verify_formal_metrics_selection` 验证实际计划、选中 adapter、模式、eager backend、replay、输出命名空间及正式 attempt。既有事务性 `prediction_store.py` 覆盖固定 32 人分块，兼容校验并接续合法块。 `policy.py` 防止预跑写正式目录。原 B 的 frozen commit 和 B 授权原件完整保留。
- `train.py` 中的改动为共用预跑目录护栏和 A′ 有界首批真实 SDPA dispatch trace。正式 optimizer、scheduler、训练循环、collator 和有效标签保持 B 的实现。 `aprime_preflight.py` 比较现实源码及训练数据流并记录有限 GPU 调用； `aprime_results.py` 从两组全量候选复算、逐用户核对和计算配对估计。精确实际源码见两组冻结 manifest 及完整相关 diff。
- 内部运行 28 项 CPU 定向回归。真实 7B 有界训练 737 秒，整链 922.84 秒，峰值 reserved 训练 17,892,900,864 B、生成 21,437,087,744 B。10 步及四次短验证严格选中 step 10 并导出。五条件共 40 条用户－条件记录、800 个候选及 bounded metrics。真实非作者直接检查来源、实际张量、GPU 及 runner 原件。正式预跑和正式运行都使用 r1，已核实无失败 attempt、恢复或重启。初稿阶段更新了旧 B fixture 的调用口径并重跑。CPU 验证重放的原始 stdout 有框架诊断前缀，结构化记录只提取其完整原 JSON 对象。

## 已执行与后续链

原请求已接受，A′ 于 2026-11-29 11:18:44 EST 独立启动，11:20:12 确认首个 optimizer update。正式 GPU 预算 28 小时训练、30 小时生成，CPU 评价及统计合计上限 2 小时，总系列上限 64 小时，首次启动盘空间至少 72 GiB。GPU UUID 或身份、预算、资源余量、非有限值、产物一致性出错时对应入口退出并保留证据。接续仅在原 attempt 经核实已终止后按同谱系、同请求的完整 checkpoint 和累计预算处理。

服务器链负责正式训练 → 4 次验证 → 选模与严格 adapter 验证 → 固定五条件全量生成 → CPU 评价和配对统计。正式训练阶段已经在进行。下一次最高优先级检查是查询原 job。后续仍需实验后内审和真实非作者复核、正式结果发布回读、全量最终审核包和研究结论，须在 Codex 再次上线后执行。

## 连续观测与资源

| 现场观察 EST | 最新训练事件 EST | 更新 / epoch | 已到更新边界的 micro-batch | Loss / norm / LR | update/s | GPU MiB / 利用率 | 可用盘 TB |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: |
| 11:33:58 | 11:32:54 | 110 / 0.0536 | 880 | 4.2081 / 3.2102 / 0.00019999 | 0.146 | 18,862 / 69% | 2.574 |
| 11:49:00 | 11:48:48 | 250 / 0.1217 | 2,000 | 3.7584 / 2.9266 / 0.00019979 | 0.147 | 18,862 / 56% | 2.574 |
| 12:04:02 | 12:03:19 | 380 / 0.1850 | 3,040 | 3.3365 / 2.9650 / 0.00019934 | 0.149 | 18,862 / 76% | 2.574 |
| 12:18:55 | 12:18:06 | 520 / 0.2532 | 4,160 | 2.9600 / 2.9264 / 0.00019858 | 0.158 | 18,862 / 59% | 2.574 |
| 12:31:12 | 12:31:00 | 640 / 0.3117 | 5,120 | 2.7326 / 2.9845 / 0.00019769 | 0.155 | 18,862 / 27% | 2.574 |

五次查询保留同一 request 哈希、supervisor/worker 的 PID、start ticks 和 boot ID。T15 至 T45 有已记录更新跨越 1824.9 秒。从服务器取出的日志前缀到第 650 次更新，共核对 65 个记录步的有限 loss、gradient norm 和 LR。观察范围内进程持续推进，无 OOM、非有限数、进程退出或意外重启。每个观察点为实际查询时的日志尾部，更新数为最近一条已记录更新。

以当前正式的 0.152 update/s 外推，剩余纯训练更新约 13.8 小时，完整验证约 1.9 小时，保存及重载约 8 分钟。五条件生成按 A′ 短样本估计约 20.3 小时。CPU 约 8 分钟，依据 B 正式评价实测 222 秒及本轮复算开销估计。点估计为 **2026-12-01 00:51 EST**，保留约 ±3 小时。B 的 36 小时 53 分是历史参考。数据长度分布、共享磁盘及阶段切换会影响实际速度。包内现场刷新截止为 2026-11-29T12:31:12.719235-05:00，日志采集结束为 2026-11-29T17:32:29.786153+00:00。

## 无需本地维持计算

正式源码冻结提交 `63682a62453219029f04919bac24a440baea1c0e`，部署 manifest `ae6179488b67bd3c8d49a27e8e1dd5c7087561852b857273032b4e3ad9eb6a8f`。服务器重核 182 项源文件的 SHA-256，当前 argv 在该目录执行。原请求绑定固定 GPU 1（逻辑 CUDA 0）、本地解释器、模型、数据、replay 和全部脚本。Supervisor 的 PPID 为 1；worker 独立 session，训练子进程在其进程组中。三者无控制终端、stdin 指向 /dev/null、stdout/stderr 写服务器日志。输入与工作盘是服务器本地 ext4，模型加载设置离线。已断开提交 SSH 并重新连线查到同一请求与工作进程。

关闭本地 WSL、Codex 或 VPN 不会主动终止原服务器进程。停止主动监视后，服务器继续计算，Codex 的后续复核在再次打开时进行。服务器重启、资源或程序异常仍以原 runner 事实为准。

从已配置 Windows SSH 的 WSL 查询原 attempt（只读）：

```bash
/mnt/c/Windows/System32/OpenSSH/ssh.exe -T -o BatchMode=yes new-server 'bash /data/bwwu/lc-rec/beauty-history-attention-20261127/aprime-input-63682a62453219029f04919bac24a440baea1c0e/formal-entry.sh 63682a62453219029f04919bac24a440baea1c0e observe 1'
```

原正式 job `letter-beauty-v2-history-attn-formal-a-prime-letter-beauty-20261129-r1`。正式输出 `/data/bwwu/lc-rec/beauty-history-attention-20261127/formal-a-prime-letter-beauty-20261129/`。后续从该 job 查询进展或终态，按其实际状态恢复监视或验收。
