# LETTER Beauty A′ 实验后内部验收

## 运行终态

PASS。2026-12-01 09:42:42 EST 查询原 job `letter-beauty-v2-history-attn-formal-a-prime-letter-beauty-20261129-r1`。它于 11 月 29 日 11:18:44 EST 启动，于 12 月 1 日 02:04:26 EST 退出 0，总墙钟 38 小时 45 分 42 秒。回执使用原 request SHA-256 `a9eec2e2242d9741dcb1d3f61f8153d52f8900fd2c1e60c21de25d5e51013e81`。终态 supervisor、worker 和 process group 均无存活成员，正常退出清收已验证。正式谱系仅有 attempt 1，冷启动，无接续、重训或重生成。

使用服务器冻结入口执行了 `formal observe --verify-completion`，复验选中 adapter 的文件身份、合并生成回执、正式评价 manifest、比较产物和阶段关联。原工作快照为 `63682a62453219029f04919bac24a440baea1c0e`，冻结清单 SHA-256 为 `ae6179488b67bd3c8d49a27e8e1dd5c7087561852b857273032b4e3ad9eb6a8f`。验收另从实际终态日志中的报告重新核对全部 368 条效应记录的点估计公式。输入真值和独立全量非作者验收见同包原件。

## 训练、控制变量与选模

A′ 从 seed 42 的原预训练 `huggyllama/llama-7b` revision `4782ad278652c7c71b72204d462d6d01eaaf7549` 独立微调。四个 epoch 完成 8,214 次 optimizer update，总计 65,712 个 micro-batches。两个逻辑 rank 以八行为块交错，每轮 131,424 个样本位置，A′ 和 B 四个实际 epoch 序列文件逐字节相同。跨 epoch 组成的 8,214 个更新批次哈希为 `83afc71934bffdc346c7e9dba1d30410bb573c0aa53728299e9d62f20b2370ab`。核对 B 保存的全部 312 个 micro-batch 窗口，input IDs、labels、历史 SID mask、每行历史 token 计数和 shape 均一致。

实际 Beauty 资产、官方 SID、模型和 tokenizer 身份、训练参数、梯度累积、LoRA 加 embedding/head 的 450 个可训练张量、optimizer membership 和 DeepSpeed 设置与 B 相同。正式 A′ 与 B 均记录 4,921,216 次 BF16 efficient SDPA 层调用。生成沿用原生 Transformers eager 和同一模型调用入口，A′ 共 559,075 次 mask 调用及 559,075 次 cache 重排，双向 mask 调用计数为 0。评价配置的 Beauty 用户轴文字已经修正，固定用户轴、数据和评价协议一致。

两组沿用同一基座、seed、初始化过程、提示模板和随机过程。A′ 和早期 B-mode 预跑的 450 个初始张量哈希逐项一致。正式 B 完整 step-zero 参数哈希未归档。两套冻结源码的 44,726 条完整验证输入 CPU 重放结果一致，B 正式运行保留了协议和损失。此证据支持相同实际初始化口径，逐位追溯范围为已保存的预跑张量。两组正式源代码共享同一 mask 实现、训练及推理主体，唯一预定研究干预为历史可见性。显存、实际用时、耗时所反映的运行资源与模型训练轨迹属于观测差异。

| 验证步 | A′ 完整验证 loss |
| ---: | ---: |
| 2053 | 2.055760622024536 |
| 4107 | 1.773955225944519 |
| 6160 | 1.676041841506958 |
| 8214 | 1.7007839679718018 |

按最小 loss、同分取早选 step 6160，经原生 DeepSpeed 严格重载和导出张量核验。生成绑定的 adapter SHA-256 为 `7f88550bd0361adefe3e48a0d411566beb5befeaf8347268c9fe8f6adb8db8c0`，adapter manifest SHA-256 为 `d5e8f2f643f402b211d03de3ce8a031df3f01642dcb250fa67cb56d3267f3244`。

## 生成、全量复算和统计

A′ 和 B 各自含 699 个完整分块、五条件各 22,363 名用户和 447,260 个原始候选。合计每组 111,815 条用户－条件记录、2,236,300 个候选。比较阶段从完整原始 token、SID、sequence score 和稳定排序出发，核对用户及目标轴、实际 prefill、历史长度与位置、固定 V2 排列及候选约束；5 个条件的输入摘要逐项一致。A′ 每个条件的 16 项指标和逐用户结果与正式 evaluator 的最大差值均为 0。Top 20 无重复候选，各条件无效候选分别为 1,051、646、145、244、40，保留原候选和排序并按原评价定义处理。SID 碰撞和 CCE 按固定 catalog 计。Shuffle2／3a／3b／4 各有 640／6／6／0 条恒等输入，全部对应的候选、次序和分数与自身 Normal 一致。

5,000 次有放回用户级配对 bootstrap 使用 PCG64 seed 20261113，共同抽样索引 SHA-256 为 `2c3905c7666c8639a02c2836cf34217c6d49d0753de1a25f81cec5c1bd2b031d`。对照官方配对 draws 的最大绝对误差为 A′ 1.11e-16、B 4.08e-17。固定 A′／B 两个已训练模型，计算用户抽样下的未校正 95% 百分位区间。历史 A 来自固定发布的完整正式汇总，只进行描述性比较。

## 资源与原件

物理 GPU 1，UUID `GPU-59cac3bd-3645-668b-79c8-839e0d878893`，RTX 4090 对应逻辑 CUDA 0。训练进程用时 17 小时 17 分 25 秒，峰值 allocated 14,781,650,944 B、reserved 19,056,820,224 B。五条件生成 21 小时 19 分 46 秒，峰值 allocated 19,662,685,696 B、reserved 22,299,017,216 B。CPU 正式评价和比较实测分别为 232.89 秒与 122.73 秒。终态查询时 GPU 1 回到 1 MiB，无本任务计算进程。正式 A′、B 原件均保留。本轮未安装依赖，未进行研究修正轮或计算重试。

B 的原始终态墙钟为 36 小时 53 分 16 秒，训练进程 17 小时 11 分 17 秒，生成 19 小时 35 分 48 秒。两组生成的峰值 allocated 和 reserved 完全相同，A′ 本次生成实际多用约 1 小时 44 分。现有证据只支持报告实际用时差。A′ 正式工作日志检查未见 OOM、训练非有限数、Traceback 或程序异常退出。

原件根为 `new-server:/data/bwwu/lc-rec/beauty-history-attention-20261127/formal-a-prime-letter-beauty-20261129/`。五条件候选见 `generation/final/*/predictions.rank0.jsonl`，逐用户指标见 `attempt-r1/metrics/*/primary/`，全量对照见 `attempt-r1/comparison/`，选中权重及完整 checkpoint 留在 `training-r1/`。使用已有权限和原 runner 查询同一 job，后续复核直接读原状态和产物。
