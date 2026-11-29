# LETTER Beauty / LLaMA 正式 B 终态非作者复核

**B-only 终态与结果交付可核对。** `/root/independent_observation` 独立读取服务器终态原件和已保存的 CPU 评价结果，并复核 2026-11-27 的固定发布启动记录 `a4a114a22073109feafee1f2d92c208e76b54ca2`。本次复核使用只读服务器命令和单线程 CPU 汇总检查。

## 正式 job 与训练选模

- `letter-beauty-v2-history-attn-formal-b-letter-beauty-final-20261127-r1` 为同一计划、第 1 次正式 attempt。服务器保存的两份 request 相等，规范化 SHA-256 `d497fdb5733a5ff672385516f433d5a3964f8cbb3e4137a56971df66b48d3177` 与启动记录、接受和 claim 回执一致。固定执行版本 `f35a06132c9a969b04b782f8d98f32de966da947` 与计划、训练配置、评价配置的哈希均匹配。runner 终态 `SUCCEEDED`，退出码 0，清收在 `NORMAL_EXIT_CHECK` 验证通过。总墙钟 132,796.160301 秒，即 36 小时 53 分 16 秒，2026-11-29 10:25:09.601930 UTC 终止。
- 原始 `rank0.json`、`trainer_state.json`、训练事件、四份 checkpoint 回执和训练交接记录一致。固定基座从初始权重开始，完成 4 epoch、8,214 optimizer updates 及 65,712 micro-batches。训练报告记录 BF16 efficient SDPA。四个验证边界各保留 44,726 样本记录。

| Epoch | Step | 验证 loss |
| ---: | ---: | ---: |
| 1 | 2053 | 2.0594544410705566 |
| 2 | 4107 | 1.777486801147461 |
| 3 | 6160 | 1.6764116287231445 |
| 4 | 8214 | 1.683347463607788 |

- 最低 loss 选择 step 6160。实际选模、严格 DeepSpeed 重载和导出一致性回执指向同一 checkpoint。step 2053 和 4107 的清单与验证回执仍可读，完整 checkpoint 路径已被轮转；step 6160 和 8214 的现有清单分别与对应回执匹配。导出的 adapter SHA-256 为 `e30e158c35f5bc29c860e31a2bb42aa42db274ce902d75aa2c6dbba24cec306e`。

## 生成及实际用户轴

- 五个条件都绑定同一份上述 B adapter，正式 eager 运行参数为 20 beams、20 returns、每条件 22,363 用户。生成重载记录的 450 个 tensor 校验均为通过。独立查阅 699 份连续块回执（698 块各 32 用户，最后一块 27 用户），逐块匹配固定 assignment、运行 spec、五条件成员和 3,495 个原始块文件大小。各条件逐块字节之和与对应最终合并文件的实际长度和完工清单相等。五份生成 rank0 原件及汇总的哈希分别匹配完工清单，五个正式 CPU 报告的预测 SHA 则分别匹配该生成完工清单。
- 从固定 `Beauty/Beauty.inter.json` 的 22,363 个键按插入顺序重算用户轴，并逐行核对五个 `per_user.csv` 的 user ID 和 row index。原 Beauty 中间数据 SHA-256 为 `8809584b8b78fa6561771c88911ed65bd716fc9926fca1e581e6a1ab578ccfd5`，用户轴 SHA-256 为 `7430079e2b917dfa5e4bb8ead2702fb6c622fb48ffb684dd2889780f9480af7f`，与生成 spec、CPU 各条件和配对文件一致。产出的 `evaluation-config.json` 中 `user_axis` 的 Instruments 文案为遗留描述错误。实际数据绑定、行顺序与数值均支持 Beauty 用户轴。保留原文件字节用于审计。

## CPU 汇总复算和边界

- 独立重算正式输出内 `metrics/completion.json` 登记的 59 个成员的大小和 SHA-256。五份逐用户 CSV 各 22,363 行，行身份字段跨条件精确一致，数值与各自的原始 NPZ 矩阵精确匹配。独立以 `math.fsum` 汇总全部 5 × 16 项指标，结果与各条件 JSON、配对汇总 JSON 及 `metrics.csv` 逐值相等。
- 对已有逐用户矩阵做同轴减法，复算 5 × 16 项配对点估计，与保存结果最大绝对差 `1.3010426069826053e-17`。配对完工原件记录 5,000 次共享用户轴 bootstrap，PCG64 种子 20261113，索引 SHA-256 `2c3905c7666c8639a02c2836cf34217c6d49d0753de1a25f81cec5c1bd2b031d`。对原始保存的 `(5, 5000, 16)` 组 draw means 重新求全部 160 个线性 2.5%/97.5% 分位端点，结果与配对 JSON、CSV 逐值相等。复核范围覆盖已存 draw means 的端点复算、配对点估计和实际轴对齐。每个 draw mean 从用户样本分布重新计算，以及模型预测全量语义复算，留作独立统计或复现实验。
- 本次轻量复核对较大预测、基模和权重依赖现有正式完工检查及绑定。上一项 `observe --verify-completion` 回读对正式选中 adapter、五份合并预测及 CPU 产物进行了完整校验，详见保存的 `b-verified.json`。本次另做独立的元数据和 CPU 原件检查。相关 runner 目录、输出根和当前进程的只读检查均未发现同谱系 A′ 正式作业。历史 `old-causal-r0` 为旧权重技术对照。签发范围为已获授权并完成的 B 链，A′ 因果对照仍待另行授权与实验。

同目录下的 `verify-b-terminal.py`、`reaggregate-b-cpu.py` 是本次直接执行的检查代码，配对的 JSON 是实际 stdout。前者在 `new-server` 运行 `/usr/bin/python3 -B -`，后者运行 `env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /data/bwwu/envs/letter-20261110/bin/python -B -`。两个进程都从 stdin 接受对应代码。现场终态元数据于 2026-11-29T12:16:26.889610Z 核验。
