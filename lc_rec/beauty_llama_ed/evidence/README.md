# 历史记录说明

以下保留 2026-12-03 上轮 PARTIAL 及三轮修正的原事实；不代表新一轮已授权修复的最终状态。新轮次单独记录于 `repair-20261204/FINAL_REPORT.md`，旧失败不改为通过。

# LETTER-Beauty-LLaMA-ED 预跑证据

## 修正与原件

| 轮次 | 现场证据与处理 |
| --- | --- |
| Round 0 | launcher 使用了 `letter-beauty-ed-`，已验收的 Beauty runner 要求 `letter-beauty-v2-`。申请在创建作业前拒绝，远端无该 job、无 GPU worker。 |
| Round 1 | 将请求绑定到固定 V2 命名空间并保留选模状态的 epoch 文件。int8 7B 训练完成至控制 cursor 24，保存点为 cursor 20、pending 4。退出码 0。runner 发现 leader 退出后尚有编译辅助进程，清收并给出 `WORKERS_TERMINATED` 终态。验证组为空后才提交恢复。 |
| Round 2 | 加入已验收 Beauty 环境原用的 `TORCHINDUCTOR_COMPILE_THREADS=1`。重载 cursor20 及 pending 值逐张量严格匹配。恢复与控制在 cursor 21–24 的样本、模板、loss 及总 grad norm 一致，但个别 cross query 和 RMSNorm 微分张量的哈希不同。该 attempt 退出 1。原始失败日志及逐张量对照保留。 |
| Round 3 | cross attention 使用适合 5 个 query 位置的 SDPA math 路径，ED 的 cuBLAS 工作区配置设为 `:4096:8`。其余 backbone 自注意力沿用 SDPA 调度。重新从规定初始化做一组有界训练、恢复和生成。保存控制分支 cross Q/RMSNorm 的实际张量，可对不完全相等的继续计算作数值比较。检查点重载仍要求精确恢复。 |

Runner 及历史材料原件保持其实际记录。实际 preflight GPU 根为 `/data/bwwu/lc-rec/beauty-llama-ed-20261203/preflight-r3`。Round 1／2 的训练原件在 `preflight-r1`，被拒请求在 `preflight-r0`。日志原始时区是 UTC。分支使用前的实地核对见本轮交付中的机器记录。

## 结果与范围

**PARTIAL。正式准入未通过。** 最终训练与原生成 commit 是 `627a6e7e686d23faca55e9514c323ad6d073400c`，冻结路径为上级服务器根的 `releases/627a6e7e686d23faca55e9514c323ad6d073400c`。只读诊断 commit 为 `07b591e8`，启动时逐文件核对与预跑实现相同的模型、数据、状态、生成和配置字节。两次 GPU 训练、首次分块生成，以及后置诊断均正常退出，第二次生成退出 1。它在 4 块写齐后触发 `ValueError: beam cohort divergence: no_cache`，原作业没有发布合并 `final/`。

- 全量 CPU 核验通过。四轮 525,696 次实际呈现对应 131,413 条训练样本，验证 44,726 行、5,591 批。五条件均逐用户对照 22,363 人，逐位置输入哈希及原 V2 排列一致。首次 CPU 作业达到 1,200 秒上限，前四轮训练及完整验证证据已齐。新查询证实旧进程组为空，后续 CPU 作业重核已通过部分的摘要，再完成全量测试轴，独立退出 0。原 CPU 超时状态保留。 [CPU 回执](results/cpu-full-replay.json)
- 真 7B 单卡预跑共有 6,799,880,192 个唯一参数、323,608,576 个可训练标量、470 个训练张量，新增 cross-attention 共 33,570,816 个标量。训练前后 289 个冻结张量哈希相同，470 个 trainable 哈希发生变化。候选状态从 5 次优化器更新和两次各 32 行的短 Normal 验证选出，loss 为 8.2084022760、7.8622769117，第二次较低。独立交叉熵误差 `6.9034e-7`。checkpoint on/off 同样本同 RNG 的 loss 与审计梯度一致。严格重载恢复 470 个待累积梯度，cursor 21–24 与连续对照逐哈希一致。正式环境仍计划从指定 seed 的新初始化启动。 [独立训练复核](nonauthor/gpu_final_training_oracle.stdout)
- 使用选中状态生成了 12 名用户、5 条件、20 候选共 1,200 个实际候选。最短 79 token、最长 159 token，包含实际碰撞目标与天然恒等样本。G2 恢复时验证并沿用已提交的第 1 块，随后提交余下 3 块。原块摘要与派生评分输入逐字节对应。独立、冻结项目 evaluator 及作者 CCE 复算 16 项的最大绝对差为 0，保留了 1,140 个目录外候选。实际候选未命中目录碰撞组，碰撞与重复候选评价由历史原件及专项 fixture 覆盖。该小批次没有目标命中，全部 16 项的均值为 0。预跑分数只用于协议验收。 [派生评分凭证](results/candidate-audit-view.json) · [逐用户复算](results/metrics/per_user.csv) · [非作者原块核验](nonauthor/gpu_final_committed_rows_oracle.stdout)
- 真实 BF16 7B 两端长度诊断验证全可见 source 能让后部历史变化传至 encoder 首 token，再影响 decoder 最早预测。其最大差分别为 0.5 和 0.25。未来目标对更早预测、padding 内容扰动、改变一名用户对另一用户的影响为 0。
- 缓存与无缓存在两个极端用户的 top-20 交集均为 12。公共候选的 score 最大差分别为 0.1269848 和 0.1084745。固定同一 cross K/V 后，交集仍为 13 和 12。固定候选前缀时两条 self 路径的最大平均 score 差为 0.0588243 和 0.0702851，cached 单条与混合 batch 的候选交集为 16 和 15。缓存路径内部的逐 token log-probability 独立重算在 `2.70e-7` 内复现实际分数。上述结果无法把跨执行路径差异解释为近并列，保留原验收失败。 [诊断汇总](results/cache-diagnostic.json) · [非作者审核](nonauthor/AUDIT.md)
- 训练峰值 allocated/reserved 为 16,417,971,200 / 17,618,173,952 字节，最长历史加 20-beam 及诊断的峰值为 15,131,245,568 / 15,944,646,656 字节，设备可见容量 25,252,724,736 字节。实测最大保存 5,178,476,774 字节，含 4 个微批的 pending 梯度。正式时间与存储估算基于已提交的有界候选原块，预计约 74.88 单卡小时，不作为正式实测。正式两个阶段的独立请求可 dry-run，硬上限分别 59 h 与 47 h。 [资源外推](results/resource-envelope.json) · [正式入口](../FORMAL.md)

这一轮已用尽三轮集中修正。若进入新的获授权修正，最小范围是用相同前缀和相同 K/V 从各层定位数值分叉，先以 FP32 或固定同一 SDPA 路径做参考，恢复可解释的跨 cache、padding 和 batch 语义，再用同一选择状态和用户轴重做有界生成验收。现有证据已经足够确定正式运行应停在这里。源权重、训练、V2 条件或指标无需为诊断改动。
