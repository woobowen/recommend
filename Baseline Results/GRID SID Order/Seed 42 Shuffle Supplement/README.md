# GRID 训练 seed 42 Shuffle 补评准备记录

> **正式结果已发布，14/14 项完成。** 本页以下正文保留 2026 年 12 月 8 日正式启动前的准备记录；原件缺口已补齐。14 项均沿用各自原 checkpoint 和 SID。

| 模型 | 完成条件 | 每项测试人数 | 正式记录 |
| --- | --- | ---: | --- |
| G1 | S2、S3b | 22,363 | [G1](formal-r0/G1/) |
| G2 | S2、S3b | 22,363 | [G2](formal-r0/G2/) |
| G3 | S2、S3b | 27,530 | [G3](formal-r0/G3/) |
| G4 | S2、S3b | 24,772 | [G4](formal-r0/G4/) |
| G5 | S2、S3a、S3b、S4 | 24,772 | [G5](formal-g5-g6-r0/G5/) |
| G6 | Shuffle2、Shuffle3b | 24,772 | [G6](formal-g5-g6-r0/G6/) |

[14 项原生全精度结果](formal-g5-g6-r0/all-14-native-results.json) · [G1–G4 结果与复算入口](formal-r0/README.md) · [G5–G6 结果与相对 Normal 变化](formal-g5-g6-r0/README.md) · [G5–G6 复现步骤](formal-g5-g6-r0/REPRODUCE.md)

G1–G5 的 12 项完整候选可在对应目录取得。G6 的汇总、有效配置和复算回执在 GitHub，完整候选与逐用户指标通过私下审核包交付。G5/G6 原 checkpoint 和 G6 重拟合 SID 使用已授权的私下交接输入。


2026 年 12 月 8 日（北京时间）。正式评价尚未启动，新增训练 0 次。本阶段的 GPU 工作每项限定两批，batch 为 8。预跑指标仅用于验证流程。

| 模型 | 原 best | 正式测试人数 | 补评条件 | 当前证据 |
|---|---:|---:|---|---|
| G1 Beauty GRID/G3，五 seed 普通 ED | 6500 | 22,363 | S2、S3b | 实物绑定，两个条件均完成有界预跑 |
| G2 Beauty LETTER SID，小型 TIGER | 5200 | 22,363 | S2、S3b | 实物绑定，两个条件均完成有界预跑 |
| G3 Instruments 原 GRID Qwen ED | 6100 | 27,530 | S2、S3b | 实物绑定，沿原同权 Shuffle 对照的冻结源码和配置完成有界预跑 |
| G4 Instruments LETTER SID，小型 TIGER | 5400 | 24,772 | S2、S3b | 实物绑定，两个条件均完成有界预跑 |
| G5 Instruments LETTER SID，另一独立训练 | 5200 | 24,772 | S2、S3a、S3b、S4 | 历史配置及身份已读回，原 best 实物和冻结运行绑定待取得 |
| G6 Instruments 共同目录 GRID 重拟合 SID | 5700 | 24,772 | S2、S3b | V2 扩展及 CPU 合成验证完成，原 best、重拟合 SID 和正式 bound 输入待取得 |

G1–G4 原有 N、S3a、S4，G5 原有 N，G6 原有 N、S3a、S4。历史结果原样引用。G4 和 G5 有不同的 checkpoint 身份。

## 发生过的运行

旧 Toys 严格 Shuffle2 作业 `strict_shuffle2_20261207/attempt-v3` 已安全停机。因果模型保存 15,100 / 19,412 人，历史 SID 双向模型保存 14,300 / 19,412 人。完整分片的顺序、大小与 SHA-256 见 [停机分片回执](paused-parts.json)。四卡释放记录见 [GPU 回执](paused-release.txt)。原进程组已退出，后续续评须校验旧身份和分片，再按原 evaluator 的分片恢复机制重载，使用独立恢复记录。

G1–G4 第四版有界预跑的 [运行证据](evidence-v4/smoke/) 包括 12 份 receipt，退出码为 0。八个录制条件各保存 16 用户，每个用户 10 条候选。另有四个 S2 的文件写出关闭对照，指标及所观察候选记录的 SHA-256 均一致。关闭对照仍执行相同的观测和摘要逻辑。原生 Recall@5/10、NDCG@5/10 由保存的候选和 top-k 离线复算。测试 loss 来自原生汇总，候选不足以复算该值。八个短样本均未覆盖完整测试集或验证历史逐用户重现。

[绑定与核验入口](bindings/)包含 checkpoint、SID、输入分片、测试轴及历史来源。捕获按原 TFRecord 中的唯一 user_id 记录测试行、分片内位置和目标 item，并用原 SID 表核对模型收到的目标 SID。调试记录中的 `row` 表示本次遍历次序。源行按已核验的字典序分片和分片内部顺序定义，分片名及分片内行同时保存。原始 FP32 分数保留为字节的十六进制表示。

GRID 路线保持 eval seed 2026。S2 置换位置 3、4，S3b 置换位置 2、3、4。原模型在带层级身份的 embedding 查表后收集置换。G5 的 S3a/S4 将调用该模型继承的原生排列，仍需在原权重和实际配置上验收。[G6 实现和真实 diff](v2/implementation/)保留 V2 的独立 Shuffle seed 42、规范 JSON、SHA-256、拒绝取模和绝对坐标。25,700 个 CPU 合成坐标回放涵盖置换目录、恒等项及旧模式一致性。G6 的实际模型恢复、正式输入配对和有界运行仍待验证。

## 原资产缺口

- G5 需要原作业 `grid-letter-instruments-normal-20261124-formal-r0` 的 `checkpoint_epoch=000_step=005200.ckpt`，159,007,534 字节，SHA-256 `1bf78fe86100474887f1f5851b9e478cd772a7a45bff5997520946ed4da87a03`。请原运行保管方提供正式结果审核 ZIP 或同一权重及原运行绑定。源 [正式材料](https://github.com/woobowen/recommend/tree/db776a06859852d8a4508a48656b551f3cf2ee8a/experiments/letter_instruments_grid_normal/evidence/formal-final)及 [有效配置](g5/effective_config.yaml)可核对身份。实际入口还需完成迁移后路径绑定、严格恢复和四个条件的预跑。
- G6 需要原作业 `grid-letter-rerun-20261125-formal-r0` 的原 best 5700、重拟合 SID、bound 数据、正式输入身份和配置。[逐项 SHA 和原历史审核 ZIP 身份](v2/implementation/g6-plan.json)供原运行保管方准确交付。已查询当前仓库发布条目，未发现两组的对应权重归档。对其他服务器或账号的资产访问仍由原保管方提供。

## 资源与正式启动门

[G1–G4 非作者复核记录](NONAUTHOR_GRID_REVIEW.md) · [G6 源码复核和边界](G6_SOURCE_REVIEW.md)

ECNU 有四张 RTX 2080 Ti，各 11 GiB。G1–G4 有界用单卡、原 FP32、原 Beam10，PyTorch 峰值保留约 280 MiB。两批窗口约 1.04–1.14 秒，包含首批开销。每条件进程内测试约 3 秒，配置、输入读取和 Python 导入另计。候选 gzip 每 16 人约 3.1–4.0 KB。

按两批窗口线性外推，G1、G2、G3、G4 分别预留约 25、27、32、30 分钟每条件，四模型顺序合计约 3 小时 50 分钟。实际总时间取决于启动时可用卡和并发 I/O。首次启动建议每条件上限 70 分钟，单模型两个条件顺序运行，每条件验收后续下一项。四模型独立单卡具备显存余量，启动前再核卡锁及占用。按短样本压缩率估计八项约 40–50 MB，建议至少预留 1 GiB 给结果、日志和失败留存。两批估计未覆盖长尾样本及并行 I/O。G5、G6 缺本机实测，原 RTX 4090 的单条件历史时长约 319 秒及 333–350 秒，只作历史参照。

正式入口见 [GRID runner](run_grid_formal.sh)，须先获得用户明确指令，按授权模型分组，并依项目 runner 流程脱离 SSH。单一输出目录仅启动一次。入口检查卡锁、当前 GPU 计算进程、冻结输入、严格加载和完整用户覆盖，按条件写出日志和终态，超时、非零退出或复算失败后停止该模型后续条件。失败目录保留排查。正式前还须审定最终启动命令和记录，现有证据只覆盖有界运行。
