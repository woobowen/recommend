# 实验三阶段记录

## 实验前

用户此前先确认在 Beauty 与 Instruments 检验 decoder-only，再要求保留 encoder–decoder 并按 SID token 逐位施加因果 mask。按各域原有效配置、SID 和 TFRecord 训练，三阶段共用同一种 mask。各组最佳权重由验证 Recall@5 选择。服务器无 Git 导出，正式源码身份取运行时的 `source_manifest.json`，发布提交记录归档版本。

[Beauty 单向预跑](causal-beauty/attempts/beauty_preflight_v1/) 和 [Instruments 单向预跑](causal-instruments/attempts/instruments_preflight_v1/) 保留注意力生效检查。[Instruments decoder-only 预跑](decoder-instruments/attempts/preflight_v1/) 保留 cache 对照、目标因果性和混长 batch 对照。[Beauty decoder-only 三次预跑](../Beauty%20GRID%20Decoder%20Only/audit.md) 记录前两次失败与最终通过。

## 实验中

各组的 `formal/status.json` 保存原 GPU、worker PID、真实 argv 和结束时间，`formal/run/config.yaml` 保存最终生效配置，`run.log`、`run/events.jsonl` 和 `run/progress.json` 保存训练、验证、测试与进度采样。历史 cwd 由各版 `run.py` 的 `os.chdir` 与原 `--project` 一并确定。Beauty decoder-only 的对应路径为 `formal_v1`。[发布时环境读取](environment.txt) 来自原 GRID 解释器。

## 实验后

四组作业均退出 0。验证选中的步数分别为 Beauty 单向 10,900、Instruments 单向 7,600、Beauty decoder-only 5,900、Instruments decoder-only 5,300。阶段结果记录验证分数、checkpoint SHA-256、测试用户与三个单次测试。Instruments 单向作业还保留历史双向 checkpoint 的全测试对照；该对照并不增加新训练数。保存指标由 [summarize.py](summarize.py) 复算，相对变化以同组 unshuffle 为分母。[服务器原件核验](export_receipt.json) 覆盖四组固定源码、checkpoint、SID、输入分片和 12 份正式 JSON。历史阶段没有可追溯的独立人员实时审核记录，发布时非作者另读原件及关键差异，其范围见当前发布审核记录。

[发布时非作者核查](publication_review.md)
