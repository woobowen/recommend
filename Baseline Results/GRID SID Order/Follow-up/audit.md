# 三阶段记录

## 实验前

用户先要求在前四组上用最佳权重补两个后缀条件，随后要求 Instruments 换一个训练种子、增加 Toys，并补全固定首位条件。资产身份、模型选择及输入分母见各作业的 `run/inputs.json`、`run/config.yaml` 和 `run/source_manifest.json`，启动时检查结果见 [启动回执](startup_readback.json)。

## 实验中

运行目录下的 `status.json` 记录 argv、GPU 映射、进程和终态，`run.log`、`run/events.jsonl`、`run/progress.json` 保留输出和阶段。各 `smoke_v*` 和 `preflight_v*` 目录保留原件。较早的后缀 smoke v1 暴露了 encoder 参数名不匹配，v2 修复。新增训练预跑 v1 的 Instruments 暴露进度记录导入问题，Toys 暴露核对文件范围遗漏 items 分片。v2 修复这两项，Toys decoder-only 另在 v3 移除了两个配置值为 false 的注意力导出参数。通过预跑后分别启动正式训练，失败预跑未作为初始化权重使用。

固定首位补测由独立作业重用正式最佳权重。Instruments 单向 encoder 的队列记录在对应运行的 `keep1_queue_v1`。队列目录中历史符号链接 `launch_keep1.py` 指向相邻 `../keep1_runtime_v1/launch_keep1.py`，发布仅收录目标文件字节。预跑 checkpoint 是临时验证产物，服务器保留原件位置，Release 提供四份正式最佳权重。

## 实验后

服务器正式结果共 28 行，涵盖较早的 8 次后缀评估以及四个新增训练各 5 项测试。逐条核对了测试 JSON 和对应阶段记录，测试覆盖 Beauty 22,363 名、Instruments 27,530 名、Toys 19,412 名用户。本文所列正式训练和评估作业均退出 0。导出时重新校验 8 个最佳 checkpoint、各次执行源码以及 485 份唯一的新增输入文件与 SID。[导出回执](export_receipt.json)

非作者复核由同一任务中的独立 Codex 审核者执行，直接读取了服务器原始阶段和测试记录、源码清单、输入清单及新权重。审核逐项比对了 28 条归档记录与服务器正式输出，确认了四次新增训练的五种条件和权重对应。发布核验以保存指标复算和文件身份核对为范围，历史运行只保留原先保存的汇总指标与置换计数，逐用户候选和逐候选排序轨迹未归档。
