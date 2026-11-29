# 三阶段实验记录

| 阶段 | 证据 |
|---|---|
| 实验前 | Beauty Qwen SID、训练种子 42、三种测试顺序为原任务约定。沿用配对基线训练和评测设置，模型改为 8 层因果 T5。非作者先前直接检查了 SID、549 个交互分片及 87 个基线源码文件的哈希，核对了目标四码展平接口、生成缓存与历史重排实现。 |
| 实验中 | RTX 2080 Ti GPU 0 上的独立会话作业 PID 727291，worker PID 727323。[事件](formal_v1/run/events.jsonl) 记录训练步数、验证指标、GPU 峰值和测试进度。[完整作业日志](formal_v1/run.log) 记录每次选模和三种测试。 |
| 实验后 | 正式作业退出码 0，训练终步 6900，最佳 checkpoint 步数 5900。三份测试 JSON 都记录同一 checkpoint SHA 和 22,363 名用户。汇总复算以保存结果为输入。正式历史产物中缺少逐用户候选，因此发布复核覆盖保存指标与产物身份。 |

## 预跑与修正

- [第一次预跑](preflight_v1/status.json) 在训练 forward 遇到目标标签展平问题。[原日志](preflight_v1/run.log) · [模型源码](runtime_v1/decoder_only.py)
- [第二次预跑](preflight_v2/status.json) 完成两步训练，生成检查直接迭代单元素 dataloader 元组时失败。[原日志](preflight_v2/run.log) · [运行源码](runtime_v2/run.py)
- [第三次预跑](preflight_v3/status.json) 通过。缓存与无缓存生成、目标因果性以及同批次不同长度的处理均通过。三种模式各跑两个测试批次。[生成检查](preflight_v3/run/generation_checks.json) · [预跑结果](preflight_v3/run/stage_result.json)

预跑 checkpoint 留存在原服务器作业目录。发布内容保留通过选模的正式模型。三版公共源码依赖使用同一份 `runtime_v3/source_snapshot`，前两版保留各自的模型与运行入口。

## 发布前校验

正式运行与通过的预跑共享 92 项源码清单，发布副本逐项匹配 SHA-256。从 GitHub LFS 下载并校验了 549 个 Beauty 交互分片和一个固定 SID 文件，均与正式输入清单一致。已在下载的正式 checkpoint 上复核 SHA-256，并由保存指标复算结果表。复现入口做了命令行检查，固定权重重新生成和完整重训未在发布阶段执行。实验前非作者检查来自原运行阶段，本轮整理与发布由本执行方核验。