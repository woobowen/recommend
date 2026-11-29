# Beauty Qwen SID + GRID decoder-only

维护人 Jingchen Yin（Justin-hub-coder）。实验比较 Beauty 上 GRID 推荐器对历史商品内部 SID 码位重排的敏感度。上游采用固定的 Qwen2.5-7B → RQ-KMeans 四码 SID。训练种子为 42，评测种子为 2026。正式训练于 2026-11-28 12:58（北京时间）结束，三种顺序均评测了 22,363 名用户。

- [结果](metrics.md) · [Encoder–decoder 配对基线原始记录](encoder_decoder_seed42/stage_result.json)
- [复现与资产](reproduction.md)
- [正式运行记录](formal_v1/status.json)、[最终生效配置](formal_v1/run/config.yaml)、[原始结果](formal_v1/run/stage_result.json)
- [三阶段记录](audit.md)

## 运行代码

[launch.py](runtime_v3/launch.py) 获取 GPU 锁并启动 [run.py](runtime_v3/run.py)。后者校验输入，读取 [Beauty 历史有效配置](runtime_v3/baseline.yaml)，将模型目标改为 [GridDecoderOnly](runtime_v3/decoder_only.py)，沿用 GRID datamodule、Lightning 选模和评价器。运行目录是学校服务器上的无 Git 导出。真正使用的文件由 [正式源码清单](formal_v1/run/source_manifest.json) 固定。分支上的历史源码基点是 `88289d653cef83fc9318f4de8f814a99a6a783fc`，实际运行源码身份以清单中的逐文件 SHA-256 为准。

训练从头初始化 8 层因果 T5，共 12,340,800 个参数。历史商品按时间顺序展开，每件商品的四码共享一张按原层级偏移索引的 SID embedding 表，每件后加分隔符。历史末尾的预测标记和前三个目标码各监督一个下一码位置，四个层级头的交叉熵相加。padding 使用 mask，训练使用右侧 padding，生成对齐预测标记后缓存历史 KV。

[ProtocolMixin](runtime_v3/source_snapshot/codex/plan_v1_1/protocol.py) 仅在测试重排历史商品的前 3 或 4 个已查表 embedding。排列由数据集名、用户 ID、历史位置、模式和种子 2026 决定，包含恒等排列。目标四码始终按标准顺序生成。三组共享以验证集 Recall@5 选出的最佳权重。正式配置采用 beam 10，合法前缀屏蔽关闭。复用 GRID 的候选概率乘积排序，评价单位是单用户完整目标 SID 命中。正式产物保留各模式汇总指标和测试用户计数。
