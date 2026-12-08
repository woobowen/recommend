# G1–G4 固定原件绑定

在现有 ECNU-Server 的 Grid Python 环境中，以 CPU 只读执行 `verify_assets.py` 和 `verify_g3_control.py`。两份回执记录服务器的实际原件路径、SHA-256、配置与测试轴。`make_preflight_bindings.py` 生成 G1–G4 预跑输入 JSON，含真实 checkpoint、SID、测试分片和所需历史配置。

| 模型 | 原 best step | 商品 | 测试用户 | 测试分片 | 目标 SID 碰撞用户 | 核验源码文件 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 Beauty GRID/G3 ED | 6500 | 12,101 | 22,363 | 175 | 0 | 87 |
| G2 Beauty 固定 LETTER TIGER | 5200 | 12,101 | 22,363 | 175 | 46 | 83 |
| G3 Instruments 原 GRID ED | 6100 | 10,611 | 27,530 | 1 | 0 | 89（原训练），92（历史 Shuffle 对照） |
| G4 Instruments 固定 LETTER TIGER | 5400 | 9,922 | 24,772 | 1 | 122 | 83 |

原 checkpoint、SID 和数据按文件字节核验；对所有测试 TFRecord 解析用户 ID 与序列，校验唯一性、历史长度下限、物品 ID 范围和目标所在 SID 的碰撞。G1 与 G2 的有序用户—物品序列摘要相同。顺序摘要使用按分片路径字典序读出、每用户写入大端有符号 64 位 ID、无符号 32 位序列长度以及大端有符号 64 位物品 ID 的格式。摘要定义供本轮资产校验使用，模型实际取批方式沿其历史配置。

G3 的 Normal 源于原 GRID 运行。历史 S3a/S4 同权重对照加载 `grid_token_causal_encoder_20261130/runtime_v1/source_snapshot` 的普通 ED Shuffle 包装器，本轮预跑绑定沿用该对照配置。G1/G2/G4 使用各自原模型的已验证 source snapshot 和生效 Hydra 配置。

这组回执覆盖原件身份和测试输入。模型严格加载、生成、候选捕获与预跑资源数据由对应预跑回执记录。
