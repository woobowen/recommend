# GRID 三类框架与 B0 来源

`grid_units.json` 给出 12 个 GRID 计划 B0，`grid_axes.json` 固定三套 SID 和 TFRecord 字节身份。三种模型在同一数据域使用同一套轴，各自从独立发布的下游 B0 加载。加载前核验完整 checkpoint、SID 和 TFRecord 的 SHA-256；原生 Instruments 另核 item mapping。实际模型用 Lightning 容器中的 `global_step` 和全部 `state_dict` 键执行严格加载。CPU 检查、GPU 更新和最终审核分别记账。

| 数据 | 普通 ED | GRID decoder-only | Token-causal ED |
|---|---|---|---|
| Beauty | 42 / 6500，43 / 7600 | 42 / 5900，第二 B0 未定位 | 42 / 10900，第二 B0 未定位 |
| 原生 Instruments | 42 / 6100 | 42 / 5300 | 42 / 7600 |
| Toys | 42 / 6400 | 42 / 6300 | 42 / 7000 |

Beauty 的普通 ED 来自独立五种子训练，Toys 普通 ED 也来自该交付的 five-seed 系列。Toys decoder-only 和 causal ED 分别采用 Follow-up 对应的已发布 B0。本轮已从已校验 TFRecord 实际计数，Beauty 22,363、原生 Instruments 27,530、Toys 19,412 个测试输入。原生 Instruments 是 10,611 项，其 TFRecord、item mapping、SID 与普通 ED 由同一个原生 Instruments release 绑定，两份改架构历史输入 manifest 的同三份数据和 SID 哈希已经逐项比对。三套 SID 的形状为 Beauty 4×12,101、Toys 4×11,924、原生 Instruments 4×10,611。

Beauty 第二 B0 定向核对了原始 decoder-only、GRID SID Order、Follow-up、五种子发布和 new-server 上 bwwu 相关旧记录与资产入口。Follow-up 的两份架构 seed43 权重属于原生 Instruments。未取得对应 Beauty 改架构第二份独立训练证据，保留两个 B0 单元及其 16 个方法格作为资产依赖阻塞。将来若确认确实需要补建，按相应历史框架、同一 Beauty 数据/SID、独立下游随机种子和原生 Normal validation 选模另行训练。现有 seed42 的终止点为 decoder-only 6900、causal ED 11900，可供另排预算时参考。原件与配置来源均保存在逐单元 map；本轮只使用已有模型。

## 输入、原生模型和优化接口

- 训练输入沿用 E 的原生 TFRecord 连续窗读取。固定 Normal、训练源 16 条序列的组、原 128 条窗口抽取上限与 120 个 SID token 的截断，目标占最后 4 位，最长历史 29 items。训练余下窗口的顺序由固定种子决定。
- 普通 ED 使用四层双向 T5 encoder、四层 AR decoder 和 cross-attention。原生 Instruments seed42 训练源的原始 T5 文件与 E 保存的本地文件 Git blob 同为 `c48bd4d5f825139ecc4e3eb846ebbde677915782`；发布的同权重 bidirectional control 已用 `ShuffleModel`，其配置、checkpoint SHA 与生成结果保存在 `grid_sources/instruments-ed-42-shuffle-control-*`。
- Causal ED 使用历史 `TokenCausalEncoder` 类，只在 encoder 首块的相对位置 bias 加逐 token 的上三角遮罩，后面 encoder 块复用同一 masked bias，decoder 保持原 AR 行为和 cross-attention。三个域的历史 hook 源逐字节一致。
- GRID decoder-only 采用发布的 8 层 T5 causal stack，历史 embedding 依层级 lookup 后插入 SID separator，再插入 prediction token 和候选已有前缀。首码读 prediction token，后续码由前一码位置产生。历史 Beauty 与 Instruments/Toys decoder-only 源仅一条用于报错的句子不同。
- 三类模型都使用四个位置各 256 合法 action 和按位置计算的原生 gold CE 总和。搜索/采样和无梯度 old replay 只看历史与已生成的候选前缀，旧分数记录逐位 log probability。模型在正常 dropout 状态做 gold 更新，生成与带梯度重放处于同一 eval dropout 语义。
- 四码完整生成后依据已绑定目录判合法。训练 beam 采用 IPA 的 T=1 逐 token 分布和累计条件 log-prob。评价分别调用各模型原生 beam 10，保留其累计概率字段和原生 Recall/NDCG 口径。同步固定 eval seed 2026、原始层级 embedding lookup、按用户和位置的历史 hash 与 identity permutation。
- B0/probe 的候选和 gold 适配可由 `check_grid_route.py` 复核。它读取真实 B0、用训练集最短/中位/最长窗口核对因果性、目标隔离和原生 CE，使用固定 3 条验证记录运行五种原生生成。它可另做实际测试输入计数，只读 TFRecord，不调用 test 推理。此 CPU 入口不产生 optimizer 更新。

## 取得资产和复核

既有 Beauty seed42 B0 路径来自 E，源为 five-seed release 同一成员 SHA。新下载走 `grid_asset_downloads.json` 的发布文件，优先已有文件；`acquire_grid_assets.py` 验证整份 release 文件与 ZIP 成员，`acquire_grid_ranges.py` 验证 HTTP 字节范围和最终 checkpoint SHA，ZIP 路径另检查压缩方式、local/central member identity、CRC 与解压后 SHA。按分段恢复时，本轮未整份下载或验证全部无关 ZIP 成员。实际源、命令、时间和成功哈希在远端 acquisition 记录；部分传输与终止原因保留。new-server 整文件传输在本轮达到时限后，已用可续传的选择范围恢复，通过 WSL 和 Windows SCP 搬运较快的结果。原生 Instruments 从已在 WSL 保存并核对了全 ZIP SHA 的发布原件定向提取。服务器接收各权重时重新核对文件大小和发布 SHA。

逐 B0 CPU 原始生成、恢复来源、异常和三套去重的 SID 目录已在本轮审核材料内。`verify_grid_preflight.py` 从原始预测复算五条件的目录合法性、历史排列、同轴样本和目标一致性。
