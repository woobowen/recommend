# 复现与复核

G5 固定源码来自提交 390df9f508b7dc11eaa57b79a5a91fb5a7f99385 的 experiments/letter_instruments_grid_normal。G6 来自 b08c63940f5351dce63dc4cb8a0f9c6f1d8ac86e 的 experiments/letter_instruments_grid_rerun。g5-source.json 与 g6-source.json 记录文件 SHA-256。G6 运行副本 run_normal.g6-migrated.py 仅修复目标路径被二次替换的问题。G6 入口先核验冻结原文件及运行副本的逐字节差异。

在 ECNU-Server 的 GRID 环境部署本目录入口，核对原资产身份和有效配置。原交接权重及其余私有文件通过已授权项目目录获取。重复使用公用 TFRecord 的三份分片。两套 SID 由各自的权重绑定和数据加载器区分。以新的目标目录运行 run_handoff.sh，参数依次为组号、smoke 或 formal、GPU 索引、输出目录。G5 顺序运行 S2、S3a、S3b、S4，G6 顺序运行 Shuffle2、Shuffle3b。

G5 可用 python recompute_grid.py G5/条件 从保存的候选复算四项检索指标。S3a、S4 使用 python verify_g5_native_orders.py G5 核对历史原生置换。G6 的原始候选、逐用户指标及完整逐行复算所需材料使用私下审核包。evaluate_g6.py 的 replay_candidates 给出复算实现。框架输出提供 test/loss。
