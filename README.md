# recommend

本分支维护 GRID/TIGER 实验及对应历史产物。阅读[实验、执行证据与复现入口](docs/sid-extensions/EXPERIMENTS_AND_REPRODUCTION.md)，或查阅[仓库收尾、审核 ZIP 与复算](docs/delivery/2026-11-20/)与[现行协作规范](AGENTS.md)。


- [共同 LETTER Instruments 上的 GRID RQ-KMeans 与 V2](experiments/letter_instruments_grid_rerun/README.md) 的正式结果、有效配置、候选复算和预跑证据。
- [LETTER Instruments → GRID 原生 Normal](experiments/letter_instruments_grid_normal/README.md) 的正式全量 Normal、checkpoint 选择、原候选及复算入口。
- [GRID baseline](GRID%20baseline/README.md)：本次 Qwen → RQ-KMeans → 学长 TIGER 基线的代码、完整数据、模型权重传输分片、向量、SID、checkpoint 和历史输出。
- [Baseline Results](Baseline%20Results/README.md)：三个数据集的最终测试指标，以及与 TIGER 原论文、GRID 默认配置和 GRID 各项最高指标的数值及相对百分比对比。

历史大文件通过 Git LFS 保存。按对应实验需要取得发行附件或指定 LFS 对象，使用前核对内容身份。Qwen 原始权重超过 GitHub 的单文件上限，下载后执行 `python "GRID baseline/codex/restore_qwen_weights.py"` 合并并校验。复用已生成 SID 或测试推荐模型时无需重新加载 Qwen。

[2026-12-07 联合材料核查](https://github.com/woobowen/recommend/blob/wbw-sid-order/docs/research/sid-order/README.md#2026-12-07-材料核查)连接本分支历史三域 MLP、两次 LETTER Instruments Normal 及共同目录重新拟合的 run、输入和评价证据。
