# recommend

- [GRID baseline](GRID%20baseline/README.md)：本次 Qwen → RQ-KMeans → 学长 TIGER 基线的代码、完整数据、模型权重传输分片、向量、SID、checkpoint 和历史输出。
- [Baseline Results](Baseline%20Results/README.md)：三个数据集的最终测试指标，以及与 TIGER 原论文、GRID 默认配置和 GRID 各项最高指标的数值及相对百分比对比。

大文件通过 Git LFS 保存。使用前请运行 `git lfs pull`。Qwen 原始权重超过 GitHub 的单文件上限，下载后执行 `python "GRID baseline/codex/restore_qwen_weights.py"` 合并并校验。复用已生成 SID 或测试推荐模型时无需重新加载 Qwen。

- [Beauty：LETTER SID＋Llama推荐与三种shuffle](Baseline%20Results/Beauty%20LETTER%20Llama/README.md)：GPU2/3正式训练及三组完整测试、原始候选、最优adapter与复现材料。

- [Beauty Qwen SID + GRID decoder-only](Baseline%20Results/Beauty%20GRID%20Decoder%20Only/README.md) · 正式训练、三种 shuffle 测试和复现材料。

- [Qwen SID + GRID 历史顺序鲁棒性](Baseline%20Results/GRID%20SID%20Order/README.md) · Beauty 与 Instruments 的单向 encoder、decoder-only 四组正式结果与后缀 shuffle 复现入口。

- [GRID seed 42 Shuffle 补评（14/14）](Baseline%20Results/GRID%20SID%20Order/Seed%2042%20Shuffle%20Supplement/README.md) · 六个模型的正式结果、配置和复现记录。
