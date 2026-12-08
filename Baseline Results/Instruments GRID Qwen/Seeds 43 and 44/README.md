# Instruments GRID Qwen 基线复跑

维护人 Jingchen Yin（Justin-hub-coder）。下游 GRID encoder-decoder 分别从头训练 seed 43 和 44，复用 seed 42 基线的 Qwen → RQ-KMeans SID 与划分。各组原序正式测试覆盖 27,530 用户。

- [Seed 43](run/seed_43/result.json) · [Seed 44](run/seed_44/result.json) · [选中权重](checkpoint_identity.json)
- [预检](run/prelaunch_verification.json) · [冻结源码](run/source) · [执行器](run/runner/launch_seeds.py)
- [Seed 43 配置](run/seed_43/formal/.hydra/config.yaml) · [Seed 44 配置](run/seed_44/formal/.hydra/config.yaml)

用上级 [资产清单](../assets.json) 与 [复现说明](../reproduction.md) 装配上游和数据，再按每组 input_provenance.json 核配 SID、映射和划分。实际 argv 见各组 formal/command.json。重评用本页 Release checkpoint。历史证据保存正式汇总指标、训练日志和退出状态，本次核对正式结果与原权重内容身份。

## 共用基线资产

两个 seed 共用 [原 Instruments GRID 基线资产](https://github.com/woobowen/recommend/releases/tag/instruments-grid-baseline-20261125) 中的 `instruments-grid-original-assets.zip`。包内 `upstream/semantic_ids.pt` 的 SHA-256 与本次输入记录一致。两组各自的权重见本页。

## 原始载荷

- [instruments-grid-seed43.ckpt](https://github.com/woobowen/recommend/releases/download/instruments-grid-seeds43-44-20261208/instruments-grid-seed43.ckpt)
- [instruments-grid-seed44.ckpt](https://github.com/woobowen/recommend/releases/download/instruments-grid-seeds43-44-20261208/instruments-grid-seed44.ckpt)

下载后按 [资产清单](assets.json) 核对大小和 SHA-256。权重分片按 checkpoint 清单的顺序作二进制连接，再核对完整权重的 SHA-256。
