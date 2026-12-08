# Instruments LETTER LLaMA SeqRec

维护人 Jingchen Yin（Justin-hub-coder）。原运行 letter_lc_rec_formal_20261121_123952 使用 LETTER 官方 SID 和划分、LLaMA-7B 加 LoRA、seed 42、有效 batch 64。按验证 loss 选第 6,180 步 adapter，以 FP16 Beam20 评估原序、前三位扰动和四位扰动，每个条件覆盖 24,772 用户。GRID Plan v1.1 置换使用 seed 2026，完整 SID 命中保留官方 SID 碰撞。

- [冻结源码](runner) · [训练配置](Instruments/training/config.json) · [资产身份](Instruments/training/assets_provenance.json)
- [预跑](Instruments/test_preflight/evaluation_result.json) · [训练事件](Instruments/training/events.jsonl) · [选中权重](checkpoint_identity.json) · [全量指标](Instruments/testing/evaluation_result.json)

预测 ZIP 保存原始分块。重评使用 runner/test_recommendation.py 和 testing 日志记录的设置。重新训练使用 runner/train.py 和冻结配置。按资产清单恢复历史 LETTER 源文件、官方 SID 和基础权重，并映射原服务器路径。补传核验覆盖三个原条件结果与总表、实际 runner 文件和正式权重。

## 共用输入与源码

[LETTER-LC-Rec 上游源码](https://github.com/woobowen/recommend/tree/6ee1896a65af360478b5d7a0b82cd046b2f7d6c3/lc_rec/letter/vendor/LETTER/LETTER-LC-Rec) 与 [Instruments 上游 SID 和交互](https://github.com/woobowen/recommend/tree/6ee1896a65af360478b5d7a0b82cd046b2f7d6c3/lc_rec/letter/vendor/LETTER/data/Instruments) 内共 19 个文件已逐个核对 SHA-256，见 [复用清单](upstream_reuse.json)。本次结果沿用 [原运行的冻结执行器](https://github.com/woobowen/recommend/tree/74911e3ce668e265a8c3e7bc9a3929ae9247f11a/LETTER%20Llama%20Recommendation/observations/letter_lc_rec_formal_20261121_123952/runner) 的执行器，路径与哈希见冻结清单。

## 原始载荷

- [letter-Instruments.part00](https://github.com/woobowen/recommend/releases/download/letter-toys-and-instruments-20261208/letter-Instruments.part00)
- [letter-Instruments.part01](https://github.com/woobowen/recommend/releases/download/letter-toys-and-instruments-20261208/letter-Instruments.part01)
- [letter-Instruments.part02](https://github.com/woobowen/recommend/releases/download/letter-toys-and-instruments-20261208/letter-Instruments.part02)
- [letter-Instruments.part03](https://github.com/woobowen/recommend/releases/download/letter-toys-and-instruments-20261208/letter-Instruments.part03)
- [letter-saved-predictions.zip](https://github.com/woobowen/recommend/releases/download/letter-toys-and-instruments-20261208/letter-saved-predictions.zip)

下载后按 [资产清单](assets.json) 核对大小和 SHA-256。权重分片按 checkpoint 清单的顺序作二进制连接，再核对完整权重的 SHA-256。
