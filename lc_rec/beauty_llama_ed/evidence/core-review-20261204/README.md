# LETTER–Beauty–LLaMA ED 核心审核补充索引

本次仅重新整理已有材料；研究执行源码 `d372569b26a377db598d5e6cdc9b57b195e1ca71`，原修复审核发布 `840cae25aa930603e89d30a2793c53e0a74b344d`。当前研究状态仍 PARTIAL（保守预算超原硬限），正式实验未启动，网页二审 PENDING。

本目录提供可直接读取的整理依据，不替代新的核心 ZIP。核心 ZIP 内含完整 README 覆盖表、关键源码与有效配置、原失败与逐层记录、精确数值提取、全部真实候选/逐用户指标、真实7B闭环和既有非作者审核。大权重、optimizer 和中间全词表矩阵不重复随包。

- `original-size-analysis.json`、`original-members.csv`：原包逻辑/实际/压缩占用、去重和逐成员组成；没有把压缩前大小当压缩后占用。
- `curation.json`、`material-origins.json`：核心材料的来源、同内容映射和取舍。
- `numerical-extraction.json`、提取脚本：全部20套beam精确合法token载荷与两例首层Q张量的字段、范围和转换方法；完整数值载荷在核心ZIP，不改精度。
- `core-coverage-check.json`：本轮CPU材料一致性验证，复用原模型/非作者审核，不宣称新模型预跑。
- `archived-assets.json`：未随核心重复交付的载荷身份、原件位置、可取得通道及限制。
- `github-readback.json`：既有固定GitHub关键文件的实际连接器读取和字节对应。

[完整执行源码](https://github.com/woobowen/recommend/tree/d372569b26a377db598d5e6cdc9b57b195e1ca71/lc_rec/beauty_llama_ed)；[原修复报告及全部可读证据](https://github.com/woobowen/recommend/tree/840cae25aa930603e89d30a2793c53e0a74b344d/lc_rec/beauty_llama_ed/evidence/repair-20261204)；[原失败与CPU映射](https://github.com/woobowen/recommend/tree/16309abf4e76ac8949f2e8555072f01a89e4e722/lc_rec/beauty_llama_ed/evidence/results)。

新核心 ZIP 使用独立 Release tag `letter-beauty-llama-ed-core-review-20261204`，最终字节/SHA及实际交付状态以该Release和本轮最终回复为准；本说明不预先认证尚未发生的下载验证。旧大包与服务器原件继续保留，不要求用户上传旧大包。
