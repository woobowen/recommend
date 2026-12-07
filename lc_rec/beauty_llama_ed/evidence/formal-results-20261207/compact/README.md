# LETTER Beauty LLaMA ED 精简核心审核包

网页二审使用单一精简核心 ZIP。包含五条件全部 ED 候选、实际输入、正式训练和选模证据、四组逐用户指标、配对统计依据、关键源码及审核记录。解压后从 `README.md` 开始，使用 Python 和 NumPy 可直接读取候选并复算。[精简 ZIP 下载](https://github.com/woobowen/recommend/releases/download/letter-beauty-llama-ed-formal-20261204-compact/LETTER_Beauty_LLaMA_ED_formal_results_core_compact_20261207.zip)

本轮仅整理审核材料。用新表示逐字节重建了五份正式预测流、冻结 V2 replay 和 699 个分块的 3,495 份条件流。ED 的 1,789,040 个逐用户指标及 80 个汇总值完全一致。四个模型的全部逐用户值逐位匹配，并验证 5,000 次共享抽样、1,600,000 个 bootstrap 均值和 944 行配对效应。[复包实测回执](repack-audit.json) · [提取与读取](compact_results.py) · [CPU 核验](verify_compact.py)

训练和评价沿用冻结执行提交 `00693c7b793a5f2e6528159efe1617155bc36e50`。原完整归档、正式结果、历史核验和所有原始证据继续保留。归档内 README 列出所需固定历史和执行补充入口。[原正式结果索引](https://github.com/woobowen/recommend/blob/59e5973fff6ab36bf482e8b85eb2f5caec5ea13a/lc_rec/beauty_llama_ed/evidence/formal-results-20261207/INDEX.md)

精简 ZIP 为 **9,911,771 字节**，较完整归档减少 **90.98%**。SHA-256 `e59f7e82a3e0eece397c17d3a09569e0ced9ac049aa3a70bb19859e92e3cf060`。
