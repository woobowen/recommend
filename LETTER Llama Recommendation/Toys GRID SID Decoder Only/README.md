# Toys LETTER decoder-only

维护人 Jingchen Yin（Justin-hub-coder）。两组共用 Toys GRID SID 与划分，比较因果注意力与历史 SID 区域双向注意力。训练 seed 42、LLaMA-7B 加 LoRA、有效 batch 64，分别按验证 loss 选择第 5,126 步 adapter。FP16 双卡推理使用 Beam20 和 KV cache。四种 Shuffle V2 在可见历史商品内重排 SID token，允许恒等排列。

- [冻结源码](source-v1) · [正式源码清单](attempt-v1/formal_source.json) · [输入、映射和划分](attempt-v1/data/Toys/provenance.json)
- [因果配置](attempt-v1/causal/training/config.json) · [双向配置](attempt-v1/bidirectional/training/config.json) · [权重](checkpoint_identity.json)
- [预跑结果](attempt-v1/preflight_pass.json) · [运行事件](attempt-v1/events.jsonl) · [校验状态](verification-v1/status.json) · [全量指标](verification-v1/metrics.csv)

将保存候选解压到 attempt-v1，执行 python verification-v1/verify_results.py attempt-v1 可复算六项指标并核对两个模型的逐用户输入。固定 checkpoint 重评使用 source-v1/evaluate.py，训练使用 train.py，原参数见各模型 training 和 testing 中的 worker.json。输入重建按 provenance 取得 GRID Toys SID 和三份原划分，再调用 prepare.py。基础模型及依赖见训练资产记录。历史正式校验覆盖两个模型、五个条件及每条件 19,412 名用户。

## 共用输入与源码

两组直接共用本目录的 [转换后 Toys 输入](attempt-v1/data/Toys)。原始 SID 的 SHA-256 为 `c6d516be6b65708137e8eea078736b24f88fd50b45c132ac376947dd71c132ed`，原服务器资产路径见 [GRID Toys SID 历史交付回执](https://github.com/woobowen/recommend/blob/bbc235f1ab8ea4a1d95f9d79aec4feb5cc586ce4/manifests/grid-shuffle-20261017/results-audit/raw-sid-for-audit/toys-c6d516be6b657081.pt.receipt.json)。仓库同名 baseline 文件的 SHA-256 为 `f0a71ecfa48ec2817758ea3adbdd82561029739efce1a5070d07c7329562dd0e`，重建时须按回执取得原始字节。共用的硬件适配和响应 collator 也可在 [原运行的冻结执行器](https://github.com/woobowen/recommend/tree/74911e3ce668e265a8c3e7bc9a3929ae9247f11a/LETTER%20Llama%20Recommendation/observations/letter_lc_rec_formal_20261121_123952/runner) 找到。

## 原始载荷

- [toys-causal.part00](https://github.com/woobowen/recommend/releases/download/letter-toys-and-instruments-20261208/toys-causal.part00)
- [toys-causal.part01](https://github.com/woobowen/recommend/releases/download/letter-toys-and-instruments-20261208/toys-causal.part01)
- [toys-causal.part02](https://github.com/woobowen/recommend/releases/download/letter-toys-and-instruments-20261208/toys-causal.part02)
- [toys-causal.part03](https://github.com/woobowen/recommend/releases/download/letter-toys-and-instruments-20261208/toys-causal.part03)
- [toys-bidirectional.part00](https://github.com/woobowen/recommend/releases/download/letter-toys-and-instruments-20261208/toys-bidirectional.part00)
- [toys-bidirectional.part01](https://github.com/woobowen/recommend/releases/download/letter-toys-and-instruments-20261208/toys-bidirectional.part01)
- [toys-bidirectional.part02](https://github.com/woobowen/recommend/releases/download/letter-toys-and-instruments-20261208/toys-bidirectional.part02)
- [toys-bidirectional.part03](https://github.com/woobowen/recommend/releases/download/letter-toys-and-instruments-20261208/toys-bidirectional.part03)
- [toys-saved-predictions.zip](https://github.com/woobowen/recommend/releases/download/letter-toys-and-instruments-20261208/toys-saved-predictions.zip)

下载后按 [资产清单](assets.json) 核对大小和 SHA-256。权重分片按 checkpoint 清单的顺序作二进制连接，再核对完整权重的 SHA-256。
