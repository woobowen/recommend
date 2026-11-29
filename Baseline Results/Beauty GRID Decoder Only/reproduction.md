# 复现与资产

## 固定输入

在本分支检出后，按需下载原 GRID Beauty 的 LFS 输入。实际使用的是 [Beauty 固定 SID](../../GRID%20baseline/experiments/beauty_rkmeans_qwen_20261010_012253/semantic_ids.pt) 与 [Beauty 交互分片](../../GRID%20baseline/original_assets/data/amazon_data/beauty)。[输入清单](formal_v1/run/inputs.json) 记录 SID 和 549 个分片的实际 SHA-256。冻结上游的向量与量化器身份见 [基线输入清单](runtime_v3/baseline_inputs.json)，上游重建流程见 [GRID baseline](../../GRID%20baseline/README.md)。商品轴沿原 GRID 内部编号，SID tensor 为四层乘商品数，预处理按商品编号取列，码值范围为 0–255，padding 为 −1。第四码沿用 Qwen GRID 基线的消歧码。下游训练直接读 SID 和三个交互切分。

```sh
git lfs pull --include="GRID baseline/original_assets/data/amazon_data/beauty/**,GRID baseline/experiments/beauty_rkmeans_qwen_20261010_012253/semantic_ids.pt"
```

[最佳 checkpoint](https://github.com/woobowen/recommend/releases/download/grid-decoder-only-beauty-20261128/checkpoint_epoch.000_step.005900.ckpt) 为 149,841,246 bytes，SHA-256 为 `3111257f1a36ebaba788751199954260d41c0af2c64ad71e48d65046ace49d9d`。含 Lightning 权重及训练状态，来源为正式服务器作业。历史路径见 [状态记录](formal_v1/status.json)。

在本实验目录执行以下命令，将 Release 文件恢复为原 checkpoint 文件名。重评入口会检查 SHA-256。

    mkdir -p formal_v1/run/checkpoints
    curl -fL https://github.com/woobowen/recommend/releases/download/grid-decoder-only-beauty-20261128/checkpoint_epoch.000_step.005900.ckpt -o formal_v1/run/checkpoints/checkpoint_epoch=000_step=005900.ckpt

## 四种复现起点

| 起点 | 入口与验证范围 |
|---|---|
| 保存输出复算 | 本目录运行 `python runtime_v3/verify_results.py formal_v1`。核对终态、三份测试 JSON、用户数、checkpoint 身份与相对变化。 |
| 固定 checkpoint 重评 | 使用 `python reproduce.py eval --project "/path/to/recommend/GRID baseline" --gpu 0 --output /path/to/new-eval`。装载上述权重，逐模式调用 GRID 的 `trainer.test`。发布阶段核对权重字节和配置记录。 |
| 下游重训 | 使用 `python reproduce.py preflight --project "/path/to/recommend/GRID baseline" --gpu 0 --output /path/to/new-smoke`，成功后执行 `python reproduce.py fit --project "/path/to/recommend/GRID baseline" --gpu 0 --output /path/to/new-fit --checked-preflight /path/to/new-smoke`。复用真实训练入口，保留完整预跑门槛、验证选模和三种测试。 |
| 重建上游 | 依据 GRID baseline 的 Qwen、量化器、数据与资产恢复说明。本实验的起点为固定 SID，发布时沿用此前的上游材料。 |

需要 Linux、Python 3.10 和兼容 CUDA 的 GPU。正式使用 RTX 2080 Ti、PyTorch 2.6.0+cu124、Transformers 4.47.0、Lightning 2.5.0。[环境记录](environment.txt) 为发布时从原解释器读取的已安装版本。复现适配在独立输出位置存放路径修改后的配置和代码，历史路径及原始配置保存在运行记录。
