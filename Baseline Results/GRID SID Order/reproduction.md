# 复现与资产

需要 Linux、兼容 CUDA 的 GPU 和 [依赖版本](environment.txt)。实际运行使用 RTX 2080 Ti、Python 3.10、PyTorch 2.6.0+cu124、Lightning 2.5.0、Transformers 4.47.0。所有路径示例中的 `PROJECT`、`OUT` 需填不同的绝对目录。在本实验目录执行。

## 输入与权重

- Beauty 输入在本分支的 `GRID baseline/original_assets/data/amazon_data/beauty` 和 `GRID baseline/experiments/beauty_rkmeans_qwen_20261010_012253/semantic_ids.pt`。运行 `git lfs pull --include="GRID baseline/original_assets/data/amazon_data/beauty/**,GRID baseline/experiments/beauty_rkmeans_qwen_20261010_012253/semantic_ids.pt"` 后以 `GRID baseline` 作为项目根。输入清单保留 549 个原交互分片和 SID 的哈希。
- Instruments 输入来自 [固定基线资产](../Instruments%20GRID%20Qwen/reproduction.md)。按该目录说明下载并验证后，将解压的 `run/data` 放在 `$PROJECT/experiments/instruments_grid_qwen_20261125_005542/data`，将 `upstream/semantic_ids.pt` 放入 `$PROJECT/codex/instrument_semantic_hierarchy_20261115/runs/20261115_104723/upstream/semantic_ids.pt`。原资产中的 ASIN 映射对应同一 10,611 列商品轴，评测分母为 27,530 用户。
- 四个最佳权重在 [权重清单](assets.json)，均记录实际服务器路径、字节数与 SHA-256。Beauty decoder-only 复用已发布的同一字节。三项新增权重从本次 GitHub Release 下载。
- 原始 `formal/run/inputs.json` 是实际读入文件身份。三个新增运行的 `runtime` 目录按正式 `source_manifest.json` 逐文件收录。发布基点为 `c5d5c37662a1bfcc0eb58de39447ca7df3dac89c`，服务器运行代码单独以原始清单标识。

## 四种复现起点

1. **保存输出复算**。运行 `python summarize.py`。核验 12 份单次正式 JSON 与同一作业 stage 中的原始精度数值一致，按同一模型的 unshuffle 复算相对变化。本次已执行。
2. **固定 checkpoint 重评**。下例用于三组本次新增归档。Beauty decoder-only 可用 [原重评入口](../Beauty%20GRID%20Decoder%20Only/reproduction.md)，或对它传入 `../Beauty GRID Decoder Only/formal_v1/run` 和 `../Beauty GRID Decoder Only/runtime_v3`。评测入口在加载前检查权重、代码、SID 和分片。用于新增后缀模式时省略 `--original-three`。

   ```sh
   python eval_suffix.py --run-key causal-beauty --project "$PROJECT" --gpu 0 \
     --archived-formal causal-beauty/formal/run --archived-runtime causal-beauty/runtime \
     --checkpoint /new/assets/causal-beauty-step010900.ckpt --output "$OUT" --original-three
   ```

3. **重训下游**。使用 `python retrain.py preflight --archive causal-beauty --project "$PROJECT" --gpu 0 --output /new/preflight`。随后改用 `fit` 和新的 `--output`，加上 `--checked-preflight /new/preflight`。适配复制运行代码并替换模板中的项目路径，另存输出。Instruments 单向入口在完成本模型测试后还会复评历史双向权重。若复现这一额外步骤，将 Instruments 原基线资产中的 step 6100 权重和 [原始阶段结果](../Instruments%20GRID%20Qwen/run/formal/stage_result.json) 放回项目根下 `experiments/instruments_grid_qwen_20261125_005542/formal` 的对应路径，阶段结果中的 checkpoint 路径需指向本地复现文件。发布使用原先已通过的预跑与正式结果，移植命令仍需 CUDA 环境验证。
4. **重建上游**。Beauty 使用 [GRID baseline](../../GRID%20baseline/README.md) 的数据转换、文本编码、向量与量化器入口。Instruments 使用 [Instruments 基线](../Instruments%20GRID%20Qwen/reproduction.md) 的 Amazon 数据、ASIN 映射、Qwen 向量、量化器和固定 SID。Instruments 历史材料保留模型配置和编码记录，完整原始权重分片的 HF revision 证明有缺口。本轮复用固定资产。

当前归档的外置载荷回读范围见发布回执。正式结果按主要指标完整保存，逐用户候选和逐候选排序轨迹是历史缺口。
