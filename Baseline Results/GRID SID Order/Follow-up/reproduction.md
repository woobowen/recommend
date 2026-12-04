# 资产与复现

依赖见 [发布时环境](environment.txt)。正式运行在 ECNU 的 RTX 2080 Ti 上使用 Python 3.10、PyTorch 2.6.0+cu124、Transformers 4.47.0 和 Lightning 2.5.0。环境记录采集自现有 GRID 解释器。

## 输入与权重

- 新增四次训练的最佳 checkpoint 在 [资产清单](assets.json)。较早四次后缀评估共享 [原实验权重](../assets.json)。原始作业路径和 SHA-256 均保存在对应 `stage_result.json`。
- Beauty 输入沿用上级 [复现说明](../reproduction.md)。Instruments 沿用已下载和核验的 [原始资产 Release](https://github.com/woobowen/recommend/releases/tag/instruments-grid-baseline-20261125)，SID 与三份 TFRecord 的 SHA-256 见正式 `inputs.json`。内部商品 ID 对应原基线 ASIN 映射和 SID 列轴。
- Toys 输入可从本分支的 [Toys TFRecord](../../../GRID%20baseline/original_assets/data/amazon_data/toys) 和 [Toys 固定 SID](../../../GRID%20baseline/experiments/toys_rkmeans_qwen_20261010_093036/semantic_ids.pt) 通过 Git LFS 获取。SID SHA-256 和 480 个 TFRecord（含 24 个 items 分片）记录在 [Toys 输入清单](followup/toys-causal-seed42/formal_v1/run/inputs.json)。使用对应路径的 LFS 内容，通过 SHA-256 匹配后装配到本地 GRID 项目根。Toys 使用原 GRID 内部编号作为 SID 列索引。最初的独立 ASIN 对照原件有历史缺口，固定输入复现使用已对齐的 TFRecord 与 SID。
- 四码 SID 为四层乘商品数，码值范围 0–255，padding 为 −1。每个架构在嵌入时按原层级偏移查表，第四位沿用基线消歧码。输入资产语义和上游环境另见 [GRID baseline](../../../GRID%20baseline/README.md) 和 [Instruments 基线](../../Instruments%20GRID%20Qwen/reproduction.md)。

## 复现起点

**保存结果复算。** 在本目录运行 `python -X utf8 summarize.py > metrics.md`，读取原始测试和阶段结果，核对 checkpoint 与用户数后输出 28 行。此复算已执行。

**最佳 checkpoint 重评。** 较早的两类后缀评估沿用 [原材料](../reproduction.md) 的权重和路径装配方法。用 `prior_suffix/runtime_v2/eval_suffix.py --project "$PROJECT" --run-key causal-beauty --gpu "$GPU" --output "$OUT" --archived-formal ../causal-beauty/formal/run --archived-runtime ../causal-beauty/runtime --checkpoint "$WEIGHT"` 可对归档的 Beauty 单向组运行两种后缀模式，其余三组按该 run key 切换相应目录。四组新增训练的固定首位入口以原正式作业与固定快照做身份检查。在原 ECNU 环境，运行 `python followup/keep1_runtime_v1/eval_keep1.py --project "$PROJECT" --formal-job "$JOB"/formal_v1 --gpu "$GPU" --output "$OUT"`。在其他环境，把正式权重装配到独立的作业副本，先核验 `run/source_manifest.json` 与权重清单，再将配置、输入路径与状态记录的 argv 适配到实际快照和项目根。评测只写新的输出目录。原作业及可读源码保留历史路径和 SHA-256 供核对。部署到其他环境的路径适配需单独验收。

**从头运行新增实验。** 使用对应冻结 runtime 中的 `train_eval.py`。Instruments 两组和 Toys 单向 encoder 用 `runtime_v2`，Toys decoder-only 用 `runtime_v3`。在 ECNU 或同路径的已装配 GRID 项目下执行：

```sh
python "$RUNTIME/train_eval.py" --project "$PROJECT" --dataset toys --architecture causal --seed 42 --gpu "$GPU" --output "$PREFLIGHT" --preflight
python "$RUNTIME/train_eval.py" --project "$PROJECT" --dataset toys --architecture causal --seed 42 --gpu "$GPU" --output "$FORMAL" --checked-preflight "$PREFLIGHT"
```

路径均为可写的新目录，训练阶段保留原配置验证间隔和早停机制。重建到不同路径时，在独立 runtime 副本内改 `reference` 的输入和配置路径，保存改动及更新后的 runtime manifest。将正式输出写入 `$JOB/formal_v1/run` 时，可通过同目录 `launch.py` 留下后缀入口所需的 `status.json`。回读验证范围为原正式训练、已保存预跑、完整配置与快照，发布阶段执行 CPU 校验。

**重建上游。** 沿用所链接的 Qwen 文本向量、量化器及 SID 生成材料，恢复约定的数据轴和模型版本。原始上游权重和映射的历史限制见各基线说明。此发布使用固定上游资产。
