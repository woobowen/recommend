# G6 · 共同 Instruments 目录 GRID 补评

本目录只为 `grid-letter-rerun-20261125-formal-r0` 的 step 5700 增加 S2、S3b。原 Normal、S3a、S4 保留。独立训练种子为 42，原生评价种子为 2026，GRID-LETTER-SHUFFLE-V2 的独立 Shuffle 种子为 42。

- [正式运行终态与取得路径](https://github.com/woobowen/recommend/blob/db776a06859852d8a4508a48656b551f3cf2ee8a/experiments/letter_instruments_grid_rerun/evidence/formal/grid-letter-rerun-20261125-formal-r0/completion/README.md)
- [实际运行提交](https://github.com/woobowen/recommend/tree/b08c63940f5351dce63dc4cb8a0f9c6f1d8ac86e/experiments/letter_instruments_grid_rerun)
- [完整依赖](https://github.com/woobowen/recommend/tree/b08c63940f5351dce63dc4cb8a0f9c6f1d8ac86e/experiments/letter_instruments_grid_normal)
- [V2 原型的四种活动槽与拒绝取模](https://github.com/woobowen/recommend/blob/029bf12d9746a04d0d108cc4d70a0a3289368f64/lc_rec/shuffle_v2/core.py)

原 checkpoint 为 159,007,726 字节，SHA-256 `64817119df777563fc8ca84f246099c96d35854d7de0620e38932d5221192087`。重新拟合的原 SID 表为 9,922 件，SHA-256 `e1cc4d2b0fddb7a48d9a26f5e99d338965590657ddaa18ec90fa3814806e948e`。原绑定清单 SHA-256 `d3faa51f4335510ba20259070157e4e8789b470bb1d46f26156cd80ea6ab03be`，含 24,772 名用户测试轴和实际三份派生 TFRecord 身份。完整原件可从已核明的用户审核包 `GRID_LETTER_Instruments_FORMAL_RESULTS_REVIEW_20261126_r0.zip` 取得，包 SHA-256 `d1cc2c68d5c8051c89d87fae4a289fadaeeb6f7c041240395326dfedf2362300`，或由原运行保管方提供同字节必要文件。项目公开记录已核明身份；本工作区尚未见该完整包，未经授权未访问其他账户。

`shuffle.py` 保留规范 JSON、绝对用户行、可见历史出现次序、SHA-256 和拒绝取模。S2 以原活动宽度键 2 采样末两位，S3b 和 S3a 使用相同宽度键 3 的相对排列，应用位置分别为 2、3、4 与 1、2、3。验证覆盖 25,700 个合成坐标，全部排列含恒等、原模式与冻结实现一致、相同裸码的层级身份、padding、反序分片及宽度 3/4 的强制拒绝。见 [CPU 验证](cpu-fixtures.json) 和 [冻结源码核对](frozen-source-check.json)。

`evaluate_g6.py` 从原评价路径提取，仅包含 `trainer.test`。强制原 best 步数、字节哈希、完整 state digest、SID、绑定和严格加载。单卡、原始生效配置、Beam10 和原 evaluator；依赖已按固定版本导入。新版保存原候选顺序、原 FP32 分数位模式、原 top-k、用户／目标／置换、输出和原生汇总。保存记录再按已有原生口径和统一口径分别复算。实际生产资产配对、GPU 有界预跑和开关输出的一致性待取得原资产后执行。

用已授权环境和 GPU runner 运行下列有界命令，条件分别以 `Shuffle2`、`Shuffle3b` 执行。每份限定 1–4 批，每批八人。输出目录是独立新路径。

```sh
export GRID_FROZEN_DOWNSTREAM=/abs/letter_instruments_grid_normal
python evaluate_g6.py --condition Shuffle2 --smoke-batches 2 \
  --inputs /abs/common-inputs --sid /abs/original/upstream \
  --bound /abs/original/bound --training /abs/original/training \
  --output /abs/new-run/g6-smoke/s2
```

`--inputs` 指原输入 `Instruments.inter.json`、`user_axis.json`、`item_identity.jsonl` 所在目录。后面三项对应原冻结实验的 run 子目录。正式调用必须显式选择 `--formal` 并沿通过审核的 runner 执行。本阶段仅准备，正式评价尚未启动。

原 RTX 4090 三条件正式时长 333–350 秒，每条件原候选约 48 MB，逐用户指标约 9 MB。该数字仅为历史参照。新主机的调用时限和耗时由绑定原件后的真实预跑判定。原生 FP32 分数在 JSONL 中以原始位模式保存，可随后无损压缩。
