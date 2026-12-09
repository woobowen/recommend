# Beauty GRID-E 同 seed 基线对照

原 B0 是 Beauty 普通 GRID encoder–decoder 的 seed 42、best step 6500，终步 7500。B0 checkpoint SHA-256 为 `177e56c9cb45cf7cbd6afa98ad3db7c64a99ac9505cd002fad4d68a57879478c`。五条件均使用这个 checkpoint。测试 Shuffle seed 为 2026，每条件 22,363 个用户。E 的资产记录与 B0 的 549 个输入文件哈希相同，G1 补评所列 175 个测试分片也逐个匹配。Beauty SID 资产的 SHA-256 为 `d41adcfb22a9a47d5e0424c068f4c74f33cc9fdbaf5db08540fbfa0e3d720e18`，12,101 个商品的完整四位 SID 均唯一。

- Normal、S3a、S4 取原有正式全量评估，核对各条件 JSON 与同次 `stage_result.json` 一致。旧归档可复用这三项的原生汇总，候选和注意力仅保存了固定样本。此处保留原始的全测试汇总，并避免对其声称全用户候选复算。[原历史运行](https://github.com/woobowen/recommend/tree/a614d9f13871a90c7f4629bf1bf1f7cecfecdee2/5seed%20Results/delivery/runtime_records/beauty/shuffle/seed_42)
- S2、S3b 取正式补评 `formal-7fed8e2647cc-r0/G1`，部署源码 `7fed8e2647cc9a97e3df6b86593f28c60f9975b0`，回读发布提交 `86642e8f976b09d695827e0092b3229390232593`。下载的两个原始 gzip 文件经过其服务器 SHA-256 回执和解压内容指纹校验。两项各 22,363 条均与 E 保存的用户、目标商品/SID、有效历史 SID、mask 和 Shuffle 排列逐行对齐，并按 SHA-256 key 独立复验后缀排列。原候选四项检索指标的最大复算误差为 `2.84e-9`。两条件均有 223,630 个候选槽，分别有 90 和 82 个目录外候选，均无重复候选槽和同分行。[全量补评原件与复算](https://github.com/woobowen/recommend/tree/86642e8f976b09d695827e0092b3229390232593/Baseline%20Results/GRID%20SID%20Order/Seed%2042%20Shuffle%20Supplement/formal-r0/G1)

## 指标解释

`comparison.json` 的本次数值使用历史 native 汇总和 E 的正式汇总。Recall@K 以与目标四码完全匹配的 beam 槽作为相关，单用户分母为相关槽数与 K 的较小值，至少为 1。NDCG@K 使用相同相关定义和原生 top-k 顺序。两项最终都以 22,363 个测试用户为分母。test loss 由保存的原生评价汇总提供，候选记录中的概率乘积不足以复算 teacher-forcing loss。两批历史输出和 E 使用相同输入、测试 batch 设定、Beam10 和与条件对应的 Shuffle 规则，G1 补评和 E 在不同 GPU 上执行。

扰动绝对下降为 `Normal − Shuffle`，相对下降为 `(Normal − Shuffle) / Normal`，B0 和 E 分别使用自己的 Normal 作为分母。表中正的 E−B0 代表绝对指标上升。对应的逐条件全精度值见 `comparison.json`。

Normal 的 Recall@5 和 NDCG@5 分别下降约 0.000671 和 0.000074，Recall@10 和 NDCG@10 分别上升约 0.000850 和 0.000437。四种扰动的 Recall@5、NDCG@5 相对下降均缩小，Recall@10 相对下降均扩大，NDCG@10 只有 S2 的相对下降缩小。S2 的 Recall@5 绝对值同时下降。结果说明本 seed 的候选前列与前十排序出现方向不同的变化。历史 B0 未用 IPA 候选损失训练，原件不能提供与 E 相同口径的训练奖励历史。

## 本地复算入口

```bash
python3 -B baseline/compare_grid_b0.py --grid-output actual/output/grid
```

入口需要 Python 3.11+，只读已保存记录，使用标准库。历史资产文件 `semantic_ids.pt` 来自 new-server 上 E 使用的已绑定资产，脚本按已核实的 int64 存储布局读取，跳过 pickle 执行。S2 和 S3b 两份同字节的 B0 绑定合并成 `original/supplement/G1.binding.json`，哈希仍逐项对应源服务器回执。两个补评 gzip 保留原始字节，候选分数用原记录的 FP32 little-endian 十六进制精度。
