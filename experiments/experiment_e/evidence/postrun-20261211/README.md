# E-LLaMA 正式结果与技术验收

`e-formal-20261208-01` 正式计算完成，原 runner 和 LLaMA 路线退出码均为 0。原 runner 12 月 8 日 16:34:02.423225 EST 启动，12 月 10 日 13:04:12.280605 EST 结束，对应 12 月 9 日 05:34:02.423225 至 12 月 11 日 02:04:12.280605 北京时间。LLaMA 训练首个阶段始于 12 月 8 日 16:34:02.821918 EST，路线终态写于 12 月 10 日 13:04:09.930985 EST。原 runner 清收回执确认任务进程退出，GPU1 的 canonical UUID lease 已由 IPA dispatcher 接管。

实际执行 commit 为 `7fee441bcebc86be64caefa5a2699420b30611c7`。正式阶段 argv 指向运行前冻结的服务器 snapshot，共 37 个 E-LLaMA 相关源码、配置及说明的字节与原提交、实际 request 一致。runner、阶段和部署原路径见 [版本对应](derived/snapshot-readback.json)。

## 正式结果

| 条件 | 用户 | SID Hit@5 | SID Hit@10 | SID NDCG@5 | SID NDCG@10 |
|---|---:|---:|---:|---:|---:|
| Normal | 24,772 | 0.08973841433876958 | 0.11173906022929113 | 0.07753196432350903 | 0.08459645538952544 |
| S2 | 24,772 | 0.08860810592604554 | 0.10838850314871629 | 0.073124193293837 | 0.07948478467291532 |
| S3a | 24,772 | 0.07334894235427095 | 0.09256418537057969 | 0.058467122432916185 | 0.06465058122501822 |
| S3b | 24,772 | 0.0810996286129501 | 0.10209107056353948 | 0.06353243843304203 | 0.07029282870630545 |
| S4 | 24,772 | 0.06515420636202164 | 0.0829969320200226 | 0.050319778829317194 | 0.05606358460617098 |

- [完整测试表](derived/llama-test.csv)、[匹配 B0 对照表](derived/llama-b0-side-by-side.csv) 与 [全量复算](derived/llama-recomputation.json) 保留全部 16 项正式指标、分母、精确 SID Hit 计数、异常、耗时、逐用户原件 SHA-256。
- Hit/NDCG/MRR 按完整 SID 排名计分。ItemHit 与 ItemNDCG 按碰撞组展开并对目标组分配 credit。五条件均为同一 step 64、BF16 eager、prompt 0、20 beam／20 return、max 20 条可见历史和未过滤候选。无效整 SID 按原生口径保留，五条件均无重复 SID 候选。
- 逐用户比对原始 LETTER Instruments 24,772 个测试用户最后一次交互、完整 SID、顺序、位置支持、EOS、候选解码、稳定排序、relevance 和异常。四个 V2 条件只重排可见历史项的指定槽位，seed 42 并允许恒等置换。独立复原每个历史项的 SHA-256 拒绝采样过程、完整输入以及原始 JSONL 哈希均与冻结执行一致。
- 原 LETTER Instruments A0 B0 是 seed 42 best 8240，adapter SHA-256 `f4651c5c6e6ed841cd3384c0c8ebfab30880e94597e515ffa21916b876001ed5`。本轮全量比对 E 和历史 B0 的测试用户、目标 item、SID、输入 token 和 mask。原始 B0 正式结果均按原精度保留，Normal 与四个 V2 条件有各自的执行身份。 [固定 B0 正式验收](https://github.com/woobowen/recommend/tree/47eb914f3e03cb727cb8d88a3a648faaa5eb7254/lc_rec/shuffle/results/v2-a0-instruments/final-20261121)

## 训练、恢复及选模

六段各 64 步，累计 384 次 optimizer update、1,536 个不同训练窗口、30,720 个训练候选。AdamW、LR `1e-5`、24 步 warmup、batch 4、每组 20、chunk 5、梯度裁剪 1、NTP 系数 0.1、KL 系数 0.04、clip 0.2 与预审正式配置及生效回执一致。参数从原版 A0 best 8240 初始化，Int8 冻结基座、BF16 计算、FP32 训练 LoRA、embedding、lm_head。逐步日志中的总损失等于 actor + 0.04 × KL + 0.1 × gold NTP。

训练 exact SID 命中 641/30,720。1,536 个组中 143 组 mixed、1,393 组全零、0 组全一。125 步含至少一个 mixed 组。累计 1,597 个无效候选、1,498 个重复候选。原程序保存每步两个候选诊断槽，覆盖 768 组、15,360 个候选，其中候选碰撞 115 次、碰撞目标 7 组。完整训练窗口的碰撞计数缺少原始候选依据。

六次 Normal 验证均为相同冻结 512 人。按训练步 64、128、192、256、320、384，SID Hit@5 命中数依次为 57、56、55、53、51、54。最大值 step 64，Hit@5 0.111328125。冻结选模代码同分保留最早。best 的 SHA-256 为 `8fbd594d6654bdc89975fd57afd51c948a049a790b7bb86cf7cba72478c711f6`，last 384 为 `b62dc442698e677237de21ae13c4da4e36dc9f7e2f2df96d1f854d6e70430749`。两份原件都已独立计算完整 SHA-256。

13 个阶段各启动及退出一次。五次段间恢复均为原定流程，消费游标、seed 42 排程、checkpoint 与 LR 连续。正式模式执行 restore，额外 tensor/RNG 位级比较属于原 joint-check，保留 `tensor_and_all_rng_exact_readback=false` 的正式回执含义。已检日志未发现 OOM、异常退出或补跑。训练、六次验证、五条件测试的阶段耗时分别为 79,847.48856173363、2,665.5636806450784、77,522.51399757154 秒。

逐步指标见 [训练表](derived/llama-training.csv)，六次完整指标见 [验证表](derived/llama-validation.csv)，时间、恢复、排程、轮次 checkpoint、候选和损失回执见 [训练验收](derived/llama-training-audit.json)。

## 审核与复算范围

[非作者复核](review/e-review.md) · [B0 原始运行身份与对照](baseline/README.md)

内部技术验收通过，独立核验直接读取服务器原始预测文件。网页 GPT 二次审核待进行。完整 ZIP 中 `predictions/letter.jsonl.gz` 无损共享每行重复的 decoded prompt 前缀，保留全部 token、候选、分数、字段和记录顺序。离线运行 `python3 -B e/tools/recompute_predictions.py` 可逐行还原原始 JSONL 字节并复算测试与验证，`python3 -B e/tools/audit_training.py` 核对训练及分段。模型前向、训练和正式评价在本轮均无新增。大模型与 checkpoint 的现存位置见回执。
