# E-LLaMA 最终技术验收独立复核

复核者 `/root/e_review`。执行日期 2026-12-11 EST。本人未参与 E 正式训练、评价和主审数据投影实现。使用既有 Windows OpenSSH，在 new-server 以单个低优先级 CPU 进程读取原始文件。复核程序 `e-independent-check.py`、全量实测回执 `e-independent-full.json`。本次未写入服务器、启动研究任务或调用模型。

## 执行、选模与 checkpoint

- 原作业 `e-formal-20261208-01` 为 `SUCCEEDED`、退出码 0。启动于 12-08 16:34:02.423225 EST／12-09 05:34:02.423225 北京时间，结束于 12-10 13:04:12.280605 EST／12-11 02:04:12.280605 北京时间。LLaMA 自 12-08 16:34:02.821918 EST 开始训练，12-10 13:04:09.930985 EST 报告 route completed。
- 13 个阶段有一一对应的启动和退出，均为 0。六个 64 步训练段、六次 Normal 验证与一次完整五条件评价。日志未见 OOM、异常退出、重启或缺失阶段。runner 两次确认所有本作业进程清收，三个已知父／worker／评估 PID 均已退出。原 GPU1 canonical UUID 锁于 12-10 13:04:12.257201 EST 由 IPA 原 dispatcher 取得，之后自动补入两个 GRID。
- 六次逐用户验证直接复算 3,072 条记录的全部指标、分母、异常和固定验证轴。第 64、128、192、256、320、384 步的 Normal SID Hit@5 命中数依次是 57、56、55、53、51、54，每次分母 512。按最大值和同分取最早的冻结规则，step 64 是唯一最大值，正式选择为 0.111328125。实际 `selected.json`、阶段选择和 BF16 评价 argv 指向同一 step 64 检查点。
- 直接在服务器读取两份实际 checkpoint 的完整字节并计算 SHA-256。best 是 step 64，3,476,664,703 字节，`8fbd594d6654bdc89975fd57afd51c948a049a790b7bb86cf7cba72478c711f6`。last 是 step 384，3,476,666,303 字节，`b62dc442698e677237de21ae13c4da4e36dc9f7e2f2df96d1f854d6e70430749`。两者均与原 runner 终态、选模和路由回执相符。best 由选模指针引用该训练段的 `last.pt`。
- 384 条 optimizer 更新连续，消耗 1,536 个窗口，每个更新 4 组、每组 20 个候选。有效 AdamW 配置、固定排程 SHA 与五个跨段消费游标、先前 checkpoint、LR 及下一批行号一致。更新日志的 exact SID 命中计数为 641/30,720，143 组 mixed、1,393 组全零、0 组全一，总计 1,597 个无效候选及 1,498 个重复候选。mixed 组承载非零中心化奖励，KL 与 gold NTP 亦进入总损失。训练明细的候选及分组损失各有 768 条，覆盖每步固定两个诊断槽。15,360 个已保存诊断候选中 115 次落入碰撞 SID 组，7 个诊断目标属于碰撞组。该碰撞计数对应诊断范围。
- 正式恢复会载入参数、优化器、候选 RNG、PyTorch CPU/CUDA RNG、Python 和 NumPy RNG。正式阶段的 `tensor_and_all_rng_exact_readback=false` 来自 `joint-check` 独占的额外逐张量相等断言。正式回执支持成功恢复和游标连续性，逐张量／RNG 位级相等的正式复核资料有限。

## 全量评价和 B0 对照

- 从五个原始 `predictions.jsonl` 文件直接流式复算。总 123,860 条条件–用户行、2,477,200 个候选，五个条件均有 24,772 个唯一用户。原始 JSONL SHA-256 与终态及主审无损投影复原结果一致。逐用户核对 Instruments 最后一个交互的 item/SID、可见历史、20 个原生 beam 顺序、有限分数、稳定排序、解码 SID、relevance、16 项指标和异常计数。全部逐值与正式回执相同。Collision-corrected ItemHit/ItemNDCG 按 SID 碰撞组展开后给目标组分配 credit，和 SID Hit/NDCG 的命中口径分别复算。
- 主审对全量保存的输入逐历史项独立复原 V2 置换。复核读取其代码、结果及冻结 V2 源码，并将各条件的 172,929 个历史出现位置、恒等置换数 86,483／28,935／28,935／7,147 与此前匹配 B0 的独立运行终审对齐。测试消费同一 Instruments 用户轴、最多 20 个历史项及 seed 42。活动槽按 0 起始索引为 S2 (2,3)、S3a (0,1,2)、S3b (1,2,3)、S4 (0,1,2,3)，保留恒等置换。
- 同一 LETTER Instruments A0 seed 42 step 8240 的 B0 是匹配对照。E 生效收据和 B0 正式 rank 回执的 index/inter/item、adapter、tokenizer 身份一致。两者使用原 BF16 基座、运行时 FP32 LoRA、BF16 active embedding/head、prompt 0、未筛选的稳定 score 排名及 20/20 beam。B0 Normal 用固定 A0 RUN 的两 rank 预测，其余条件用固定 Shuffle V2 RUN 单 rank。两者共用 CCE 源码，历史 CPU 汇总和 E 内联汇总各自按其保存协议执行。五个 server summary 的 16 项全精度数值均与固定 GitHub 对照 CSV 相同。[历史 B0 结果及终审](https://github.com/woobowen/recommend/tree/47eb914f3e03cb727cb8d88a3a648faaa5eb7254/lc_rec/shuffle/results/v2-a0-instruments/final-20261121)
- 训练段、验证阶段、完整评价的汇总墙钟依次为 79,847.48856173363、2,665.5636806450784、77,522.51399757154 秒。训练段耗时包含启动和保存开销。逐更新日志耗时合计 79,232.72717063408 秒。

**非作者结论 PASS**。范围覆盖 E-LLaMA 正式终态、保存身份、训练预算和分段、冻结选模、全量已有输出至指标、以及 B0 对照口径。网页 GPT 二次审核待进行。
