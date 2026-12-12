# 2026-12-12 独立复核记录

执行者为本轮非作者代理 `/root/independent`，未撰写受审研究实现及本轮主报告。以下记录区分本次直接阅读、独立 CPU 复算与继承证据。首条命令 `ls -la` 确认规则入口 /home/addaswsw/recommend，实读根部三份 v1.5 规范适用章节。本轮无服务器、GPU、模型或训练操作。文中简写对应 [ED 归档](https://github.com/woobowen/recommend/tree/a614d9f13871a90c7f4629bf1bf1f7cecfecdee2/5seed%20Results/delivery)、[架构与补充归档](https://github.com/woobowen/recommend/tree/86642e8f976b09d695827e0092b3229390232593/Baseline%20Results)、[LLaMA 归档](https://github.com/woobowen/recommend/tree/47eb914f3e03cb727cb8d88a3a648faaa5eb7254/lc_rec)。归档提交说明读取位置，历史执行身份按各自收据判断。

## 独立检查已保存的候选

问题是目录约束确实关闭后是否存在非法候选、旧聚合及 Shuffle 配对能否得到直接验证。独立编写 [check_suffix.py](check_suffix.py)，实测输出见 [suffix.json](suffix.json)。Linux、Python 3.12.3 标准库、CPU，用时 10.136 秒。命令参数见原始 argv，可按以下形式在提取后的证据目录运行。若同一字节只保留一个副本，先按包内映射恢复目录。旧目录导出的 SHA-256 为 `7dd4deea2a237e346ed1052b1e588369bc3940245c6cb5a7c130e71b6ca1571f`，已核实 prior/grid-sid-export.json 与 argv 所用副本相同。对应 export_sid.py 是前次导出程序，本次未加载 .pt 文件。

```sh
python3 -B review/check_suffix.py "do/Baseline Results/GRID SID Order" prior/grid-sid-export.json
```

读取 Seed 42 Shuffle Supplement/formal-r0/G1 与 G3 的 S2 和 S3b 全部 candidates.jsonl.gz、binding.json、preflight.json。文件名 preflight 在这里配合 full_test、用户数和正式目录判断。解压行流哈希逐文件匹配收据，分数按小端 float32 解码，TopK 下标与原分数重排一致。按完整 SID 命中、实际正例槽数归一、无命中计零，全用户重算 Recall 和 NDCG 的 @5、@10。容差沿用原 recompute_grid.py 的绝对 1e−7，覆盖原浮点归约与 Python 双精度累加差异。最大绝对差 3.566427569934305e−9。没有复算 loss 或生成。重复候选和同分均未在这四份文件中观察到。

| 原生 ED | 行 | Top10 中目录外槽 / 总槽 | 涉及行 | 有效历史商品次数 | identity 次数 |
|---|---:|---:|---:|---:|---:|
| Beauty S2 | 22,363 | 90 / 223,630 | 61 | 159,966 | 79,594 |
| Beauty S3b | 22,363 | 82 / 223,630 | 55 | 159,966 | 26,841 |
| 原 Instruments S2 | 27,530 | 141 / 275,300 | 118 | 193,395 | 96,835 |
| 原 Instruments S3b | 27,530 | 141 / 275,300 | 117 | 193,395 | 32,055 |

- 全部 99,786 用户条件行，逐行 target_item 与导出轴同下标 SID 一致，目录四码唯一，历史有效码在目录内，padding 保持原位，四位按整件有效或全空。每域两条件 user_id、target_item、target_sid、history_sid、history_mask 序列摘要相同。没有从原 TFRecord 重新恢复用户历史。
- 逐件独立枚举允许排列，按 2026、域、用户、历史位置和模式重建 SHA-256 选择，核实 identity 包含在内。Follow-up 的 prior_suffix 与 followup 共 16 项正式 test_keep 文件在 loss 和 generate 两次调用后记数，除二后同域同条件直方图一致。Toys 此检查仅覆盖两个因果单元。其他两域也与这里的原生 ED 候选吻合。直方图相同不能代替跨架构逐用户记录，亦不涉及 S3a/S4 的全量逐行配对。
- 454 个目录外槽直接否定「四码输出必然命中商品目录」。原生评价让这些槽占位，不当作有效商品，本轮沿用原定义。不能用这些数字推算约束 beam 的改进幅度，不能外推到缺逐候选记录的单元。

## 三组 GRID 配对

1. 原生 ED 和 token-causal ED。直接比对 Beauty 42 的 .hydra/config.yaml、causal-beauty/formal/run/config.yaml，除标识路径外看到模型入口切换。读 34057c896494feb596c98236916014c02438298d34b91b06727f9c2b7c0beaca 快照中的 protocol.py、sid_order_shuffle_model.py、dataloading.py、iterators.py、collate_functions.py、label_function.py、eval_metrics.py 和架构目录中的 causal_encoder.py、run.py。首块 hook 将未来 key 屏蔽，保留 encoder 双向分桶方式，后续块用首层已叠加屏蔽的偏置。交叉注意力仍能直读所有有效历史，不能把历史内部因果化解释成目标只能读最后一个历史状态。Beauty、Instruments、Toys 的预跑 attention_checks.json 支持实际分层屏蔽和跨注意力。Instruments 的原训练 result.json 与 bidirectional_control 的 Normal 五个数值相同，后者明确 trained_in_this_job=false，应计为同一训练。不同停止步和随机样本流不保证轨迹匹配。
2. 原生 ED 和 causal DO。读 Beauty GRID Decoder Only/runtime_v3/{run.py,decoder_only.py}、formal_v1/run 的配置、模型和结果，及 decoder-instruments、Follow-up 版本。DO 由 4+4 合为 8 层，参数从两栈的 13,128,064（因果 ED model.json）变 12,340,800。差额 787,264 可由四个 cross-attention 的 QKVO 及 norm、额外 final norm 和一份相对偏置解释。两类 ED wrapper 删除原 token embedding，递归 reset_parameters，DO 直接建 T5Stack 再替换模块，不能宣称初始化匹配。层数与初始化是额外选择。历史方向、目标取历史的方式、可见位置距离及模块共享范围均改变，无法推出 Encoder 的纯贡献。
3. token-causal ED 和 causal DO。时间方向对齐依然保留上述模块差异。ED 用 BOS 和前缀，生成首步后换空 EncoderDecoderCache，在展开后的 beam 上重算 BOS 和首码。DO 以 PRED 和前三个码训练，生成时左填充历史并复制 prefill 缓存。两者随后按父 beam 加样本偏移重排。DO 两版正文差异只见未启用 user embedding 的错误文本。Beauty 与 Toys 的 deterministic 为真，原 Instruments 因果 ED 为假，DO 由 runtime/run.py 显式设真，seed43 的 model.json 也显示相同差异。既有 generation_checks.json 仅支持预跑时缓存、变长和目标干预覆盖的样例。
4. 共同限制。训练展开连续窗口，超过 128 时 randint 有放回抽取，再用 membership 选择，重复索引只取一次，长窗裁剪又可能让不同窗口具有相同尾部。collate_fn_train 依赖首字段构造 mask，当前需 sequence_data 先于 user_id。NextKTokenMasking 原地写入 −1 使目标退出历史。预跑有真实变长检查，四份保存候选也支持有效历史长度与 padding 结构。该字段顺序是重放的依赖点，未观察到历史错误的直接证据。TFRecord 行缓冲 shuffle 未显式传 seed，Lightning seed 不能单独证明行序匹配。

## LLaMA 匹配范围

直接读 beauty_history_attention 的 attention.py、inference_attention.py、inputs.py、train.py、evaluate.py、两份 config，LETTER 历史 vendor 的 collator、modeling_letter.py 与 get_prefix_allowed_tokens_fn，以及 Instruments 同主题配置、评价入口和正式收据。核实只给保留的历史 SID 增加跨商品边。提示分隔符没有直接新增边，但后层可以读取已吸收较晚历史的早期 SID。训练限制在回答，shift 后以温度 0.8 计算交叉熵，生成用按位置的允许集及 EOS，不能解释为整件合法 trie。缓存 owner 与 prefix mask 检查不能认证输入 token 内容，与正确使用原生成链的判断分开。

- 直接核阅 Beauty training-result.json 两份和 A′ training-alignment.json、generation-execution.json、metrics.csv。A′ 63682a62 与 B f35a0613 的实际四轮行流摘要分别一致，直接匹配 312 个已记载 micro-batch，B 未存全部 step-zero 张量哈希。均在 8,214 步结束，选 6,160。训练和验证共用 efficient SDPA，独立生成 eager。b-mask-r0/result.json 的 3,160 条新增边、跨商品边、较早 logits 不变及五次重排来自预跑 adapter。不能把预跑覆盖写成每个正式用户的内部验证。Beauty B Hit@20 的 Normal 0.09350 低于 A′ 0.09775，S4 0.09104 高于 A′ 0.05943，稳定性与绝对水平应同时说明。
- 直接核阅 Instruments 正式 events.rank0.jsonl、training-result.json、metrics.csv 及 README。6a80a381 的 B 选 6,180/8,240。历史 A 与 B 的对照报告保留执行差异。当前 Instruments 文件中 causal 配置仅能支持有界对照的定位，不能据配置存在将历史 A 变成正式 efficient SDPA 重训。没有发现需要推翻 Beauty 已确认匹配关系的新证据。

## 原始资料交叉检查

核读 [Transformers 4.47.0 T5Attention](https://github.com/huggingface/transformers/blob/v4.47.0/src/transformers/models/t5/modeling_t5.py#L520-L556) 的直接点积、叠加偏置、float softmax 与 dropout，以及 [T5Stack](https://github.com/huggingface/transformers/blob/v4.47.0/src/transformers/models/t5/modeling_t5.py#L1147-L1153) 的位置偏置传递。核读 [Transformers 4.31.0 LLaMA](https://github.com/huggingface/transformers/blob/v4.31.0/src/transformers/models/llama/modeling_llama.py#L858-L889) 二值 mask 累积位置、缓存末位和父链索引。与本项目包装层结合支持上述逻辑，本轮未执行 CUDA。核读 [T5 §3.2.1–3.2.2](https://arxiv.org/pdf/1910.10683) 的完整前缀和参数量、计算量的不同匹配口径，以及本地 GRID.pdf [原论文 v1](https://arxiv.org/pdf/2507.22224v1) 表 5、6、8。完整前缀不等同 H-only，论文的 ED 优势和对密集历史注意力的解释仍需区分。其约束搜索实验也未证明本项目无目录外候选。

## 成稿预审

在主控组装总览前，实读 GRID.md（e4215f76）、LLAMA.md（1447481f）、SOURCES.md，检查 history.py、trace.py、beauty_sources.py、project_instruments.py、对应输出、grid-assets.csv、grid-values.csv 和初选 MANIFEST.tsv。复核方法为对原始记录逐项比对，并按以下范围在 CPU 直接打开历史档案。未改变受审代码。

- 三组配对、参数拆分、初始化、随机样本覆盖、保留与限用的解释符合原件。核对 21 个唯一训练单元的配置和阶段文件均进入逻辑清单，阶段 SHA-256 相符，按条件清单逐项查 79 行原始结果记录，其中 seed 42 占 43 行。五个原始指标逐项等值，核算与各自 Normal 的差额、差额除以 Normal 均与 CSV 浮点值相同。检查 trace 的退出和指标 CSV 引用可取得。Toys E 只有三评，不能将后续变体的记录移给它。该检查支持文件内一致性，未验证每一份外置 checkpoint 的实时可读性。
- 直接打开旧 Beauty 和 Instruments 两份 Release，分别见 2,044、1,209 个成员。按 beauty_sources.json 的 records 与 instruments_projection.json 的 originals 对照初选清单，各 14 份原件哈希相符。训练终态中版本、step、best、mode 与上文一致。对 Beauty A′、Beauty B 及 Instruments B 的五条件各取原文件第一行，共 15 行、300 个候选，按 row_idx 对照投影中的生成序号位置、前五个 token 和原分数，逐项相等。这里只是独立抽查，完整 JSONL 对应以主控及专题脚本的实际全量检查为据。未扩大为旧基座的重审。
- 原始资料将单栈和双栈的组织差异、可见性、论文效果和本项目指标分别判断。核读原始版本字节后，将本记录中三个 HF 链接从网页抽取的行号校正到真实源文件行号。发现 SOURCES.md 跨目录引用缺少父目录层级，并建议明确答案位置除先前答案外也能读历史和提示。建议补入 Beauty B 汇总生成运行记录，初选版本已有五条件逐项 rank 文件。以上均已反馈主控。所审成稿未给新 GRID 历史双向 DO 设计、实现或运行安排。

成稿预审针对本节列明的版本与逻辑清单。总览、发布和成品压缩包另按最终实查记录判断。

## 总览与补件复核

总览初稿 README.md（7596c054）对照两份 GRID CSV。核准 21 行最佳步和终步、79 个 Recall@5 值及相对自身 Normal 的显示值，空格保留为缺证。独立汇总 2,291 处源码引用和 1,629 个验证点。三组对比方向与所列指标相符，包括 Beauty 原序 Recall@10 的例外。总览区分资产身份、服务器本轮未验证、固定权重重评未执行、单 seed 与因果归因限制。未见超出本轮终点的设计或实验。

发现 grid_audit.json 的 runs 键与 CSV 中 unit 不能直接按原字符串连接。前者将 ed 记为 ED、causal-ed 记为 causal，Toys 两种因果架构及原生 Instruments 两种因果架构的追加组在 seed 数字前保留 seed 前缀。按域、架构、seed 对应后，21 份 CSV 指向的配置原件 SHA-256 全部等于对应 config_sha。建议将此查找方式及 prior/ 下权重仅为身份回执写清。

复核修订后 SOURCES.md（3b962a5f）的 5 个本地链接均可定位，答案 query 对提示和历史的可见性表述已补足。重新按 beauty_sources.json 对照原 Release 和 beauty_extra/，16 份文件逐字节哈希相同。新增 A′、B 的 generation.json 分别以 60e8fa8d、0d019fda 开头。两者原生 eager，均 111,815 次 prefill、447,260 次 cached forward、559,075 次缓存重排，新增历史双向 mask 调用分别 0 和 111,815。按正式 metrics.csv 的 CCE ItemHit@20 重新相减，五列 B−A′ 的百分点与总览一致。这与本记录正文引用的原始 SID Hit@20 口径分开。历史档案本次补件复核未调用模型、网络或 Git。
