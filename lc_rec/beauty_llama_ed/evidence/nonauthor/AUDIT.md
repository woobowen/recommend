# LETTER-Beauty-LLaMA-ED 非作者技术审核

审核者为 `/root/independent_review`。我直接阅读原 Beauty A′、B 源码及正式记录，核对在用 LLaMA 和 beam 的安装源码，独立执行下面的 CPU fixtures，并直接读取本轮服务器原始 GPU 记录。实验实现、训练、预测和评价脚本由其他代理编写与运行。

## 模型与接口

- 固定基座为 `4782ad278652c7c71b72204d462d6d01eaaf7549`。从 `new-server` 的实际解释器 `/data/bwwu/envs/letter-20261110/bin/python` 定位 Transformers 4.31、PEFT 0.5.0、bitsandbytes 0.45.5 和 PyTorch 2.6.0。LLaMA 的 decoder layer 提供 self-attention 和 MLP，在本版本没有 encoder memory 接口。原权重为 32 层、hidden 4096、32 heads，未绑定输入 embedding 和输出头。B 添加拼接序列内的历史 SID 互见边，A′ 使用 causal self-attention。两条历史路径都不单独建立 encoder memory。
- 本轮 `model.py` 的 encoding 和 decoding 都遍历同一组 32 个 LLaMA 层。encode 独立接收任务文本与可见历史，在各层给所有有效 source 位置同一组有效 keys，并按有效位置应用 RoPE。padding 不可作 key，最后从 memory 清零。decoder 接收 BOS 和右移的 SID 目标前缀，因果 self-attention 之后由第 8、16、24、32 层出口上的四个 cross adapter 从整段 encoder memory 取值。每个新模块 8 头、总宽 512，独立 Q/K/V/O 与 RMSNorm。训练时保留从 cross 到 encoder 的梯度，推理 projection 等缓存只在同一 source 的 beam 间复用。共享模块总由当前调用显式传入 mask 与位置，没有按调用切换 PEFT adapter 或全局遮罩。独立结构测试在低维模型把 cross 出投影打开，以便观测实际映射。
- `data.py:pack` 直接由原 collator 的原 token 和监督 mask 得到 source、五位 label 及同位 logits 所用的 BOS+四位前缀，EOS 只作为最终监督标签。原 `modeling_letter.py` 的公式为词表 logits 除 0.8 后交叉熵。新实现保留该温度与词表分母，并直接按 decoder 位置比较标签。配置沿用 seed42、原输入 instruction、20 物品上限、17 个模板和历史验证权重。我读过实际 SeqRec 预处理、17 个模板和原回执缺陷。旧 `checkpoint_receipt.write_receipt` 对 44,726 有默认值和硬比较，本轮实现从当次 validation loop 生成行数、批数、分母等。资产全量语义仍以另一个审核代理实际独立 replay 的输出为依据。
- 从推荐文献原文直接核对 TIGER §3.2、GRID §4.2、OneRec v4 §2.2.2 和 §2.3、TokenMinds v2 §3.1 与实现设置。它们支持从历史编码到逐位 SID 预测的做法。TokenMinds 实验采用有 CPT 的 Gemini 适配和不同任务，GRID 的参数规模与 checkpoint 指标不同。四个稀疏 cross 插入点、LLaMA 层复用、embedding/LoRA 共享及初始化组合属于本项目工程选择。保留 RoPE 时测试顺序敏感性仍有意义。方法文档给出其余论文和作者代码原始入口。

## 独立 CPU 试验

在 `new-server` 的上述解释器中隐藏 CUDA，代码运行目录为快照 `2427d13985a4af1836b722e35096e4e62c65e776`。两个脚本从工作区经 SSH 标准输入执行，未保存新远端源码，也未启动 GPU。可在具备原依赖和固定历史资产的快照根目录复现。

```bash
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 /data/bwwu/envs/letter-20261110/bin/python - < lc_rec/beauty_llama_ed/evidence/nonauthor/cpu_model_oracles.py
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 /data/bwwu/envs/letter-20261110/bin/python - < lc_rec/beauty_llama_ed/evidence/nonauthor/metric_oracle.py
```

- [结构与 beam 代码](cpu_model_oracles.py) · [原始输出](cpu_model_oracles.stdout)。后部合法 source token 的变化传到首 token encoder memory，最大差 1.8236692，并通过 cross 改变相同用户 logits 0.187969714，另一用户完全相同。未来目标变化时早期 logits 相同。改变 padding 区内容不改变 logits。混长批和单条不加 pad 路径在 FP32 容差 (10^{-6}) 内一致。显式逐位置 cache 与全 target 路径最大差 (1.192092896 	imes 10^{-7})。交叉熵为 3.964372635，与逐标签 FP64 的 log-softmax/gather 复算在 (10^{-6}) 内一致。包含合成 dropout 的 checkpoint 开关在相同 RNG 下使 40 个梯度张量和 loss 完全一致。
- 独立 native beam fixture 驱动真实低维 LLaMA ED 的同一 logits，直接调用在用 Transformers 4.31 的 beam search。用两条混长 source、每条 20 beam，全部 40 个有序候选和序列分数一致，最大差 0。实际旧求分含 EOS logprob，除以 EOS 前 hypothesis 长度。在本轮为 `BOS+4 SID` 的固定长度 5。位约束施加在全词表 log-softmax 之后，EOS 允许槽不影响其归一化分母。beam parent id 的用户维度在每次选择检查，decoder K/V 按 parent 重新 gather，source/cross K/V 在同一用户各 beam 具有相同副本。
- [指标代码](metric_oracle.py) · [原始输出](metric_oracle.stdout)。用 1,000 组各 20 个候选覆盖目录外、SID 重复和碰撞组，从服务器冻结原评估文件与作者 CCE 原件复算，并与独立公式比较。16 个指标的最大绝对差为 (5.551115123125783 	imes 10^{-17})。正式指标必须继续以真实预测复算为准。
- [首次 fixture 输出](cpu_model_oracles.round0.stdout) 保留我将 FP32 两种 reduction 的绝对容差误设为 (10^{-7}) 所遇到的绝对差 (4.76837158203125 	imes 10^{-7})。修正审核脚本为 FP64 log-softmax/gather 参考、绝对容差 (10^{-6})，重跑成功。该修正不改任何实验源码或 GPU 算法。CPU fixtures 未加载 7B，也未提供量化训练或推荐效果证据。

## 已定位并复核的工程问题

- Round 0 启动请求的前缀不符合现有 runner 的 `letter-beauty-v2-` 命名空间，尚未接收计算。直接核对 runner `verify_namespace` 和实际活跃请求。
- 初版选中权重文件可在完整恢复 checkpoint 更新前被覆盖。训练修正为按 epoch 保留对应文件并通过实际选模记录绑定生成权重。读取最新恢复记录时同时关联该选中内容。
- 初版生成证据把冻结 replay 的预期摘要放入标为实际 prefill 的元数据。修正后从运行使用的输入张量和位置语义记录，并对不同训练/生成发布版本共同使用的关键模型文件做内容检查。模型代码在以上固定 CPU 测试中未更改。
- 验证旧 runner 与本轮绑定的检查范围是 GPU UUID、请求身份、实际输入清单与独立进程。短预跑首次训练 worker 得到预期退出 0，但 runner 记录 `WORKERS_TERMINATED` 并确认清收编译辅助进程。接续使用相同训练快照，另有任务日志记录移除残留辅助进程的环境调整。该首次 runner 状态保留原样。

## 真实 7B 预跑及接续排错

直接读取 `letter-beauty-v2-ed-preflight-r1-train1-r1` 和 `letter-beauty-v2-ed-preflight-r1-train2-r1` 的 request、状态、实际训练 logs，以及输出目录 `/data/bwwu/lc-rec/beauty-llama-ed-20261203/preflight-r1/training` 下的两个有效配置、训练 probe 和连续对照。重哈希服务器运行的 config、data、state、model 和 train 五个文件并与 runner 请求比对。训练使用的快照为 `84c392c62a2b0c9cbe896d07ca20db03f80ec205`，设备为物理 GPU 1，UUID `GPU-59cac3bd-3645-668b-79c8-839e0d878893`。

- 去重参数总数为 6,799,880,192，实际 optimizer 唯一覆盖 470 个张量、323,608,576 参数。四个 cross 模块共 33,570,816 参数。保存的冻参前后摘要逐项核对相同，覆盖 289 个 parameter tensors。第三次 optimizer 调用后，470 个可训练张量的摘要均与初始值不同。真实 7B 的初始 loss 10.969342231750488，独立 FP64 复算 10.969341541414465，两者差 (6.90336 	imes 10^{-7})。
- 输出投影从零初始化。第一步只见 cross 输出矩阵梯度，其他 cross 张量零梯度符合预期，第一步学习率为 0。第三步看到所有 cross Q/K/V/O、norm、所检查的 LoRA A/B、embedding/head 非零梯度。真实 checkpointing 开／关对照 loss 均为 7.447957515716553，关键梯度最大元素差为 0。训练 24 个 micro-batches 的均值 1.5323 秒，峰值 allocated 15,684,532,224 bytes，保存 checkpoint 5,178,476,774 bytes。这里的实测范围为短训练和第一个 32 行短验证。
- 第一进程在 cursor 20 保存 4 个待累积 micro-batches，继续 4 个 micro-batches 到 cursor 24 作为连续对照。新进程还原 cursor 20 和 470 个 pending gradient，严格恢复检查通过。cursor 21–24 的数据行、模板、loss 逐项完全一致，第三步总梯度范数完全相同。每个 cursor 有 6 个 cross query/norm 摘要不同，其他所查摘要相同。第三步唯一有实测区别的关键范数是 `cross.15.norm.weight` 的 0.00028115211171098053 和 0.000281152140814811。该现象与融合 attention backward 归约顺序不同相符，已有 hash 证据无法量化所有变化张量的元素差。原 exact-trajectory 断言退出 1，runner 确认清收。因此本次尝试不作为接续验收通过。
- [审计复算程序](gpu_receipt_oracle.py) · [首段实测复核原文](gpu_train1_oracle.stdout) · [失败接续复核原文](gpu_r1_resume_oracle.stdout)。GPU 审计脚本仅重读证据与小文件 SHA，不加载训练或推理权重。
- 最后一轮集中修正固定 cross 的 SDPA 为 MATH，由运行配置设置 CUBLAS workspace。decoder 的目标序列只有 5 个位置，这项实现差异只影响四个新模块的 attention kernel。保存完整 cross query 与 norm 对照张量，以此实测可能剩余的差异；加载起点的参数及 pending gradient 仍要求摘要严格相同。对最终结构的回归使用快照 `627a6e7e686d23faca55e9514c323ad6d073400c`。相同独立 CPU 结构、梯度和 HF 4.31 beam fixture 通过，cache/full 最大差 (1.490116119 	imes 10^{-7})，native beam 40 个排序和分数完全匹配。 [最终 CPU 原始输出](cpu_final_model_oracles.stdout)
- 最终训练按同一快照和参数配置验证两个真实进程。两份 runner 状态均为 SUCCEEDED、退出 0 且清收通过。首段的真实 7B 关键梯度比较最大元素差为 0，loss 7.333981990814209。直接复核了保存与还原后 4 个 micro-batches 的 cursor、原样本行、模板、loss、每条 24 个关键 pending gradient／参数摘要，全部精确一致，未触发元素误差容差。恢复起点 cursor 20，4 个 pending micro-batches 的 470 个梯度恢复，耗时约 21.53 秒。全轨迹读到 40 个 micro-batches 和 5 次优化器调用。两个 32 行短验证的 loss 为 8.208402276039124、7.862276911735535，按最小值选 epoch 2，选中状态 SHA-256 为 `61624dfe7e247d123e064e95d69183f7cc260bae588e394f46b2021124cbab86`。最终训练峰值 allocated/reserved 为 16,417,971,200 / 17,618,173,952 bytes，测量含接续与短验证。 [最终训练及恢复复核原文](gpu_final_training_oracle.stdout)

## 真实候选复算及 cache 验收状态

同一个 epoch 2 状态在两个独立 BF16 推理进程严格重载，各自的 470 个训练张量 SHA-256 表完全一致。第一个生成进程原子写完首批 3 个用户 × 五条件，退出 0。第二进程从第一个已提交块续跑，再实际提交其余三个块。这个进程在覆盖最短／最长 mixed-source 的诊断中触发 `ValueError: beam cohort divergence: no_cache`，原 runner 状态为 FAILED、退出 1、清收通过。原生成目录没有发布 final。可读取候选已落盘、生成闭环验收失败这两个事实均保留。

我逐个重哈希 4 份原提交块回执及其 20 个条件数据文件，直接从原件复算 60 条用户－条件记录的 1,200 个候选。每条 20 候选都符合原逐位 SID 约束与 EOS、稳定排序，并与该行实际 cache trace 的输入、mask、位置、encoder 调用和用户维度对应。范围覆盖 79–159 token、5 条 target 碰撞记录、3 条天然恒等及 45 条非恒等 Shuffle 记录。1,140 个目录外候选全部保留。本次实际候选无重复或碰撞 SID 命中，合成指标 fixture 单独覆盖这两类。以 data 审核代理生成的原块审计视图为对照，960 个逐用户指标最大差 0。上述结果证明已提交候选、接续、严格重载和真实 CPU 复算的范围。原 cache/no-cache 候选一致性诊断仍待单独解释。 [原块复算脚本](gpu_generation_oracle.py) · [直接复核原文](gpu_final_committed_rows_oracle.stdout)

## 正式执行检查范围

正式入口现按 training 和 evaluation 分别创建 runner 请求，共用同一 commit 和输出根，每个请求服从 96 小时 runner 绝对上限。训练完成后，evaluation 校验 FORMAL 训练回执、8,214 次更新、四次完整验证以及唯一选中权重 SHA-256。生成阶段要求同一选中状态的 22,363 人全量绑定。指标和对照阶段独立隐藏 CUDA，分别核对输入绑定及实际产物文件，最后才发布终态。正式重试读取前序 attempt 的真实退出状态、进程组和清收证据，并从该阶段预算扣除已耗墙钟。审查这一入口与代码不构成正式运行授权。

## 完整 CPU 资产与数据回放回读

独立直接读取 CPU runner continuation 和其实际原始摘要，核对四轮各 131,424 次呈现、131,413 个训练样本。44,726 条验证输入产生 5,591 批。最后一批使用真实索引 44,720–44,725 和补齐索引 0、1，汇总权重为六、分母 44,726。常规用户轴完整，五条件各 22,363 条，长度 79–159。逐条件恒等计数为 22,363 / 640 / 6 / 6 / 0，使用 continuation 的实际原件而非小样本估计。CPU r0 超时前四轮训练和完整验证证据由 continuation 读取与再校验，R1 返回 SUCCEEDED 后确认清收。 [原输出回读](cpu_full_replay_readback.stdout)

### 真实 7B cache 诊断结论

直接复核 runner `letter-beauty-v2-ed-preflight-r3-diagnose-r1` 的原请求、终态，以及实际两条长度 79、159 的 source 的全部 beam 候选和同前缀逐 token logprob。诊断请求提交为 `07b591e87d542701766448d6155336752eb1c36e`，复用相同选中权重和五份已核哈希的模型／生成源码与配置。G2 原失败后没有改写生成实现或阈值。

| 检查 | 79 token | 159 token |
| --- | ---: | ---: |
| cached 与无 cache、混合批 top-20 交集 | 12 | 12 |
| 上述共有候选最大分数差 | 0.126985 | 0.108474 |
| 令 cross K/V 相同、只移除 self cache 时 top-20 交集 | 13 | 12 |
| cached 混合批与单条 top-20 交集 | 16 | 15 |
| cached 混合右 pad 与左 pad top-20 交集 | 18 | 20 |
| 相同目标前缀、相同 cross K/V、只改变 self cache 路径的最大全词表 logit 差 | 2.3125 | 1.15625 |
| 在上述对照中逐条复算的最大完整候选归一分数差 | 0.058824 | 0.070285 |
| 单条 cached 实际 beam 分数与同路径逐 token 复算最大差 | 2.083e-7 | 2.696e-7 |

真实 7B 的双向可见性及信息边界诊断通过。编辑靠后的历史 SID 时首 source 位置 memory 的最大差为 0.5，首预测位置 logits 的最大差为 0.25。未来 target 对早期 decoder、padding 内容对有效 encoder 和 decoder、另一用户 logits 的影响均为 0。诊断峰值 allocated/reserved 为 15,131,245,568 / 15,944,646,656 bytes。固定相同完整前缀时仍存在显著 self-cache 路径分数差，且复用同一 cross K/V 后大部分候选分歧仍在。当前证据不足以用近似并列解释这次 cache 验收失败。进一步定位应在相同状态下逐层比较 KV、RoPE、残差与 BF16 kernel 的数值，分别量化 self 路径和 batching 的差异，修正后复验固定用户与生成发布。

[诊断证据复核脚本](gpu_diagnostic_oracle.py) · [直接复核诊断输出](gpu_diagnostic_oracle.stdout)

### 正式请求回读及最终非作者判断

读取从服务器快照 `a67221554f804021ddba500526759545002ea103` 实际生成的两份 dry-run。两份各引用 323 个源码及配置输入，训练限时 212,400 秒，评价限时 169,200 秒，使用相同目的地与 GPU UUID。服务器上对应目录和两项 runner 接收记录均不存在，确认这次核查没有提交正式作业。我逐字节对比该快照与实际预跑的 model、state、data、train、train_config、generate 与 config 七个文件，内容均相同。 [正式请求与服务器回读](formal_dry_run_readback.stdout)

**非作者验收 PARTIAL。** 方法边界、实际独立 encoder 计算、数据和标签、真实 7B 学习与训练恢复、原始已提交候选及指标复算均有通过范围。正式要求中的 cache/no-cache、混合批与逐条的候选一致性检验仍失败。原生成未完成 final 发布。正式请求已能按文档构造，完整预跑与正式就绪条件尚未满足，本轮无需启动后续实验。审核报告的所有实测数据来自本轮实际冻结源和原始记录，历史与合成证据的适用范围如上。
