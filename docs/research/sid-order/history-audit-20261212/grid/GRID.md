# GRID 三方实现、可比性和影响

2026-12-12 · 审核既有训练及评测。E 为原生历史双向 ED，C 为 token-causal ED，D 为 causal DO。下文的“直接”指源码、公式或运行记录明确显示，“旧测”指历史程序实际做过的检查，“本测”指本轮只读 CPU 复核。指标差异的成因需要额外对照，不能从计算差异直接算出。

**结论。** 三者都能表达相同的四码条件预测任务。有效历史、目标和测试干预的边界在所核路径上自洽。E↔C 最适合观察 ED 内的历史因果化。C↔D 可比较两种因果历史系统交付信息的方式，E↔D 还叠加历史方向变化。两组涉及 D 的比较都混有层数分配、容量、相对位置作用域、初始化及训练过程差异。应保留历史结果和原始实现，限制单因素归因。

## 1. 沿一条记录走到指标

假设已按时间保留的记录是商品 A、B、C，以 C 为目标，以下只演示下标和信息路径。TFRecord 的商品整数依次去固定四行 SID 表按列查找，按商品展平为 12 个码。训练时这条三件记录可产生 AB、ABC、BC 三个窗口，实际能否进入 batch 由同批所有行共同决定。验证和测试直接使用对应划分的最后一件作目标。

以 ABC 这一窗口为例，末四个码先复制成标签 `[c0,c1,c2,c3]`，再全部写成 −1。有效历史按原层号查表后是 `a0 a1 a2 a3 SEP b0 b1 b2 b3 SEP`，最后也有 SEP。Shuffle 仅在测试且启用时移动同件内已查得的 embedding，特殊位、目标和商品先后不动。E/C 提供十个有效 encoder 输出给四层 decoder，D 把这十个位置与目标前缀交给同一栈。四次读出依次从 BOS 或 PRED、c0、c1、c2 预测 c0 到 c3。四个 CE 的和用于更新。训练中以无 Shuffle 的验证集 Recall@5 选一次最佳权重。测试先求有标签 loss，再从空目标前缀独立 beam 生成四码，按完整 SID 是否匹配计算 Recall、NDCG。不能把 teacher forcing 的标签当作搜索输入。

## 2. 固定版本、运行与真实 import

下文短路径在相应固定发布树下查找。脚本输出 `grid_audit.json` 的每个 run 都给出训练目录、配置、清单和源码根。编号是可读归档版本，原服务器运行版本靠快照、argv、文件哈希、配置及日志共同定位。

|入口|运行身份和直接核对位置|
|---|---|
|[ed · a614d9f13871a90c7f4629bf1bf1f7cecfecdee2](https://github.com/woobowen/recommend/tree/a614d9f13871a90c7f4629bf1bf1f7cecfecdee2/5seed%20Results/delivery)|Beauty、Toys 的 E 各 seed 42–46。下称 R 的主样本是 `source_snapshots/34057c896494feb596c98236916014c02438298d34b91b06727f9c2b7c0beaca/`。按 `runtime_records/{domain}/shuffle/seed_N/source_manifest.json` 定位，结合 `.hydra/{config.yaml,overrides.json}`。R 的 `codex/plan_v1_1/run_task.py:41–133,170–221` 先将运行项目 ROOT 置于 sys.path 前端，取原项目导入并保存快照，使用 Hydra compose 加工作目录等覆盖。这里没有独立逐模块运行时路径追踪，不能把事后发布的树当成当时直接 import 的目录。|
|[do · 86642e8f976b09d695827e0092b3229390232593](https://github.com/woobowen/recommend/tree/86642e8f976b09d695827e0092b3229390232593/Baseline%20Results)|下称 B 为 `Beauty GRID Decoder Only`，G 为 `GRID SID Order`，F 为 `G/Follow-up/followup`，I 为 `Instruments GRID Qwen/run`。B 用 `runtime_v3/run.py:47–103,142–183`，从 baseline.yaml 取 decoder 配置并相加层数，导入 source_snapshot 与 runtime 模块。G 中 `causal-{beauty,instruments}/runtime/run.py:39–122,162–240`、`decoder-instruments/runtime/run.py:42–116,153–196` 读取逐域模板，覆盖模型类、路径、评测开关等。各自 formal 或 formal_v1 中的 status、run/config、model、inputs、stage 与 CSV 可相互核对。|
|F 追加组|Instruments C/D seed 43 和 Toys C seed 42 用 runtime_v2，Toys D seed 42 用 runtime_v3。`train_eval.py:68–168,208–265` 将 reference 下所选架构的 source_snapshot 和模块目录置前，核 runtime manifest，先读原模板，Toys 才切换类，记录实际类型、层数及 eval 协议。v3 对 D 删掉两个取值为 false 且构造器不接受的 attention 导出参数。全量评价未打开该功能。|
|I 与 [main · 3632b0524ebf6ac09b87b53945025bf4334aaff1](https://github.com/woobowen/recommend/tree/3632b0524ebf6ac09b87b53945025bf4334aaff1/Baseline%20Results/Instruments%20GRID%20Qwen/Seeds%2043%20and%2044/run)|原生 Instruments E 42 读 I，43/44 读 main 的 `Seeds 43 and 44/run`。各 `formal/command.json`、`.hydra/config.yaml`、`csv/version_0/hparams.yaml`，实际 `source/_运行/grid_stage.py:7–16,56–83` 从冻结 source 加载 `src/models/modules/semantic_id/tiger_generation_model.py` 的 SemanticIDEncoderDecoder。训练及首次 Normal 未使用 ShuffleModel。42 的后续评测另见下文。|
|共享主体|R 的 `src/utils/launcher_utils.py:41–169,176–201` 在实例化 datamodule、模型前设 seed，随后实例化 callbacks、loggers、Trainer 并记 hparams。21 份训练记录 ckpt_path 均空，restart_job 未开启。E 的 Beauty/Toys、C 和 D 使用 `codex/plan_v1_1/protocol.py`（下称 P）及其显式导入的 `codex/sid_order_launch/sid_order_shuffle_model.py`（下称 S）。S 顶层独立实现与原 TIGER 有重叠，核对了实际调用方法。只看 src 下 TIGER 或 S 中旧随机函数会误判。|

**本测。** 在导出根运行 `python3 grid/grid_audit.py > grid/grid_audit.json`，使用 Python 3.12、已装 PyYAML、单进程 CPU，实际版本和耗时见 JSON 的 python、yaml、time_seconds。输入为上述 ed、do、main 三树的对应相对路径，若从去重包复核，应先依成员映射恢复逻辑路径。SHA、整数、保存为同值的浮点数采用精确比较。初查曾把仅供后缀测试的 CSV 纳入验证列扫描，因缺少 val/recall@5 报 KeyError。脚本固定训练作业名单并单独检查后缀运行，不以评测行冒充训练。

- 21 个训练 run 的 source_manifest 共 2,291 个文件引用全部与对应文件字节相符，含多次引用及未被调用的依赖。60 个 src 下 Python 文件逐路径跨 21 组相同。D 的两份 decoder_only.py 全文只差禁用 user embedding 分支的异常措辞。8 组 C/D 预跑与相应正式 manifest 字节相同。8 份独立后缀作业的历史清单和配置哈希吻合，评测脚本各 3 项吻合。不能据此证明每条 import 都未受未记录环境补丁影响。
- 18 份已解析配置中 model、data_loading、trainer、callbacks 和 seed 与 hparams 相等。原生 Instruments E 三份 Hydra 含未展开插值，如 `${paths.output_dir}`、`${model.num_hierarchies}`，对应 JSON 的原始字典等值检查为 false。沿配置引用查 hparams 的解析值后，21 份 datamodule 仅替换实际数据根和 SID 路径为占位符，规范化哈希相同。每份 train/val/test 加载路径均与自身 model.codebooks 一致。文件身份、数据语义另核。
- 21 份 CSV 共 1,629 个验证点，按零基 step 加一后每 100 次更新完整，首个最大值均与保存的 checkpoint 步号一致，终步均比该步多 1,000。Toys E seed 46 在 4700、5000、5400 并列，保存 4700。18 份带 events 的记录逐点与 CSV 值相等，另三份原生 Instruments E 以 CSV 和阶段文件核对。只检验保存曲线与选模逻辑，未重新计算模型验证集 logits。

## 3. 输入、暴露和可见性

### 三个数据域

- Beauty 使用 12,101 商品、22,363 用户。继承 [G3 身份恢复](https://github.com/woobowen/recommend/tree/52e922210442d2c0f42a086081e8751e704522bd/GRID%20baseline/codex/beauty_g3_identity) 的序列核验。P5 编号减一，三份分别为 `S[:-2]`、`S[:-1][-21:]`、`S[-21:]`，训练未预截断，评测最多 20 件历史。原 Amazon 到 P5 的全部过滤、排序及历史转换脚本不由恢复映射证明。
- Toys 使用 11,924 商品、固定 GRID 内部列号与 480 分片清单（含 24 个 items 分片），测试 19,412 用户。原生 E 的 input_provenance 与 C/D 的 inputs 是输入对应依据。原独立 ASIN 对照有缺口，见 `G/Follow-up/reproduction.md`。可确认训练读取 training、验证 evaluation、测试 testing 和下游窗口规则。缺少同 Beauty 等强度的原序列逐行证据时，不把 Beauty 的原始过滤及上游切分细节直接移植到 Toys。
- 原生 Instruments 读 `Instruments GRID Qwen/upstream_control/download_prepare.py:85–154` 与 `I/runner/prepare_data.py:16–62`、data_audit。Amazon 2018 官方 5-core 文件 231,392 条，按 ASIN 连接元数据，重复条目按非空标题、描述长度、特征长度和稳定文本排序择一，剔除缺元数据或空标题，ASIN 排序编号。保留 10,611 商品、231,312 交互，不二次 core 或去重。按用户以时间和源行号排序，三份切分同上述下标，5 人训练序列仅一件而排除，训练 27,525，验证/测试各 27,530。与 LETTER 的轴严格分开。
- 三者下游均直接读固定四码表。Qwen 文本向量经三层 256 码字的残差量化与第四位消歧得到已存 SID，第四位不宜解释成第四层等价的语义量化。R 的 `run_task.py:66–84` 验输入向量及 SID 范围与唯一性，I 的 prepare_data 独立核对轴。初始化推荐器未见把上游浮点向量拷入 SID embedding。本轮 `history.json` 原始统计中三个域的前三位最大值均 255，第四位最大值依次为 17、14、12，故实际都是 4×256 行的输入表，每个输出头宽度 256。尤其第四位，分布支持集远小于搜索词表。跨域不能因码值相同视为同一商品。

### 从 TFRecord 到 batch

`src/data/loading/` 下 `datamodules/sequence_datamodule.py:59–77,117–220` 把 masking_token 与 padding_token 均传 −1，按划分构建 loader。单卡、num_workers=0，按行读 GZIP TFRecord，`components/pre_processing.py:35–53,120–149` 保留 sequence_data 和 user_id，取 `id_map[:4].t()[v]` 后展平。训练 `components/dataloading.py:110–166` 循环读取，`iterators.py:141–160,220–225` 按 worker seed 打乱文件，又经 TensorFlow buffer 128 打乱行。测试及验证顺序读一次，batch 8，保留尾批。

`components/collate_functions.py:64–116,223–279` 对每批 16 个源行，按结束点、起始点列出长度至少 2 件的连续窗口。含 n 件的一行贡献 n(n−1)/2 个索引机会。总量超过 128 时先用 torch.randint 有放回抽 128 次，再按索引是否出现扫描，因此同一索引重复抽中只插入一次。否则全收。之后 `loading/utils.py:85–116` 逐行保留最后 120 码或右补齐。不同起点在裁剪后仍可能得到相同窗口。每例至多 29 件历史，另 1 件为目标。长序列贡献更多机会，无法据全用户输入推定训练均匀覆盖。

`components/label_function.py:120–190` 先取末四个有效码，再原地覆写，masking_token 也等于 padding_token，因此没有额外的可见 MASK。collate 以首字段生成有效 mask，依赖 sequence_data 先于 user_id。列过滤保持解析结果的迭代顺序，未见显式字段名断言。这是移植风险。若误取单值用户列，历史位置数、SEP 与每四位完整性会异常。已有混长/干预检查及补评记录支持所测路径正确，不能据此证明每个历史训练 batch。优先对已有保存的 mask 和原序列逐件数核对，缺记录时复用相同解析环境小批读取即可判断该环境，无需训练。

以下 D 的行号指 `decoder_only.py`，S 的行号指 `sid_order_shuffle_model.py`。S:151–203,234–272,834–907 和 D:49–64 采用 `code + level × (max(codebooks)+1)`，四段共用一张表，padding lookup 映到 0 但由 mask 排除，不会屏蔽真实码 0。先 lookup 再按原商品内置换，随后每组补 SEP，取该组末码的有效性。E/C 实际历史宽度 150（含 padding），有效区从 0 开始。user_id 用于绑定置换和记录，未启用用户向量。

### 信息流与位置

- E 和 C 的 encoder 各四层。E 的有效 query 每层都可以读所有有效历史 key。C 的 `causal_encoder.py:8–25` 在首 block 的 forward pre-hook 把 padding bias 扩成按 token 的方阵，把未来列写成该浮点类型最小值。保持 `is_decoder=False`。T5 首层将它加进位置偏置，随后各层复用已经带 mask 的偏置。故 C 连同一商品内的后码也不可提前看，SEP 可以汇集本件及之前信息。逐层归纳，较早历史位置不能经后层绕道依赖未来。两者 decoder 都有四层因果 self-attention，各层再以完整 encoder 末层为 K/V 做 cross-attention，屏蔽无效历史，无目标码回写 encoder。C 并没有限制目标只能看末个历史位置。
- D 的 `decoder_only.py:21–44,66–109` 构造 8 层 T5Stack，逐层只留 self-attention 并替换 FF。没有 encoder_hidden_states，T5Block 不执行 cross-attention。历史与目标在同一坐标，共用各层投影。每层目标接收上一层历史和目标前缀，历史仍不能反读目标。训练把 PRED、前三个目标码写在各行有效历史之后，按各自行长 gather 四个状态。仅裁到批内最长历史，不减短行有效历史。目标最后一码完全不进输入。因果掩码下，位置 t 可读到自身输入，但该输入最多是上一次的真实码。E/C 的 `S:909–987,1100–1156,1208–1236` 则传 BOS 加四个码，丢掉末输出。原 Instruments E 对应 TIGER:661–737,829–955。两者预测时都只允许先前的目标码。
- T5 的相对位置按 key−query 分桶，32 桶、max_distance 128，近距精确、远距对数合并。E/C encoder 分方向，过去及自身用前 16 桶，距离 0–7 精确。C 仍保留相同参数，只是未来方向在有效计算中被遮挡。decoder 单向 32 桶，距离 0–15 精确。E/C 的目标坐标从 BOS 另起，cross-attention 没有可学习的跨栈相对偏置。D 让目标到历史的距离和历史内部距离都进入同一单向分桶。相同的因果方向并不产生相同的位置表示。

## 4. 参数、数值与训练

**计算与容量。** 三组 d_model 128，6 head，每头 Q/K/V 宽 64，内部宽 384，输出回到 128。FF 不是只经过一个 1024 隐层。S:759–778,1374–1406 与 `src/models/components/network_blocks/mlp.py` 给出有 bias 的 128→1024→1024→128，两个 ReLU，第二、三次线性变换后各 dropout，归一化与外层 dropout、残差另计。T5 按均方根缩放，无去均值偏置。各层投影及 FF 权重独立，首块相对偏置在同栈跨层复用。S:735–799,1134–1156 与 D:31–44 指向同一路线内共享历史、目标前缀 SID 表，四个无 bias 输出头独立。不能把 weight_tying=true 读成输出头与查表权重相同。SEP 与 BOS/PRED 是独立可学习向量。ED 另有同一 HF 对象在 `BaseModule.model` 与 `encoder.encoder` 两处注册的别名（见 TransformerBaseModule 构造函数和 S:735–737），计算参数量不能重复计入。

两种 ED 都有 13,128,064 个参数，D 有 12,340,800。差额恰为 4×(4×128×384+128)+128+32×6=787,264。逐项为四处 cross-attention 的 Q/K/V/O 和各自归一化，额外一处栈末归一化及一张相对位置表。8 个 self-attention 与 8 个 FF 数量相同，实际分配的序列长度及每次前向开销不同。不要以总层数相等推出等参数或等 FLOPs。

**初始化。** S:1270–1277,1340–1351 及原 TIGER 的两个包装器递归删除原 embed_tokens/shared，再调用 `src/utils/utils.py:70–81,103–114` 的 reset_parameters。有该方法的模块直接重置，否则递归到子模块。结合下列官方版本，ED 的注意力线性层落到 PyTorch Linear，Q/K/V 权重均匀分布界限 ±1/√128，O 为 ±1/√384，相对偏置 Embedding 用标准正态。D 保留 T5Stack 的 post_init 对注意力模块的初始化，再删除 cross-attention、替换 FF。其 Q、K/V、O、相对偏置权重标准差分别为 1/√8192、1/√128、1/√384、1/√128，均为正态。这是根据调用链与版本得到的初始化分布推导，未读出初始化瞬时权重。上述 ED、D 均从头构造，FF、SID 表、输出头和随机正态特殊向量的构造方式接近，抽样顺序并不相同。

**打分与数值。** 匹配版本的 T5Attention 直接以 QKᵀ 加相对偏置和加性 mask，无额外除 √64。cross-attention 的偏置从零开始叠加历史 key mask。softmax 先转 float32，再转回 scores 类型，注意力概率、残差路径等按训练状态施加 dropout 0.15。验证、生成走 eval，见 S:611–665、TIGER:404–456 与 D:46–47。模型训练、验证、测试在这些源码上都进入显式 T5 attention，不应从缓存类名或 mask 工具中的 SDPA 条件分支推断用了 SDPA。单卡 32-true，各入口设 float32 matmul precision 为 medium。控制的是内部计算政策，不能由张量 dtype 反推每次矩阵乘法的精度、kernel 或跨卡逐位一致。C/D 的 model.json 记载 RTX 2080 Ti、torch 2.6.0+cu124、transformers 4.47.0。另有 ed 的 delivery/environment/environment-freeze.txt、I/environment.json、`G/environment.txt` 与 `G/Follow-up/environment.txt`。实际导入 lightning 2.5.0，另有 pytorch-lightning 2.5.2 共存，TensorFlow 为 2.18.0。清单和原解释器记录强度不同，未逐个校验历史安装包的二进制。

**优化与预算。** `src/models/modules/huggingface/transformer_base_module.py:72–114` 调用各自 model_step（S:1183–1236、TIGER:900–955、D:96–109），返回四个按 batch 均值 CE 之和。无历史辅助损失。`src/models/modules/base_module.py:94–120,168–189` 将 trainer.model.parameters() 交给 Adam，lr 0.001、weight_decay 0.0001、无 scheduler，各 run 的 hparams 显示总数等于 trainable，non_trainable 为 0。SID 映射只供索引，不是被训练参数。未取得全程各梯度、逐项 optimizer state 核验，不能声称每个参数每步均有更新。

每次优化累积 16 个微批，按 Lightning 自动优化对各微批均值等权归一，不是把全部窗口拼接后重新平均。满源批时每次更新 256 行，最多 2,048 个展开样本。E seed 42 的实际训练 events 中 Beauty 有 2,059 个带 actual_batch_size 的时间采样，Toys 有 2,011 个，两者所见范围均为 70–128，首批分别为 82 和 105。不能外推成所有步或其他架构分布。训练流是无限迭代，CSV 的 epoch 0 不能换算成一轮完整数据。max_steps 320000、max_epochs 10 是上限，每 1,600 训练 batch 验证一次，按 val/recall@5 最大值留一个 checkpoint，min_delta 0、patience 10。正式最佳步和停止步如下。

|域和训练 seed|E 最佳/终步|C 最佳/终步|D 最佳/终步|按 E、C、D 的 deterministic|
|---|---:|---:|---:|---|
|Beauty 42|6500/7500|10900/11900|5900/6900|真、真、真|
|Toys 42|6400/7400|7000/8000|6300/7300|真、真、真|
|原生 Instruments 42|6100/7100|7600/8600|5300/6300|假、假、真|
|原生 Instruments 43|6300/7300|9100/10100|4900/5900|假、假、真|

其他 E 的逐次曲线结果见 JSON。相同选模政策下，Beauty C 与 D 到最佳步的名义源行数相差 5000×256=1,280,000，系按完整源批推导，不能作为唯一用户数。Lightning 在实例化前统一设 seed，Beauty/Toys E 在样本准备后又设一次，Beauty 和 Instruments 的 42 C 在 fit 前也重设。原生 Instruments E、42 的 Beauty/Instruments D 及 F 训练入口未见对应的 fit 前再设。迭代器的 TF 行级 shuffle 未见显式种子，Lightning seed_everything 覆盖 Python、NumPy、Torch。即使设 deterministic 也不能推断三者 batch、窗口抽样和 dropout 轨迹相同。

## 5. 生成、评价与继承的验证

**缓存与父链。** S:325–444,909–1098 以及原 TIGER:253–373,661–828。ED 先整段编码，首码只向 decoder 喂 BOS。第一轮 helper 返回新空 EncoderDecoderCache，下一步按样本 repeat_interleave(10) 复制 encoder 输出及 mask，以 BOS 和首码重建 self/cross KV。之后按完整前缀的原码层查表，只送最后一个新位置，cross KV 可复用。没有把旧的小 batch 缓存误用在扩展后的 batch。

D:111–143 先把短行历史左填充到批内最大有效宽度，在统一末位置输入 PRED。与训练右填充相比，有效位置整体平移，相对距离保持不变。左填充中复制的值由 key mask 排除，填充 query 不作读出，后层仍屏蔽这些 key。首步 helper 的新空缓存返回值由 D 丢弃，实际保留整个 prefill 的 DynamicCache，并同步复制 KV 和 mask。后续每次追加一个有效 mask 和最新码，Q 长度 1，K 包含缓存和当前码，按 past length 定位，避免把非方形因果边界错当作仅可见第一个 key。未缓存分支按完整前缀重算。ED 和 D 的后续父索引均为 `floor(flat_index / V) + sample_index * 10`，V 为每层词表宽度，候选前缀和缓存一起重排。样本内各 beam 的历史掩码相同，样本偏移保证选父不跨行。D 走原位 reorder_cache，即使没有接收第三返回值仍会重排。

**排序与分母。** 每位按 logits 作 softmax，首位排序取十个，其余把各父下全部码的概率乘父级联合概率后从扁平空间取 Top10，后续 topk 前的 nan_to_num 会把 NaN 设为 −1。变量 marginal_log_prob 实际携带概率积，无长度奖励。should_check_prefix 为 false，未启用 codebook 前缀约束，无目录外候选剔除、补齐或显式去重。正常情况下不同前缀分支各保留离散索引，递推不会自然生成相同四码。若输入异常含重复匹配，evaluator 会逐槽计正。

`src/components/eval_metrics.py:12–153,277–344` 用完整四码严格相等标注 10 个槽，对 5 和 10 分别按分数 torch.topk，并列时不应凭文件顺序重建。设 r 为十槽中的匹配数，Recall@k 分母是 max(1,min(k,r))，NDCG 的理想折扣和按 min(k,r) 项构造，零命中给零。调用时 indexes 逐行重复十次，评测器以展开长度除零索引数恢复当前批的行数，再全局按行加总除行数，包含尾批和无命中用户。loss 由 P:36–45 每批更新一次 MeanMetric，尾批在 loss 与检索分母中的权重不同。本轮独立复算记录 suffix.json 显示，E 的 Beauty S2/S3b 的目录外槽数为 90/82，原生 Instruments 为 141/141，四份都未见重复槽或行内并分。目录外槽保留并占用 Top-k 位置，因标签来自目录而不能命中。保留原生口径，不能改报合法商品重排指标或外推其他运行。

**五条件。** P:15–53,62–97 的 MRO 覆盖 S 内同名旧随机函数。训练和验证不启用测试置换，测试按 uid、截取后商品序号（从零开始）、数据域、eval seed 2026 及模式组成以竖线分隔的字符串 `seed|dataset|uid|position|mode`。SHA-256 大端整数对排列数取余，选择字典序排列。每次出现单独取值，重复商品不保证同序。相同域、用户和位置、模式、输入轴匹配时跨模型与训练 seed 同配。身份排列允许出现，模式间不保证同一抽样。各条件分别保留绝对值和相对自身 Normal 的变化。

|条件|位次从 1 起|实际模式及实现|
|---|---|---|
|Normal|原序|开关关，计数 0|
|S2|固定 1、2，排列 3、4|keep2_shuffle_suffix，2 种。F 在第四项测试变更类并清 cache，digest 最低位等价于大端整数模 2|
|S3a|排列 1、2、3，固定 4|shuffle_3，6 种|
|S3b|固定 1，排列 2、3、4|keep1_shuffle_suffix，6 种，与 S3a 分开|
|S4|四位全排|shuffle_4，24 种|

P 每批分别对 loss 和 generate 走历史路径，故计两次，padding 组用 identity。后缀计数中的置换应用次数不能直接当作历史商品出现数。G 的旧四组用 `Follow-up/prior_suffix/runtime_v2/eval_suffix.py:27–75,148–224`，F 用 `runtime_v2/v3/train_eval.py:17–52` 和 `keep1_runtime_v1/eval_keep1.py`。E 的两域补评看 `G/Seed 42 Shuffle Supplement/{grid_suffix.py,preflight_grid.py,grid_capture.py,recompute_grid.py}`。其中 `preflight_grid.py:92–154` 的 --formal 分支严格加载并调用 `test_identity.py` 核测试轴，文件名 preflight.json 本身不能判断是否正式。G1 为 Beauty E，G3 为原生 Instruments E，勿与 Beauty 的 G3 上游身份名混淆。Toys E 所核记录只有 Normal、S3a、S4，不把补评套到这个 checkpoint。

**验证覆盖。** C 的 `runtime/run.py:245–279` 用预跑权重与测试首批，核全部 encoder 层有效 query 的未来和填充 key 权重为零，改历史第二码后首位表示近等，cross-attention 在 BOS 读出时所有有效 key 为正、无效为零。D 的 `runtime_v3/run.py:186–217` 及 Instruments 对应入口以混长首批核有无缓存 ID 完全一致、分数 rtol=1e−4、atol=1e−6，改目标第 2、3 码后前两个预测位置表示近等，前 3 行逐行与成批表示对照 rtol=1e−4、atol=1e−5。未显式指定时用原 torch.testing.assert_close 默认容差。F 复用 `reference/{causal,decoder}/original_run.py` 对应验证函数。旧测针对预跑模型和有限 batch，不等于正式权重的全用户逐层、所有父链或 teacher-forcing 与生成 logits 全等。E 原生 Instruments 42 另有 G/causal-instruments 下 bidirectional_control，严格加载原 step 6100 权重到 ShuffleModel，旧代码按 rtol=2e−6、atol=1e−7 比对 Normal，本测五项保存值逐项全等。没有给其他 seed 推定同样覆盖。

**失败保留。** B 的 preflight_v1/run.log:57 展平标签索引失败，v2:21 单元素 dataloader 元组解包失败，v3 经检查后才用于正式训练。G 的 prior_suffix 首次 C smoke 形参名错误，F 两个 Instruments v1 的进度记录缺 json，Toys v1 的清单未含 items 分片，Toys D v2 因 attention 参数不适配构造器报错，后续清理路径还引发 UnboundLocalError。逐次保留 run.log、audit.md，区分修复后的脚本与历史错误。I 首次 failed_005511 的 TensorFlow 包名查询失败亦不计为训练。以上未发现被当成正式初始化的证据。

## 6. 三组配对的差异和影响

每行给出来源，证据强度指对所述差异的把握。即使很强也不表示已知其带来的 Recall 变化。

|比较|实际差异及位置|分类与原因|可避免性与保留理由|影响、强度和可用边界|
|---|---|---|---|---|
|E↔C|encoder 加逐 token 因果偏置，`causal_encoder.py:8–25`|预期研究变化，隔离历史方向|不可去掉此干预，复用 E 的 encoder、原相对桶与 decoder 有利于控制条件|直接＋旧测强。可比较相同 ED 预测任务随历史可见性约束的表现，不能称商品级因果或把 cross 解释为因果化|
|E↔C|Instruments 训练走原 TIGER，Shuffle 由严格恢复的控制包装器评估，`G/causal-instruments/runtime/run.py:212–239`|必要适配，原类未集成此协议|需要历史置换实现，具体包装形式可换，保留已有同权 Normal 对照|源和复测强，仅支持 42 已核边界。Beauty/Toys 的 E 本来就走 P|
|E↔C|预先准备固定样本、fit 前重设 seed 及实际步数因域而异，见 §4|额外执行选择和早停后果|入口差异可避免，沿用同一选模政策合理|直接强，随机轨迹证据不足。首选对照，不能宣称只改一行且样本逐步一致|
|E↔D|双向历史改为 token 因果，同时由双栈和 cross 改为单栈，S 与 D:31–109|预期研究变化有两项|当前两条历史路线本身已同时变化，不能由两者分离|计算关系强，可作系统比较，不能称只改架构|
|C↔D|历史都因果，目标在 C 逐层读 encoder 最终输出，D 读前层的历史，§3|预期架构变化|单栈共享处理符合原定义，cross 的去除合理|直接强。可问两套因果系统谁在该次测试较高，不可剥离一个纯 encoder 效应|
|E/C↔D|BOS 与单独坐标改为 PRED 拼接，按行 gather，缓存阶段左填充，§3、5|必要适配是对齐四位读出和 KV，具体左填充是工程选择|实现细节可换，旧测支持现有安排|直接＋旧测强。形状、数值及耗时可变，未见监督错位证据|
|E/C↔D|4+4 改为 8，cross 参数移除，位置偏置作用域及 C 与 D 的过去分桶也改变，§3–4|移除独立 cross 属结构变化，层数和分桶为额外设计选择|加总层数可保持块数，不能同时保证等容量，分桶随选用 T5 类型|直接强。改变处理深度、参数、距离表示和计算量，两组均需附限制|
|E/C↔D|递归重置 vs T5 原生初始化，§4|额外实现选择，继承不同构造器|可以避免，原路线内部各自连贯。没有证据表明是刻意的实验因素|源码与版本推导强，初值实测缺。无显式缩放下可能改变早期打分分布和优化，方向及量级未知|
|E/C↔D|Instruments deterministic 假到真，另有 RNG 重设及停止步差异，§4|额外执行选择|可统一部分开关，不能由同 seed 消除全部采样与算子差异|配置强，历史轨迹缺。保留按相同验证规则的各自最佳结果，排除等训练量断言|
|全部|S2、S3b 有另评入口，部分只存汇总，§5|工程复用和证据不足|补评复用已有权重合理，原始候选若未保存不可从均值恢复|原始指标可读，缺候选处不能核任意新指标、逐用户配对差或替换候选政策|
|全部|训练抽样可重复抽中同一窗口，mask 依赖字段顺序，§3|共同实现选择、潜在失效条件，非已证实的历史错误|保留真实训练策略，核验时检查每行有效 mask 与历史码数|代码直接，历史全程覆盖不足。不能把 128 写成固定样本数或推定旧训练必错|
|历史失败版|B 首版目标索引等错误，§5|明确正确性或接口问题|已有对应修订和预跑，保留失败原件|原日志强，失败版不能作为正式基线，未发现据此否定正式版的依据|

如需进一步收紧历史结论，优先查原初始化快照、数据游标及既有候选，成本是定向读取。最小运行核验可限于已有权重的一批真实样本，核 mask、标签、相同前缀逐位 logits 和 beam 父链。它能回答接口与条件预测问题，不能消除独立训练间的混杂。缺失的训练轨迹也无法从最终权重倒推。本轮没有启动这些模型计算。

## 7. 外部版本证据与适用限度

- **历史因果化为何作用到全部层，是否泄漏，怎样打分。** 直接读 [Transformers v4.47.0 modeling_t5.py](https://github.com/huggingface/transformers/blob/v4.47.0/src/transformers/models/t5/modeling_t5.py#L397-L559) 的位置与打分、[T5Block](https://github.com/huggingface/transformers/blob/v4.47.0/src/transformers/models/t5/modeling_t5.py#L647-L731)、[T5Stack](https://github.com/huggingface/transformers/blob/v4.47.0/src/transformers/models/t5/modeling_t5.py#L1013-L1174)、[非方形因果 mask](https://github.com/huggingface/transformers/blob/v4.47.0/src/transformers/models/t5/modeling_t5.py#L1199-L1319)、[配置默认值](https://github.com/huggingface/transformers/blob/v4.47.0/src/transformers/models/t5/configuration_t5.py#L83-L119) 及 [缓存操作](https://github.com/huggingface/transformers/blob/v4.47.0/src/transformers/cache_utils.py#L92-L102) 的 92、454、537、1492 行起各方法。首块返回的偏置携带 mask，更新缓存使用当前位置，重排按 batch 轴索引。项目改写了 layer 列表和 hook，需联合实际原件和旧测解释，不能从接口可用性推出所有历史输出正确。
- **是否初始化一致。** [HF post_init](https://github.com/huggingface/transformers/blob/v4.47.0/src/transformers/modeling_utils.py) 和 [T5 初始化源码](https://github.com/huggingface/transformers/blob/v4.47.0/src/transformers/models/t5/modeling_t5.py#L792-L897)，对照 PyTorch v2.6.0 的 [Linear.reset_parameters](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/nn/modules/linear.py#L114-L123)、[Embedding.reset_parameters](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/nn/modules/sparse.py#L180-L189)。前者在 D 保留，ED 再由项目重置。这里论证初始化规则及非等价性，不是外部数据上的效果外推。
- **同 seed 与累积是否保证等训练。** [Lightning 2.5.0 seed_everything](https://github.com/Lightning-AI/pytorch-lightning/blob/2.5.0/src/lightning/fabric/utilities/seed.py)、[自动优化 ClosureResult 及 _training_step](https://github.com/Lightning-AI/pytorch-lightning/blob/2.5.0/src/lightning/pytorch/loops/optimization/automatic.py)、[TensorFlow 2.18 DatasetV2.shuffle](https://github.com/tensorflow/tensorflow/blob/v2.18.0/tensorflow/python/data/ops/dataset_ops.py) 说明所设随机源、梯度累积归一化及行级缓冲区抽样语义。它们不提供项目历史每步窗口 ID，实际暴露仍应以原日志为限。

官方原文在线按版本核对。按原始字节读到的 v4.47.0 Modeling T5、T5Config、cache_utils SHA-256 依次为 `b98cefd7c49fbef729748e27213f3e6f573f9ddc026250d7c885bee93e349de0`、`7e341d0f265cdcf4b9f17db120ce41396dc84538cd19020881c3f3ff923ebd8e`、`c4797631fdb5040058a218eb1c4e0beaa454233dff71600ae3a26bd3b91c8abc`。它们用于解释运行依赖，未把上游 Git 文件哈希当作服务器 site-packages 的实测身份。
