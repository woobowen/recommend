# GRID 历史双向 Decoder-only 设计与反证

2026-12-12，研究单元 B。只授权 Beauty、Toys、GRID Instruments 的 seed 42 工程预跑。目标是识别历史可见性变化，Recall 的方向不作门槛。分支分工见 [STRUCTURE](../../docs/research/sid-order/STRUCTURE.md)，继续在 wbw-sid-order 开发。历史冻结入口为 [452901b1](https://github.com/woobowen/recommend/tree/452901b1931bb3de1a290e5bacfac405ffe3a18e/docs/research/sid-order/history-audit-20261212)，本次开发基底 618acea26328a3b4555c1d536a72ab47ca9dd186。核对历史发布回读、分支职责及在用源码后，grid-decoder-only、wbw-grid、SID-Order-Invariance 只作参考。

## 从代码确定边界

|单元|历史路径|预测路径|
|---|---|---|
|E 原生 ED|4 层 encoder，二维有效 key mask，首层合入分方向相对偏置，其余层共享。所有有效历史互读|4 层 decoder 从 BOS 自回归，每层 cross-attention 可看整个末层有效历史|
|C Token-causal ED|同 E，native_causal.py 的首块 pre-hook 把 padding 偏置扩为逐 token 下三角，随首块偏置贯穿全部层。保留双向桶|同 E，不限定 cross-attention 只看末位。训练、验证、生成均经同一 encoder|
|D Causal DO|8 层 T5Stack，无 cross-attention，每层历史只读自身和左侧|同栈 PRED 起步，读上一层的有效历史和已知目标前缀|
|B 本次|继承 D，仅为有效历史开放全部右向历史边|与 D 相同。PRED 可读历史，历史不可读 PRED|

实读 [历史三方及 21 组核验](../../docs/research/sid-order/history-audit-20261212/grid/GRID.md) 与 grid_audit.json、report/grid-assets.csv、grid-values.csv。原件路径相对于 [86642e8f](https://github.com/woobowen/recommend/tree/86642e8f976b09d695827e0092b3229390232593/Baseline%20Results)。Beauty GRID Decoder Only/runtime_v3/run.py 与 decoder_only.py、GRID SID Order/decoder-instruments/runtime/run.py、Follow-up/followup/runtime_v3/train_eval.py 分别落到逐域实际 config、model、stage_result 与事件。当前 [native_decoder](../ipa_eight/grid_sources/native_decoder.py) 与 Beauty 原件逐字节相同，另两域差异仅在禁用的 user embedding 报错文本。沿用 experiment_e/grid_native 下相同 src、codex 依赖。P 为 codex/plan_v1_1/protocol.py，S 为 codex/sid_order_launch/sid_order_shuffle_model.py。E 的 Beauty、Toys 调用 P、S，原生 Instruments 首次训练使用 src/models/modules/semantic_id/tiger_generation_model.py。S:151–203,834–907 与后者的 encoder_forward_pass 均先按层查表，四码之后插入 SEP，含末件，SEP 取第四码有效性。无额外用户向量，user_id 供测试置换。S:909–987 及原生 decoder_forward_pass 的 BOS 位在 decoder 内，故 PRED 对应读出起点。D 的 _history、_sequence 负责 lookup、拼接和左右补齐，model_step 和 P.eval_step 分别接监督与独立生成。

对每行设 V 为有效物理列，p 为 _sequence 返回的第一个预测位置，H={i∈V 且 i<p}。设 query 的物理下标 q=K−Q+i，key 下标 k=j。有效 query 的规则为

    allow(q,k) = (k ∈ V) AND ((k ≤ q) OR (q ∈ H AND k ∈ H))
    bias mask = 0 if allow else finfo(dtype).min

无效 query 仅保留自身避免全遮蔽，输出丢弃且每层都不能作有效 key。历史项为 [s0,s1,s2,s3,SEP]，p 不进 H。监督右补齐，p=5×各行历史件数。预填、无缓存重算左补齐，p=批内最长历史宽度。两者有效相对距离相同。输入末段 [PRED,y0,y1,y2] 在 p+t 预测 y_t，y3 永不输入。基础层历史只含历史，各 p+t 最多含 y_<t。若一层满足该不变量，则按上式聚合、逐位归一化、FF、残差后仍满足。历史无法经 SEP、padding、PRED 或深层间接接收目标。此证明依赖数据标签正确移出及每层都应用有效边。

## 实现选择与反驳

新类继承 DecoderPolicy，不改 D 和公共依赖。只在整段 forward、prefill、无缓存整段重算构造 [B,1,Q,K] 加性 mask，保留二维列有效性供后续增量。历史一次完整预填，DynamicCache 逐层存投影，后续只有最新已知码 Q=1，库随 cache_position 对应末列，在原二维 mask 下可读全部有效 key。首码后重复 KV 和 mask 十份，后续按每行父索引加 batch 偏移就地重排。保留 D 忽略首步 helper 返回的空 cache 的行为。不得逐历史 token 因果建缓存。与无 cache 同前缀逐码核 logits 和父链。

- 只开放四码会排除末 SEP 与中间 SEP 的右向信息，E 的这些位置是有效 query。若再开放 PRED，虽无未知 gold，却让历史经学习向量新增汇聚路径，偏离 E。故以实际 p 分界，避免用码值 0 或统一长度猜边界。
- 保留 4.47.0 eager T5，is_decoder=True，32 桶、max_distance=128。首层以 key−query 分桶，过去 0–15 精确、远端对数饱和，新开的正距离全部落到桶 0，与自身共用每头偏置。同层新增边仍有内容差异，不能直接识别右距。E 的方向桶可区分右距。对应关系限于可见集合。双向分桶会重分原左距和目标到历史的距离，分区新表会引入参数或新的共享假设。两者均削弱 B 对 D 的单因素比较。保留桶 0 不妨碍信息流，需实测非零注意力和扰动传播。清零偏置会同时改旧边。
- T5Stack._update_causal_mask 接受已反转四维浮点偏置。T5Attention 显式 QKᵀ 加共享位置偏置和遮罩，float32 softmax 转回 scores dtype 再 dropout。切 is_decoder 会改变缓存、桶及目标语义。SDPA 默认缩放、非方形 causal 对齐和 dropout 另有约定，FlashAttention 的 causal 开关也不能独立表达分块。无改后端的必要。保留 dense 计算和 dropout 形状，有额外建 mask 成本，不能按开放边比例估计训练时间。
- E↔C、D↔B 各自最贴近方向对照。E↔B、C↔D 还混有层次、cross-attention、联合坐标、相对偏置、初始化、参数量与收敛步数。ED 有 13,128,064 参数。历史 E/C/D 的同域同协议 42 可作描述性基准，旧 2080 Ti 与新 4090、TF 行级 shuffle 未显式锁种子等限制因果归因。B 新训练后才能比较，不把单 seed 当统计显著性。

## B0 固定条件

直接读 [grid_sources](../ipa_eight/grid_sources/) 的三份 *-decoder-42-config.yaml 和 stage，按 grid_axes.json、grid_units.json 重绑实际路径。逐域原生商品轴，Qwen 残差量化三层加消歧位，不重生 SID，不用 LETTER。历史训练身份为 Beauty/Toys 各 E 42–46、Instruments E 42–44、三域 C/D 各 42 加 Instruments C/D 43，共 21。主对照如下。

|域|商品列|正式测试行|D 最佳/终步|D 权重 SHA-256|
|---|---:|---:|---|---|
|Beauty|12101|22363|5900/6900|3111257f1a36ebaba788751199954260d41c0af2c64ad71e48d65046ace49d9d|
|Toys|11924|19412|6300/7300|0198e2f73d087e0501aa07ab102e244856f4ecb3885b1275d640141183bfe26d|
|Instruments|10611|27530|5300/6300|6ddb6fa50101b4870176e5b0d3002bd97f3d81652b88b1d3b7a87e202f2fe2c5|

- 保留 TFRecord training/evaluation/testing、按序末件监督、4×N 长整数表。16 源行，连续窗口，超 128 有放回抽后按索引成员收取，右补齐或截末 120 码，最多 29 件历史，验证测试实际最多 20 件。末四码先复制再置 −1。lookup 行号为原层×256+码，随后才做置换。首字段生成 mask 的假设须实测。Toys 缺独立原始 ASIN 表，核内部列与划分，不声称重建上游。
- 8 层 128 宽，6 头、d_kv 64，FF 128→1024→1024→128，dropout .15。保留 D 构造顺序及 T5 post_init 后换 FF，独立 SEP/PRED、共享 1024 行 SID 表、4 个 256 无偏头。12,340,800 参数全部训练，seed 42 从头构造，旧权重只做回归。四个 batch mean CE 相加，Adam lr .001、wd .0001，无调度，梯度累积 16 个等权微批，满批 256 源行、最多 2048 窗口。单卡 32-true、deterministic、medium matmul、CUBLAS :4096:8。无额外 TF seed。
- 正式上限 320000 更新、10 epoch，无限训练流。每 1600 微批全量 Normal 验证，Recall@5 最大留最早 top1 完整 Lightning checkpoint，patience 10、min_delta 0。保留严格模型恢复及 optimizer 状态。新身份写入 checkpoint 元数据，拒绝跨架构、数据或预跑/正式误用。没有承诺从中断处逐样本重放 TF 流。
- 同一 best 依次 Normal、S2、S3a、S3b、S4，每次重置 seed 2026 和 permutation cache。分别原序、置换 34、123、234、1234。SHA256 大端整数对含 identity 的字典序排列数取模，键为 2026|域小写|uid|窗口内商品零基位置|模式，模式依次 keep2_shuffle_suffix、shuffle_3、keep1_shuffle_suffix、shuffle_4。仅测试，训练与验证禁用。P 每批分别算 loss 和从空前缀独立生成。beam 10 按概率相乘，未开前缀剪枝，无重排修补、合法过滤或显式去重。目录外槽保留，完整四码判等，按 torch.topk 计算 Recall/NDCG@5,10 再按行平均，loss 按批等权。保留单次原始分数、排名、候选及分母。
- 与 IPA 共用轴、候选和条件实现。IPA 的参考策略、600 步和固定训练排程均不进入 B0。未来若进入 IPA，需另行核对新 best、固定轴和训练接口。

## 预跑与验收

每域独立进程，顺序单卡，100 次更新覆盖完整首个验证周期（1600 微批），Normal 验证前 256 批即 2048 用户，测试前 128 批即每条件 1024 用户，按原顺序固定，不根据命中筛选。验证一次只验打分和存取，不能证明早停已触发。另做选择规则边界及真实样本多层/防泄漏/缓存/父链/原路径回归。对相同前缀看数值误差与排序间隔，不把不同形状的浮点计算预设为逐位相同。监测 loss、梯度、更新、分段计时、显存及不同长度。预算按稳态更新与各验证、五条件实测分开估算，结合历史停止点、全轴长度及并发，不用测试调参。独立 runner，固定 Git 内容和 argv，失败保留首个错误，最多三轮集中修正。无正式启动权限。
