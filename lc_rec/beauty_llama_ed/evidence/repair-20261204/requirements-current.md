这是一次性任务，请完全按照提示词的要求完成：任务：LETTER–Beauty–LLaMA encoder–decoder 阻塞修复、最终预跑与正式运行前交付\
\
一、授权、目标和本轮终点\
\
这是用户明确授权的新一轮修复与正式运行前准备。请直接执行，完成实际源码核查、诊断、必要修改、针对性优化、真实 7B 有界预跑、内部审核、真实非作者审核、GitHub 发布和一个完整审核 ZIP 的交付。\
\
用户确认的大方向是：固定 LETTER、现有 Beauty SID 与现用 LLaMA 预训练资产，研究适配生成式推荐的真正 encoder–decoder 下游结构，且训练和推荐生成均采用该结构。修复方向以推荐领域方法、实际代码、官方实现和可复现实验证据为依据。\
\
下文提供研究结论、边界与验收要求。诊断顺序、实际修法、代码组织、合理的验证规模和工程细节由你根据现场自主决定；参考方向不是逐条照做的操作命令。不要为每一处已授权的工程修复重新询问，不要仅返回计划，也不要仅因出现第一个错误或上轮修正额度耗尽就结束本轮。\
\
本轮终点：全部适用条件有证据通过，交付 PRE_FORMAL_READY_PENDING_WEB_REVIEW，供网页 GPT 二审；或者完成不受阻工作的同时，对真实无法解决或需要改变研究方案的依赖项返回 PARTIAL/BLOCKED 和完整证据。本轮不提交正式训练或五条件全量 GPU 评价。\
\
“完成”按可检验的验收要求定义，不宣称绝对无 bug，不为得到 PASS 而降低标准，不承诺正式指标一定提高。\
\
二、项目依据与接续起点\
\
先核对实际项目的 AGENTS.md、PROJECT_RULES.md、REMOTE_EXECUTION.md 中本轮相关章节。依用户最新明确授权处理本任务，区分长期规则、旧阶段证据与现场状态。\
\
仓库：woobowen/recommend。\
接续目录：lc_rec/beauty_llama_ed。\
已交付起点：\
https\://github.com/woobowen/recommend/tree/16309abf4e76ac8949f2e8555072f01a89e4e722/lc_rec/beauty_llama_ed\
\
从实际所属研究分支、WSL 工作区及服务器发布记录接续；不凭分支名称判断归属。核查未提交改动和后来提交，保护其他人的工作，不强推，不自动同步 main 或扩展到全仓整理。最终执行快照、GitHub 固定版本与服务器对应关系由你自动记录，不要求用户预先提供 SHA。\
\
旧预跑状态为 PARTIAL，正式实验未启动。先查询已有相关 job、attempt、进程与输出；原失败预跑和诊断保留，不盲目重跑或覆盖。优先复用已保存的真实短训状态定位问题，避免诊断前无依据地重新训练。\
\
三、已经确认的三个核心边界\
\
1\. 预训练资产和研究改动范围\
\
原 LLaMA checkpoint 的来源、身份及原件保持不变。本轮是在推荐下游复用既有 LLaMA 块和权重，执行独立 source 编码和目标 SID 解码；不重新预训练或更换基础大模型，不更换 LETTER SID、数据切分、目标任务。\
\
当前方案共享一套 32 层 LLaMA 基座和一套 LoRA，encoder 与 decoder 分别计算；decoder 在第 8、16、24、32 个 block 后通过 512 维 cross-attention 读取逐 token memory。该层位、宽度和共享组合是已确认的项目设计取舍，不应宣称是某篇论文的逐项复现或最优结构。本轮优先修复该方案内的真实执行问题。\
\
准确列出原有部分、新增部分与必要适配：source/target 分离、可见性、位置、cross-attention、训练监督、缓存、保存恢复及生成接口。没有证据和授权，不把 causal encoder、池化/只保留末 token、移除 RoPE、历史重排、改变 cross 层位/宽度/共享方式等研究变化藏在“修缓存”中。\
\
现有完整 embedding 与 LM head 的训练范围必须据 Beauty A′/B 和 ED 实际代码核对。不得擅自新增“只能训练新 SID 行”“通用聊天输出必须逐 token 不变”或“source 中普通文本必须保持原 causal mask”等未经确认的限制；也不能把原有整矩阵训练误报成新增 cross 参数。原资产文件保留不变，不等于下游所有原词表参数必须冻结。\
\
2\. 训练与推荐生成都必须使用 ED\
\
合法历史及已有任务文本形成独立 encoder memory；decoder 仅接收 BOS 和目标前缀，通过 causal self-attention 与 cross-attention 预测四个 SID token 及 EOS。训练监督与生成必须实现同一个条件概率任务，缓存仅复用计算。\
\
本项目选定的 encoder 对所有有效 source 位置双向可见；padding 与未来目标不能进入有效信息通路。目标训练标签、右移、BOS/EOS、loss 分母和温度均需依据实际原协议核对。不得训练时仍用旧拼接 decoder-only、只在推理改名为 ED，或反过来。\
\
共享物理参数与独立编码/解码计算可以同时成立，不要求无必要地复制第二套 7B 权重。\
\
3\. 参数、显存与时间可控\
\
用户已批准原规划约 74.88 小时：训练约 38.49 小时、四次验证约 3.98 小时、五条件生成约 32.20 小时，另有加载、保存和 CPU 评价。原 runner 训练/评价硬限分别为 59/47 小时。沿用这些已批准条件无需重新索取相同许可，但修复后的正式预算必须以最终路径的新实测更新。\
\
原值是旧失败预跑推算，不是新路径保证。报告总参数、唯一参数、可训练参数、各新增模块、优化器状态、显存 allocated/reserved、磁盘及全链时间。参数比较采用 Beauty 自身实际基线词表，不能借用 Instruments 参数量。已报告 cross 模块合计 33,570,816 参数、ED 可训练 323,608,576 参数，请按最终代码重新核实。\
\
修复预跑需要有限预算：根据已有状态、待定位风险和现场资源自主设定合理上限并保存，不额外请求无必要审批；不得无上限搜索，也不得以任意过小预算跳过必要验收。若最终方案确实显著超出已批准资源或改变模型规模，完成其余工作，明确说明差额与原因，不悄悄减少 epoch、用户、验证量或 beam。\
\
四、现有失败事实与待证假设\
\
以下是固定交付记录中的事实，先读实际源码及原始诊断，再确认现场是否变化：\
\
\- 真实 7B 短训、严格加载与训练恢复已有通过范围；生成写出 12 用户 × 五条件 × 20 候选，但原作业随后退出 1，未完成原生成目录的 final 发布。\
\- 79 与 159 token 两个样本 cached/no-cache top-20 均仅交集 12；共同候选归一化分数最大差约 0.1270、0.1085。\
\- 固定相同 projected cross K/V 后差异仍在；固定同一目标前缀的分数差也仍在。当前不能只归因为重复计算 cross K/V 或“近似并列”。\
\- cached 单条与混合 batch 也有差异。当前正式生成主循环实际为单用户 × 20 beams；chunk_users 是持久化分块规模，不能误写成多用户 GPU batch。\
\- 当前 self-attention 由 SDPA 自动选择 backend，cross 已固定 MATH。BF16/autocast 下最终 logits.float() 不等于 FP32 模型前向。\
\- 当前 decoder 显式按 past length 构造位置和 keys <= query 的 mask，未直接使用 is_causal=True。不能未经验证把非方阵 causal mask 的通用陷阱认定为本例根因。\
\- 原诊断只覆盖极少量真实样本，尚无逐层首次分叉定位。\
\
区分已证事实、已排除假设、仍需验证的假设。不能预设一定是 BF16、RoPE、融合 attention、beam 重排或权重共享。诊断脚本正常退出只说明诊断执行结束，不能冒充预跑通过。\
\
五、方法与修复依据\
\
推荐问题的主要依据：\
A. LETTER：固定 SID 后用于下游训练与生成，历史条件下预测下一物品 SID。\
B. TIGER：历史 SID 编码、目标 SID 自回归解码的推荐 ED 先例。\
C. OneRec Technical Report v4 的 point-wise 版本：fully visible encoder、逐 token memory、BOS/SID causal decoder 与 cross-attention。\
D. GRID：架构比较提供研究动机，不保证本项目 LLaMA ED 更优，也不自动形成参数/FLOPs 严格控制。\
E. TokenMinds：推荐领域预训练模型适配 ED 的实例；其 Gemini、CPT、MoE、多未来目标和额外输出不是本轮新增任务。\
\
技术依据：\
F. Rothe 等的共享参数 warm-start seq2seq 和 XC-Cache 的 LLaMA/cross-attention 复用可作为实现参考；它们不是当前推荐性能证据。\
G. 以实际安装的 Transformers 4.31、PyTorch 2.6、PEFT 0.5 和 bitsandbytes 对应版本官方源码核对接口。不可将当前最新版 API 或别的推理框架默认值直接搬入旧环境。\
H. PyTorch 与数值研究表明，不同 batch/sequence 形状及 kernel 路径可使数学等价计算产生浮点差异；固定 seed 和运行确定性不自动保证这些路径一致。这是需要验证的解释方向，不是豁免失败的理由。\
\
无需为每一行工程修补找一篇推荐论文；实际数学语义、官方版本源码、反例和修复后验证可以支撑局部修复。重要结构变化则须有推荐任务上的理由，并遵守授权边界。\
\
六、参考诊断方向，由你按实际证据选择\
\
1\. 建立可重复的同前缀对照\
\
固定同一实际权重、source IDs/mask/position、encoder memory、projected cross K/V、decoder prefix、允许 token 集合和分数定义。先通过固定前缀比较相同条件概率，再研究自由 beam 的分叉；不要让候选前缀先不同后再比较最终 logits。\
\
分别测试同形状重复运行、cached/full-prefix、单条/混批、左/右 padding。将 encoder、cross 投影和 decoder self 路径分离，避免同时变化多项后无法归因。\
\
跨用户泄漏负控优先固定batch形状、位置及本用户输入，仅改变另一用户内容。增删batch成员或改变padding长度带来的kernel、投影及归约差异另行诊断，不能仅凭输出不同就认定发生泄漏。\
\
2\. 定位最早分叉\
\
按必要范围追踪 embedding/norm、Q/K/V 投影、RoPE 前后、对应位置 self K/V、mask、attention 输出、residual/MLP、cross、最终 head 和逐 token log-probability。\
\
记录实际 dtype、shape、stride、cache 长度、位置、kernel/backend、autocast 和相关精度开关。优先回答“差异第一次出现在哪里、该算子的输入是否相同、差异如何传到评分”。不用无差别保存整模型全部激活，保留能够独立复核的最小充分证据。\
\
3\. 建立真正独立的参考计算\
\
可使用受控同 backend、关键算子/层 FP32 重放、小前缀 CPU/offload 参照或独立数学实现。自行选择最有效的路线，不盲目穷举所有精度组合。\
\
说明参考使用的是当前 BF16 数值权重上转 FP32，还是重新加载原始更高精度权重；两者不应混为“同一模型”。仅将已算出的 BF16 logits 转 FP32/FP64，只提高后续评分精度，不能叫高精度前向参考。\
\
整套约 6.8B 参数 FP32 权重本身已超过单张 24 GiB 4090 容量，不能要求直接全模型 float().cuda()。采用有资源依据的分层或卸载方式；两张卡也不自动等于一张统一 48 GiB 显存。\
\
核对实际 RoPE buffer/索引；HF 4.31 曾有的低精度转型后超初始 cache 长度重建问题有特定触发条件，本轮短 source 不构成该问题已经发生的证据。\
\
4\. 依根因实施最小必要修复\
\
若是位置、mask、缓存生命周期、beam parent、状态加载或计分错误，修复语义并回归。\
若是形状/backend/精度敏感性，在证据支撑下固定合理路径或提高必要算子的精度，并重新测时间与显存。\
优先复用现有环境，不因猜测升级整套依赖或引入无关推理框架；确需环境变化时隔离、记录并验证兼容性，不破坏共享环境。\
\
可评估不使用 decoder self-cache、但继续复用 encoder memory/cross K/V 的路径；它只是备选思路，不是预定答案。只有独立证明该路径正确、覆盖批次和 padding 语义、时间仍合理，并将失效路径明确禁用或退役，才能作为正式路径。不能只把 use_cache 设为 False 或删除断言便宣布通过，也不能声称废弃的 cache 路径已修好。\
\
如果 reference 本身有问题，可以有证据地修正验收实现；保留原失败、说明错误来源，以独立验证证明新标准合理，不能倒推一个刚好容纳失败值的阈值。\
\
七、必须保持的推荐训练、生成与评价协议\
\
固定现有资产与实际生效配置：LETTER Beauty SID/tokenizer 及映射、LLaMA revision、数据切分、训练模板/历史截断、四轮样本流、Normal 训练与验证、选模原则、五条件 V2 replay、Prompt0、20 beam 与20候选、逐位置 SID 约束、作者 CCE 和全部16项指标。\
\
原计划数据规模供核对：131,413 条原训练样本；四轮 525,696 次样本呈现；8,214 次更新；每次完整验证44,726条；五条件各22,363名用户。正式规模在本轮通过CPU全量映射/配置核查，不以正式GPU全量运算替代预跑。\
\
保持四个 SID token + EOS 的目标监督、BOS起始、单次正确移位，训练/验证温度0.8与原全词表分母；生成不擅自加入该温度。保持已有 seed、优化器/学习率/有效batch等已确认设置，除非实际证据表明存在实现缺陷；任何修正明确列出，不静默调参。\
\
当前 beam 口径为全词表 log-softmax 后施加原位置约束，包含 EOS 的 token log-probability，按固定在用 HF 4.31 规则归一化。当前长度分母5对应 BOS+四 SID 的 EOS 前 hypothesis 长度。依据实际原件再核实，不改成允许 SID 子集内重新归一化，不替换成完整目录 Trie，不过滤目录外候选来改善指标。\
\
CPU复算必须覆盖真实原始候选和全部应算逐用户指标。已有独立 CCE fixture 若代码与依赖未变可复用，并核实正例、负例、碰撞、重复、目录外及排名分支均被覆盖。短训真实结果没有命中不自动失败；仅全零结果一致也不足以单独证明所有指标分支正确，不能选择更容易命中的用户或改协议来求通过。\
\
八、数值与 beam 验收要求\
\
以“语义正确 + 有依据的数值误差 + 可解释的搜索行为”为完整证据。不得只用 top-20 overlap、只有 loss 下降、只有输出文件数量或只有非作者 PASS 字样。\
\
修复方案和容差只依据计算正确性、误差及资源选择，不利用测试集推荐指标挑选方案、精度、seed或checkpoint。\
\
\- 整数身份、输入、目标、mask/position、用户归属和序列化重载应按其可精确验证的性质检查。未来目标、padding内容及其他用户内容不得进入不应影响的通路。\
\- 浮点对照区分绝对误差、相对误差、逐 token log-probability、序列分数和排名。全词表 logits 的常量平移不改变概率，不能只凭最大 logit 差判结论。\
\- 先确定诊断/校准样本、独立保留样本、参考路径与容差依据，再进行最终验证。包含原失败79/159样本、真实长度范围与必要边界、不同历史/五条件、beam重排、padding和chunk接续。规模由风险决定，禁止只在原两例上调到通过。\
\- 对声称“近似并列”的差异，追踪每个 SID 步的父 beam、被保留/淘汰候选及剪枝分数边界；不能只看最终19/20名的gap。解释当前约0.1的序列分数差属于什么误差来源、是否足以改变非近并列候选。\
\- 使用独立 beam scorer 在同一 logits、相同20-beam剪枝规则下验证EOS、累积分数、父beam和排序。可以用小词表穷举辅助诊断，但普通 beam20是近似搜索，不能错误要求其总与全树精确top20一致。\
\- 容差和近并列处理须能经独立参考及保留样本验证。不得把旧18/20、0.06直接改为12/20、0.13来通过，也不得无依据要求所有不同形状的浮点前向逐bit一致。\
\- 若正式只支持固定单用户生成，明确支持范围并验证该真实路径；其他批形状仍用于检查语义和误差来源，不能将未解决的实质性错误隐藏在“暂不支持”中。\
\- 最终保留的每个生产路径必须已验收；明确列出禁用/退役路径及不能继续作出的声明。仍无法解释、可能影响正式候选与结论的分歧必须阻止相关正式准备通过。\
\
九、最终真实7B预跑和完整闭环\
\
修复与验证由CPU最小测试逐步推进至同一最终快照的真实7B，不以toy模型、mock输出或旧版本通过代替最终实现。\
\
按实际修改范围复核训练前向/反向、合法历史作用、无泄漏、cross/LoRA/embedding/head参与训练、冻结基座未被意外更新、优化器唯一覆盖、checkpoint保存选择及严格重载。零初始化cross输出投影会导致初始Q/K/V梯度为零，不能据第一步下结论；在实际有效更新后核查梯度与权重变化。共享模块的梯度不得被重复计入优化器或错误detach。\
\
验证断点恢复所需的模型、优化器、调度器、RNG、样本/模板游标及必要的待累积梯度；覆盖当前epoch边界可能发生的非整累积点。加载瞬间的保存张量严格对应，续跑轨迹采用有依据的数值检查；报告实际比较的张量/微批范围，不把抽查描述成全量。\
\
最终选中短训状态须由新进程严格重载，完成五条件预跑、分块中断/接续、实际输入记录、20候选协议、CPU复算、独立评分/数值验证。对已通过且完全未受修改影响的证据按对应源码复用；对受影响的依赖链实际重做。\
\
最终原始预跑须真实正常结束、退出码和清收正常、完整性回执及final发布成立。不能将失败作业已落盘的候选、audit-view派生目录或diagnostic退出0冒充成功预跑。最终审查后若再改动关键路径，要复验受影响部分再冻结。\
\
十、正式入口准备与运行规范\
\
只准备正式执行，不提交。用最终快照核实固定源码、配置和资产绑定，刷新实际GPU/磁盘/进程信息；不要永久假定GPU编号与CUDA序号一致。若存在原活跃作业，不误杀或重复提交。\
\
训练与评价阶段必须通过保存的脚本、配置和现有独立runner运行，能脱离SSH/VPN/Codex；持久保存job_id、request、日志、退出状态、阶段结果、恢复信息。检查训练结束到选模、生成、CPU评价及终态的衔接与失败传播，跨阶段同一选中权重。准备和dry-run不能隐式提交。\
\
正式门禁应区分实现就绪、网页二审及后续正式运行授权。本轮修复已经授权，不以缺少新的网页PASS引用阻塞本轮工程工作；同时不得伪造二审PASS或正式授权。按项目现有方式保留本次用户任务原文/授权，不新建反复索取批准的流程。\
\
在线等待真实有界预跑期间按现有规范轻量观察；重新连接先observe原job。不建立永久监视器，不假定Codex关闭后仍在思考。完成本轮后准确说明有无服务器计算继续。\
\
十一、结果分析脚本与未来正式报告顺序\
\
只准备/核查已有分析入口，不提前编造正式实验结果，不启动新的A/A′/B或多seed实验。\
\
正式结果沿用用户要求的叙述顺序：\
1\. 先报告ED Normal，并与Beauty A Normal比较；A′/B参考分别明确标注执行条件与可比边界。\
2\. 分别报告A、A′、B、ED每个Shuffle相对其自身Normal的百分点变化、相对变化与保持率；分母为0时不强算比例。\
3\. 再判断顺序敏感性现象；跨数据集只使用既有合法材料，明确Beauty与Instruments控制条件差异。\
4\. 各模型Shuffle绝对指标差、配对区间及差中差作为补充，不能代替前述基线分析。\
\
保留全精度逐用户数据、SID/item与CCE口径、原配对bootstrap协议及单seed不确定性边界。ED保留位置编码，不能提前称其严格排列不变；短训技术验收不能替代正式推荐效果。Instruments A′仅保留未来可补计划，本轮不跑。\
\
十二、自主推进、修正轮次与真正停止条件\
\
在本轮授权范围内自主定位、实现和验证，收集问题后集中修正。按项目规范区分本轮初始执行和最多三轮任务级集中修正；保留上轮已完成三轮的历史，不伪装清零旧记录，也不把上轮耗尽作为拒绝本轮新授权的理由。不要将单次命令失败、每个文件或每位代理各算一轮；不要通过改任务名称无限续轮。\
\
只有以下情形停止对应依赖链：经有依据排查仍无法解决；达到适用的任务级修正/资源上限仍未通过；缺少必要资产/访问且无法恢复；实际必须突破已批准方法或显著资源边界。停止时具体说明失败证据、已尝试路径、为何不能在范围内解决、影响与需要用户决定的最小事项。其余可独立完成的审查和交付继续完成。\
\
完成全部适用条件后停止本轮，不为了增加测试数量继续无目标运行，不擅自进入正式实验。\
\
十三、内部审核、非作者复核与交付\
\
安排真实非作者审阅者独立读取最终源码、实际配置、失败/修复原始证据和最终预跑结果，并独立复算关键数值、beam语义与指标；记录审阅范围、执行命令/脚本、原始输出、结论及未验证范围。可以使用真实可用的独立代理，不虚构身份或独立性。\
\
内部和非作者必须额外逐项回答用户三个重点：\
(1) 原预训练资产是否保持，哪些是推荐下游结构及必要适配，是否引入额外研究变化？\
(2) 推荐训练和推荐生成是否同时采用同一真实ED数据流？\
(3) 最终新增/总/可训练参数、显存、磁盘、预计训练/验证/五条件生成/总耗时是多少，是否落在已批准的合理范围？\
\
将本轮必要源码、配置、差异、方法依据、修复与验证结果上传到实际所属GitHub研究分支并给固定提交入口；需要下载审核的大材料使用合适的Release资产或既有授权渠道。实际回读发布内容，并验证下载件与受审最终版本一致，不仅返回本地路径。不得把目录入口或PASS摘要当审核包。\
\
实际交付一个完整ZIP，覆盖本轮全部应审事项。至少包含：\
\- 本次任务与授权、方案与修改边界、问题定位及证据链、源码/依赖/生效配置/必要差异；\
\- 原失败和修复后同条件对照、参考实现及版本依据、容差与保留样本设计、真实逐层/逐token/beam证据；\
\- 最终真实7B训练与恢复/严格重载、五条件原始候选、逐用户指标及独立复算；\
\- 参数与资源明细、实测时间和正式预算、脚本与dry-run、内部及非作者原始审核记录；\
\- GitHub固定版本、服务器对应和必要复现说明，相关状态资产按实际审核需要纳入。\
\
完整性按证据覆盖判断，整合去重并无损压缩，不按任意体积/文件数删证据，也不直接装入整个仓库/环境/全部历史。必要原件必须在包内；外链供溯源，不让审阅者另找必需证据。保留未纳入大资产的身份、来源和取得方式；存在实质缺失须如实标明。日志提取注明来源、范围与处理，保存失败原件，不改写历史。\
\
交付前实际解压、CRC、成员哈希、重复/路径安全和凭据检查。提供ZIP文件名、字节数、包外SHA-256、用户可取得的本地路径及可用GitHub固定下载入口；重新下载核对。渠道有真实单文件限制时优先更换能交付同一个完整包的方式，不擅自分卷或多包。\
\
GPT_UPLOAD_REQUIRED标志只说明网页GPT是否还需用户额外上传；无论YES/NO，本轮要求的完整ZIP均必须实际制作并交付。保留服务器原件和回滚所需内容；本轮不清理失败证据、历史审核包或其他工作的文件。\
\
十四、最终返回格式\
\
先给总状态，然后报告：\
1\. 真正定位到的问题；哪些假设被排除、哪些仍未知。\
2\. 最终采用的修复、实际代码差异、推荐/官方依据；与参考建议不同的地方及理由。\
3\. 用户三个重点的逐项结论和具体数值。\
4\. 验收表：数据与信息边界、训练和梯度、保存恢复、数值参考、beam/cache或正式替代路径、真实7B五条件闭环、指标复算、资源与正式入口。\
5\. 原失败与修复后对照，容差依据及独立保留样本结果，不只汇报成功用例。\
6\. 实际预跑规模、累计修正轮次和耗时、剩余问题与未验证范围。\
7\. GitHub固定链接、完整ZIP下载/本地路径/大小/SHA-256、服务器计算及进程状态。\
8\. 正式实验尚未启动；下一步仅待网页GPT二审和后续用户正式启动指令。\
\
逐项如实填写PASS/PARTIAL/BLOCKED等，不预填成功：\
RECOMMENDATION_METHOD_BASIS\
PRETRAINED_ASSETS_AND_CHANGE_SCOPE\
TRAIN_AND_GENERATION_ED_SEMANTICS\
FIXED_ASSETS_DATA_LOSS_AND_NO_LEAKAGE\
TRAINABLE_PARAMETERS_AND_STRICT_RELOAD\
RESUME_AUDIT\
NUMERICAL_REFERENCE_AND_BEAM_AUDIT\
FORMAL_GENERATION_PATH\
RETIRED_OR_UNVERIFIED_PATHS\
FINAL_REAL_7B_PREFLIGHT\
PARAMETER_MEMORY_AND_TIME_BUDGET\
FORMAL_EXECUTION_PLAN_READY\
NONAUTHOR_REVIEW\
GITHUB_PUBLICATION_STATUS\
REVIEW_PACKAGE_DELIVERED\
PRE_FORMAL_READY\
FORMAL_RUN_STARTED: NO\
WEB_SECOND_REVIEW: PENDING\
SERVER_COMPUTE_CONTINUES\
GPT_UPLOAD_REQUIRED\
\
参考原始来源（核对相关章节与实际版本；这些是依据与思路，不是强制实现清单）：\
\
1\. LETTER v2 §3.2：\
https\://arxiv.org/html/2405.07314v2\
作者实现：\
https\://github.com/HonghuiBao2000/LETTER/tree/8d0154e28de37dbb6e24871c508ad8ddb1921cda\
\
2\. TIGER / Recommender Systems with Generative Retrieval §3.2：\
https\://arxiv.org/html/2305.05065v3\
\
3\. OneRec Technical Report v4 §2.2.2–2.3（point-wise版本）：\
https\://arxiv.org/html/2506.13695v4\
\
4\. GRID / Generative Recommendation with Semantic IDs: A Practitioner's Handbook §4.2：\
https\://arxiv.org/html/2507.22224v1\
\
5\. TokenMinds v2 §3.1、§4.1：\
https\://arxiv.org/html/2606.25147v2\
\
6\. Leveraging Pre-trained Checkpoints for Sequence Generation Tasks：\
https\://aclanthology.org/2020.tacl-1.18/\
\
7\. XC-Cache: Cross-Attending to Cached Context for Efficient LLM Inference：\
https\://aclanthology.org/2024.findings-emnlp.896/\
\
8\. Transformers 4.31 LLaMA 与 generation（以在用版本源码为准）：\
https\://huggingface.co/docs/transformers/v4.31.0/en/model_doc/llama\
https\://huggingface.co/docs/transformers/v4.31.0/en/internal/generation_utils\
https\://github.com/huggingface/transformers/blob/v4.31.0/src/transformers/models/llama/modeling_llama.py\
https\://github.com/huggingface/transformers/blob/v4.31.0/src/transformers/generation/beam_search.py\
https\://github.com/huggingface/transformers/blob/v4.31.0/src/transformers/generation/utils.py\
\
9\. PyTorch 2.6 数值、SDPA与复现：\
https\://docs.pytorch.org/docs/2.6/notes/numerical_accuracy.html\
https\://docs.pytorch.org/docs/2.6/generated/torch.nn.functional.scaled_dot_product_attention.html\
https\://docs.pytorch.org/docs/2.6/notes/randomness.html\
https\://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/transformers/attention.cpp\
\
10\. NVIDIA cuBLAS 12.4 reproducibility（对应现场实际工具链核实）：\
https\://docs.nvidia.com/cuda/archive/12.4.0/cublas/index.html#results-reproducibility\
\
11\. Thinking Machines Lab, Defeating Nondeterminism in LLM Inference（数值诊断参考，不直接移植其框架/内核）：\
https\://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/\
\
12\. HF RoPE issue #25681（仅在触发条件吻合时作为线索）：\
https\://github.com/huggingface/transformers/issues/25681\
