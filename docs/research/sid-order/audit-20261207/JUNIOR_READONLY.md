# 学弟及其他维护者材料只读核查

核查日期 2026-12-07（America/New_York）。GitHub 认证 API 实读 11 个活跃分支和 290 条可访问活动记录，并用实际 tag ref 复核 Release 锚点。以 11 月 21 日我方交付的分工、各分支自述、创建／迁移记录、连续研究推送及 Release 交叉认定。范围内的他人分支、共享 main 和历史分支只读。本报告没有发给维护者，也没有改动其分支。

## 分工与固定来源

| 分支 | 本轮基线提交 | 读写范围与证据 |
| --- | --- | --- |
| wbw-grid | e165a2acdb314460f9774bd97a1a695aef5e0ec4 | 我方。原 wbw 同 SHA 续接，后续 GRID 原始运行、恢复和共同目录重拟合均有我方工作与发布链。 |
| wbw-lc-rec | 332b757e0fbf74c4950c420217baca276fad5e1c | 我方。2026-11-08 同源起步；其后 A0/A1、Beauty LETTER 与 G3、V1 等实际 run 及成果由我方整理。 |
| wbw-lc-rec-shuffle-v2 | 029bf12d9746a04d0d108cc4d70a0a3289368f64 | 我方。2026-11-20 起的 V2 连续发布，以及 A′、B、真正 Beauty ED 等运行证据。 |
| wbw-sid-order | b6b8b05341ebbee625f6806c39f791af15b00cb2 | 我方。2026-11-17 建立主题分支，组织 GRID／LETTER 固定证据。 |
| yjc-grid | 6200d5875e264b5e6ec9841cf2cdb3b4a12d71a4 | Jingchen Yin，只读。旧 yinjingchen→yjc 后于 2026-11-08 由 woobowen 按同一 c92e1576 代迁移。之后由 Justin-hub-coder 发布基线、G3 和历史补件，最新 README 亦明确自述。 |
| SID-Order-Invariance | 74911e3ce668e265a8c3e7bc9a3929ae9247f11a | Jingchen Yin，只读。2026-10-12 自共享基线创建，发布五 seed 及 LETTER 小型 TIGER，最新提交仅移除指定的 Qwen Yelp。 |
| sid-semantic-hierarchy | 94a103c7bc81f31cc946afc97b9767d03dbe40a0 | Jingchen Yin，只读。2026-11-17 创建、发布分类与 LLM2Vec；后有共同商品轴 Title＋Categories。 |
| grid-decoder-only | 931a3173037f28b13e4b4be8ff009002b1b31b80 | Jingchen Yin，只读。2026-11-29 由 Justin-hub-coder 创建于当时 main；其训练源码、原件、分阶段记录和三组 checkpoint 发布持续由其负责。 |
| main | 88289d653cef83fc9318f4de8f814a99a6a783fc | 共享，只读。仓库由 woobowen 创建，历史与当前多方发布；本轮其中新增 Instruments 普通 GRID 与 Beauty LETTER 单任务由 Jingchen Yin 负责。 |
| sid-extensions | a2bbdec09eb88f10ea22aed641d389d445039220 | 我方历史 P0，只读冻结。P0 受审内容 84d4533fbdd6b010f54d671b433a9952608911ca。原任务只准备，当前其他分支试验另有各自授权和运行身份。 |
| wmh-grid | 7e943ea9a7d92f16eb10c6c1b27c27761d3f6c20 | 王学长历史材料，只读。woobowen 于 2026-11-08 以原 wmh 同 SHA 代迁移。A800 早期快照、活动所见旧 yjc／yinjingchen／wbw 等退役 refs 不计作活跃分支。 |

证据在包内 `live-branches.json`、`live-activity.json`、`live-releases.json`、`live-tag-refs.tsv`、`fixed-git-manifest.json`。分支 SHA 用于锁定本轮读到的树，实验实际运行通常由无 Git 导出的原 source manifest、请求和配置标识。

## 已交付状态及本轮确实复核的内容

- **yjc-grid**。2026-11-20 的 Y1/Y3 大部分已做。分支当前有实际入口、逐域运行索引、真实小型历史配置、迁移对应、原日志和对照检查。2026-11-22 收尾证明 31 个同源副本中 19 个字节相同，另 12 个只发生根路径迁移。Beauty 的 12,101 个 G3 编号到 ASIN 已补完整，原 G3 未重新训练或替换。Sports 和 Toys 的最初外部商品身份链仍受限。
- **SID-Order-Invariance**。旧 O1–O4 和 O5 主体已有补件。此次从固定 Git 原文跑五 seed 汇总，20 次训练、40 份单次测试、40 行逐 seed 和 8 行均值/样本标准差字段全部一致。20 个模型哈希各不相同，普通模型的三条件复用权重；MLP 每域每 seed 独立训练。20 个 stage hash 与索引一致，5 组源码快照逐文件匹配原清单。源码表明训练与验证无 Shuffle，测试在层级 embedding 查表后按用户、历史位置和 eval seed 2026 抽全部六种或二十四种排列，允许恒等，目标和 padding 见原模型与协议。当前五 seed 研究只覆盖 Normal、S3a、S4 与独立 MLP 的 Normal。
- **SID-Order-Invariance 的 LETTER 小型 TIGER**。Beauty／Instruments／Yelp 三次独立训练均 seed42，最佳步 5200／5400／6500，同域 N/S3a/S4 共用模型。正式分母 22,363／24,772／30,431，保存九份单次测试及实际源码；获准的删除仅涉及 Qwen Yelp 探索分支，LETTER Yelp 保留。该分支较早的 LETTER Llama 三任务记录保留停止过程；最终单任务运行在共享 main。
- **sid-semantic-hierarchy**。旧 H1/H2 已有浮点向量词元轴、24,025 最终逐商品标签、1,203 次最终请求及失败/重试材料。此次实际从冻结标签及 SID 分组重新核 12 行加权纯度／同类商品对指标和两域各三层组成员，UNKNOWN 405／219。六组向量读取的是既有回执，本轮未对原向量重算余弦。Title＋Categories 发布 12 组全精度结果、两域共轴资产、失败与成功代码和权重清单。其获准的历史 CPU 既有复核覆盖已保存向量、12 组节点边等及置换分布，未重新采样置换 RNG。
- **grid-decoder-only**。首发四次独立训练均 seed42，Beauty／Instruments 因果 Encoder＋Decoder 和 Decoder-only 各一次，三种原评价外又各添 S2/S3b。Instruments 再独立训练两次 seed43、Toys 再训练两次 seed42，每次五条件。合计八次训练和四十条正式主矩阵结果。Instruments 原普通双向 checkpoint 的对照与原 baseline 共用模型，另记对照，不再增加训练。原文记录八件最佳权重、按验证 Recall@5 选择、loss/生成两处置换调用、beam10、合法前缀屏蔽关闭及完整 SID 首次命中。预跑失败的旧参数关键词、导入和分片覆盖已经在对应快照保留。
- **main**。Instruments 普通 Qwen GRID 原目录训练 `instruments_grid_qwen_20261125_005542` 有有效配置、固定资产及普通评价。Beauty LETTER 单任务 `letter_beauty_seqrec_batch64_20261122_155523` 从头另训，seed42、最佳 6160、四轮 8212 更新；22,363 用户的 N/S3a/S4 使用一个模型，共 67,089 候选记录。该项与我方原 A 分开。原旧三任务在 2950 步停止，未纳入正式结果。本轮读到了历史全部候选复算回执，未在本只读报告职责中再次运行模型或复算这一候选整包。
- **历史分支**。P0 明文给原工作基线、A800 原生字节和 P0 文档工具三种身份。学长的 A800 冻结审计既已覆盖旧 Shuffle/MLP/attention，不重做完整旧项目。可取得的同名 Parallel 仍自回归，真实历史 Parallel 的 forward/mask/target/loss/generate 尚不能唯一绑定，保留为历史限制。

两份 2026-11-22 Release 小型验收回执实际取回，分别为 1553 字节和 2051 字节，两份 SHA 均与 GitHub API 相符。大型向量、原始 attention 及 checkpoint 只复核发布元数据、固定清单及取得证据，未假定所有读者具备相同访问权限，未重新下载整批大型载荷。

## 交给负责人可执行的剩余清单

| 范围、状态和证据 | 影响 | 负责人及补全动作 | 验收对象 |
| --- | --- | --- | --- |
| **Y2 / yjc-grid Sports 18,357、Toys 11,924**。当前 `GRID baseline/codex/delivery_20261121/`、修正说明的两端迁移副本及有界检索收据分别证明内部轴可用与早期外部 ASIN 桥未取得。历史运行者没有认定原档已经删除。 | 两域能用固定 TFRecord/SID 复现下游。原 Amazon 筛选、排序、转换和跨表示按 ASIN 对齐仍受限。 | Jingchen Yin 令实际上游保管者给原映射、原 Amazon 版本和 sha、过滤及切分转换脚本；绑定到基线资产说明。若只找回一域或一段，按范围标明。 | 用独立 ID 双射校验全商品及行/列；旧分片边界、会话和模型消费范围核对。只有内部映射时继续以固定 TFRecord 为起点。 |
| **Y3 / yjc-grid 三域原普通 ED**。既有 stage、配置、选模、切分和原测试表可取得，`CLOSEOUT_REPORT_20261122.md` 未取得全用户候选率或同期可证署名的独立审核。 | 能复算保存汇总，无法回溯逐用户候选、无效/重复候选率或历史实时审核。 | Jingchen Yin 在已找到的运行档案中检索原 structured 候选、目标轴、过滤和排序；未保存则在历史索引保留缺口。历史人物审核只链接同期真记录。 | 候选若找回，逐域核 `run/ckpt/user/target` 去重键并按旧 evaluator 复算；新前向产生的数据带新 run 身份。 |
| **O5 / SID-Order-Invariance 20 个模型、40 测试**。原源码和实际 checkpoint 入口既已发布。历史收据对 40 个 `full_test_reference` 实际打开显示仅 100 用户×10×4 SID 和十个分数。 | 不能用现存固定样本推出全测试候选、全测试目标或候选过滤比例。逐步 beam 缺口也依旧存在。 | Jingchen Yin 若在原档案另存，补每条件完整候选和目标身份、出束及过滤；现有 4,000 attention 原件在说明保留固定样本闭合范围。 | 独立核全测试分母和目标，固定样本逐条配对，分开候选级复算与 40 条汇总聚合。未保存的完整 beam 轨迹记录为新采集依赖。 |
| **LETTER 小型 TIGER / Beauty、Instruments、Yelp**。三模型、九条保存指标和源码/数据资产清单已发布，`LETTER SID + TIGER/README.md` 明确全量逐候选未保存。 | 固定模型重评可从既有输入和 best 权重启动，全量既有评价只可核保存指标。Beauty／Instruments／Yelp 歧义测试目标分别 46／122／1,306。 | Jingchen Yin 补明确区分公开 LETTER 资产、删除的 Qwen Yelp 探索、原 Llama 旧记录与 main 单任务正式版的当前导航。如果查到历史候选，按既有 SID 计分校验；完整逐步 beam、logits 当时未要求的字段留作新观测。 | README 每个名称可回读对应路径/固定提交，原九行结果和模型 hash 无变化。对碰撞按历史 SID 口径保存。 |
| **H4 / sid-semantic-hierarchy 分类与六组 LLM2Vec**。当前 `delivery/README.md` 及模型收据已有真实依赖和版本；Meta 基座访问依复现者授权。节点级现存证据和逐标签复算已足。 | 从既有标签/向量可审存量，从固定模型重新编码/分类取决于使用者获取相应不同底座的许可。 | Jingchen Yin 保留固定版本、tokenizer、MNTP 与 supervised 权重角色和获取步骤；对特定复现者核许可/对象存在，必要时收据仅记访问结果。 | 分别核两套 base/revision/tokenizer；当前 `verify_hierarchy_delivery.py` 输出 label/group 与历史向量回执，不当作向量重算。 |
| **Title＋Categories / sid-semantic-hierarchy**。当前固定提交 94a103c 包含正文，实际 tag `sid-title-categories-20261127` 为 371b4498，其 tag tree 无本实验 README。既有前置非作者与当前发布者自检有不同角色。 | 按 tag checkout 仍可下载发布附件，源码正文要用后续固定 Git 提交；发布阶段缺新的独立复核记录。 | Jingchen Yin 在现有 reproduction 与 Release 正文补可读源码固定入口和 tag/载荷对应；如安排发布独立审核，给审核者实读原向量必审片段、原失败与 12 组原结果。 | 按 tag 可取对应压缩件，按固定提交可读真实 run/source，校验 manifest；证明 10,611 原 SID→筛选到 9,922，不引用我方同轴新拟合模型。 |
| **grid-decoder-only 首发及 Follow-up**。两份 audit 明确只持久化汇总指标和置换计数；可读源码、有效配置、资产收据和独立审核已存在。 | 可核八模型×五测试；逐用户候选、分数、目标对齐和 beam 淘汰只能从新采集取得，旧实验汇总可继续使用。 | Jingchen Yin 若仍有旧原文件，先登记 `run/ckpt/user/target` 路径与身份；若没有继续如实说明。新增诊断时用新 job，保留一致的五条件轴和原有前缀设置。 | 任一原模型的五条件映射到同一最佳 checkpoint，各域 22,363／27,530／19,412，Instruments 两个训练 seed 和两种架构各自明确。 |
| **共享 main / Instruments 普通 GRID 与 Beauty LETTER Llama**。`instruments-grid-baseline-20261125` tag 为 563dc50，Instruments 正文首次出现在 bc6176d。Beauty Release tag 为 bc6176d，Beauty 正文首次出现在 88289d6。Beauty 的优化器等续训状态只按原说明在服务器，未公开；Instruments 历史独立证据不替代本次作者自审。 | Release 资产定位与源码版本可能被误用；精确恢复 Beauty 原训练的外部权重与状态待获准取得。 | Jingchen Yin 文档交给 main 共同维护人。发布描述分别补上正文固定提交与历史 launch，列可取得的精确续训状态和验收范围；共享 main 写入仍按用户明确授权。 | 从两个 Release 页面分别取资产，并用对应固定提交读真实源码及有效配置。核 Beauty 正式训练并非 2950 步旧训练继续，三条件共享 6160；Instruments 双向对照指回普通 ED 原模型。 |
| **wmh-grid / sid-extensions 历史冻结**。旧观察与异步输出已由 A800/P0 查过，真 Parallel 的原始算法正文及旧 attention producer 无唯一绑定。 | 不作为当前标准四种 Shuffle 的训练与比较；缺件阻碍历史算法因果解释。 | 王学长或原材料保管者若提供完整项目及原记录，先固定来源，再按资料身份评估是否补独立历史引用，保留冻结分支。 | 原并行结构有完整正反例、mask/目标/loss/候选路径的明确可审源码；否则保留未知。 |

上表仅对已读材料给工程补件建议。后续模型前向、注意力采集或新评估属于新的研究授权。本报告自身属于本轮事后核查。其引用的近期开源分支与 Release 中的旧补件保留原时间和审核性质。

## 可移交的复核输入

`check_saved_evidence.py` 在独立临时目录中执行原五 seed 汇总脚本和原分类校验器，输出 `saved-evidence-validation.json`。`fixed-git/` 保存选定原字节，`fixed-git-manifest.json` 给出每项固定 commit、路径、大小与 hash。大型 Release 资产的公开尺寸和 digest 见 `live-releases.json`。2026-11-22 的两份独立/交付回执见 `release-spotcheck/`，本轮取回不改变该历史审查日期。
