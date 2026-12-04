"""Render final factual report from preserved raw evidence (no experiment)."""
import json,hashlib,math
from datetime import datetime
from pathlib import Path
s=Path('/home/addaswsw/recommend-support/beauty-ed-repair-20261204')
r=s/'raw-new';run=r/'runs/repair-final-r3';repair=r/'runs/repair-20261204'
def read(p):return json.loads(p.read_text())
t=read(run/'training/complete.json');cal=read(repair/'calibration-r3-audit/summary.json');held=read(run/'heldout/summary.json')
resource=read(run/'resource-envelope.json');caps=read(run/'resource-caps-check.json');done=read(run/'preflight-complete.json')
final=read(r/'runner/letter-beauty-v2-ed-repair-final-r3/readback.json')
metric=read(run/'metrics/summary.json');state=read(run/'selected-state/selected-tensors.json')
nonresource=read(s/'nonauthor/final-resource-independent-review.json')
assert done['status']=='PASS' and final['status']=='SUCCEEDED' and final['exit_code']==0 and final['cleanup_verified']
assert all(x['exit_code']==0 for x in done['phases']) and caps['status']=='PARTIAL'
assert metric['candidates']==1200 and len(held['results'])==40 and len(cal['results'])==10
status={k:'PASS' for k in ('RECOMMENDATION_METHOD_BASIS','PRETRAINED_ASSETS_AND_CHANGE_SCOPE',
 'TRAIN_AND_GENERATION_ED_SEMANTICS','FIXED_ASSETS_DATA_LOSS_AND_NO_LEAKAGE',
 'TRAINABLE_PARAMETERS_AND_STRICT_RELOAD','RESUME_AUDIT','NUMERICAL_REFERENCE_AND_BEAM_AUDIT',
 'FORMAL_GENERATION_PATH','RETIRED_OR_UNVERIFIED_PATHS','FINAL_REAL_7B_PREFLIGHT','NONAUTHOR_REVIEW')}
status.update(PARAMETER_MEMORY_AND_TIME_BUDGET='PARTIAL',FORMAL_EXECUTION_PLAN_READY='PARTIAL',
 PRE_FORMAL_READY='PARTIAL',GITHUB_PUBLICATION_STATUS='PENDING_ACTUAL_PUBLICATION',
 REVIEW_PACKAGE_DELIVERED='PENDING_EXTERNAL_ZIP_AND_DOWNLOAD_VERIFICATION',FORMAL_RUN_STARTED='NO',
 WEB_SECOND_REVIEW='PENDING',SERVER_COMPUTE_CONTINUES='NO',GPT_UPLOAD_REQUIRED='YES')
(s/'final-status.json').write_text(json.dumps(status,indent=2)+'\n')
commit=t['binding']['source_commit']; h=resource['estimate_seconds'];hr=lambda key:h[key]/3600
maxcal=max(x['comparison']['native_hf_fp32']['logprob']['max_abs'] for x in cal['results'])
maxheld=max(x['comparison']['native_hf_fp32']['logprob']['max_abs'] for x in held['results'])
shapes=read(run/'heldout/actual-projected-batch-padding.json')
maxshape=max(x['logprob']['max_abs'] for x in shapes['checks'])
worker=[]
for path in sorted((r/'runner').glob('*/readback.json')):
 d=read(path)
 if d.get('started_at') and d.get('ended_at'):
  worker.append(dict(job_id=d['job_id'],status=d['status'],exit_code=d['exit_code'],
    seconds=(datetime.fromisoformat(d['ended_at'])-datetime.fromisoformat(d['started_at'])).total_seconds(),cleanup_verified=d['cleanup_verified']))
(s/'observations/task-execution-duration.json').write_text(json.dumps(dict(note='Runner wall time, not measured GPU busy time; includes CPU-only diagnostics and failed attempts.',jobs=worker,sum_worker_wall_seconds=math.fsum(x['seconds'] for x in worker)),indent=2)+'\n')
lines='\n'.join(f'| {x["phase"]} | 0 | {x["elapsed_seconds"]:.3f} |' for x in done['phases'])
text=f'''# LETTER–Beauty–LLaMA ED 修复与正式运行前审核（2026-12-04）

**总状态：PARTIAL。真实执行阻塞已修复，最终7B预跑闭环PASS；保守时间预算未落入现有正式限额，不能交付 PRE_FORMAL_READY_PENDING_WEB_REVIEW。正式实验未启动，网页二审待进行。**

## 1. 身份、授权及停止边界

本轮为用户明确授权的一次性修复，不创建长期plan/design文档。规则入口为 `/home/addaswsw/recommend`，实际Git根为 `/home/addaswsw/recommend-worktrees/shuffle-v2`，分支 `wbw-lc-rec-shuffle-v2`。分支依据为用户给定ED固定交付、实际祖先关系和服务器发布记录，不按名字猜归属；发布前远端仍为指定起点 `16309abf4e76ac8949f2e8555072f01a89e4e722`。其他分支、main及同学工作未写入。

最终**执行源码** `{commit}`，服务器只读快照 `/data/bwwu/lc-rec/beauty-llama-ed-20261203/releases/{commit}`。SOURCE清单SHA-256为 `7b1bebb70b6068ddfe02b01cde617c867760cfcbc7f87e5c1d522ab0401a803a`，329个成员实际复核。GitHub固定源码：[执行快照](https://github.com/woobowen/recommend/tree/{commit}/lc_rec/beauty_llama_ed)。后续提交只发布审核说明、原始证据及辅助审核脚本，不改变受审生产路径；发布回读映射单独附于包内。

本轮任务原文在 `requirements-current.md`；旧任务、旧PARTIAL和旧三轮修正保持历史身份。最终预跑job为 `letter-beauty-v2-ed-repair-final-r3`，输出根 `/data/bwwu/lc-rec/beauty-llama-ed-20261203/repair-final-r3`。不提交正式训练或五条件全量GPU评价，不启动A/A′/B、多seed或Instruments A′。

## 2. 真正定位的问题与排除边界

1. **首个数值分叉在首层Q投影，早于RoPE/attention。** 旧选中真实7B状态、固定source/memory/projected K/V和相同20-lane前缀下，embedding与norm输入相同，`layer.0.self.q_proj`的BF16完整/增量形状输出最大差0.015625；K/V同样出现形状相关差异。将同一组BF16数值权重上转FP32重放，该Q差缩至约1.55e-6。这定位了实际算子层级；未确定cuBLAS内部具体kernel，不伪称其内部已被完整证明。
2. 原失败自由beam两个样本top20仅交集12，共同候选归一化分数差约0.12698/0.10847。固定前缀的新逐层诊断中归一化差约0.058824/0.058307，是另一组受控比较，不能混为逐值重现旧差。它证明前缀尚未分叉就存在显著条件概率差异，不能归为近并列。固定同一cross K/V仍有差异，排除“只有重复cross投影”解释；首分叉早于RoPE，也不支持短source触发超2048 RoPE cache重建。未发现具体位置、mask或跨用户beam归属错误；旧self-cache全部行为并未因此获验收。
3. **原验证尾批聚合缺陷。** 44,726条验证的最后6条补2行后，旧代码把8行mean CE乘6，填充行仍进入选模。修复保留8行forward形状，仅计算真正6行的30个监督token。原32行短验证不受该缺陷影响；正式选模的正确性会受修复影响，明确列出，未静默调参。
4. **正式门禁原先只有文字。** 加入真实实施就绪、网页二审和后续正式授权的独立原件绑定；dry-run可PENDING，真实提交和pipeline必须通过。没有伪造二审PASS或正式授权。
5. **独立scorer的错误验收。** 原assert要求CUDA FP32 `/5`与HF Python除法后回写FP32逐bit一致，实际可差1ULP（2.384e-7）。PyTorch2.6官方CUDA源码和stdlib反例证明两种运算顺序。只纠正独立工具：逐步top40未归一化sum/IDs/parents精确相等，分别按两算序精确验证最终score，不改生产、不放宽容差。

## 3. 最终修复及依据

生产入口 `generate.py` 显式使用 `FixedPrefixInference`：每个有效source独立BF16编码；保留原RoPE、32层共享基座与同一LoRA；每个用户20beams，每步执行固定5个目标物理位置，尚未产生的位置填0并被causal mask屏蔽。decoder对现存BF16数值base逐投影临时上转FP32，FP32 norm/QKV/MLP/residual/head/cross，禁TF32；self-attention采用已安装HF4.31显式matmul/softmax公式，cross固定MATH。没有持久复制第二套7B或加载更高精度替代权重。

仅缓存encoder memory和projected cross K/V。decoder self-cache在生产显式拒绝；旧BF16 cache/no-cache、变长FP32 self-cache未获验收并退役，不声称“修好了cache”。非生产诊断类仍可存在，但不得接正式生成入口。固定20lane分组和有效memory裁切使单条/混批/左右padding可分开验证。正式GPU主循环仍是**单用户×20beams**，chunk_users只管理持久化分块。

相对起点的完整diff在 `source/repair-vs-start.diff`（Git中为同目录repair-vs-start.diff）。核心变化为新inference、numerical_audit/policy、独立native reference与beam工具、验证尾批和全量瞬间恢复检查、launch/pipeline门禁及文档。`model.py`、`data.py`、原recipe、V2 replay和指标实现不变。

推荐依据为 [LETTER v2 §3.2](https://arxiv.org/html/2405.07314v2)、[TIGER v3 §3.2](https://arxiv.org/html/2305.05065v3)、[OneRec v4 point-wise §2.2.2–2.3](https://arxiv.org/html/2506.13695v4)。[GRID §4.2](https://arxiv.org/html/2507.22224v1)只支持研究动机，[TokenMinds v2](https://arxiv.org/html/2606.25147v2)是预训练模型适配ED先例；未引入CPT、MoE或多未来目标。[Rothe](https://aclanthology.org/2020.tacl-1.18/)和[XC-Cache](https://aclanthology.org/2024.findings-emnlp.896/)是共享/复用实现参考，不提供本项目推荐性能保证。四个cross层位8/16/24/32、宽512、共享组合是本项目已确认取舍。局部数值修复依据实际反例、[PyTorch2.6数值说明](https://docs.pytorch.org/docs/2.6/notes/numerical_accuracy.html)及已安装HF4.31源码，不逐项冒充论文复现。

## 4. 用户三个重点

**(1) 原资产保持与变化范围。** 固定LLaMA revision `4782ad278652c7c71b72204d462d6d01eaaf7549`、LETTER Beauty SID、split、tokenizer和V2不变，原资产未写入。source/target分离、双向source、causal target、四处cross、独立位置/监督/保存/生成是既定ED下游适配。新增参数仅四个cross；整张embedding/head训练沿用实际Beauty A′/B，不新增“仅SID行可训”或普通文本必须causal等限制。没有改层位、宽度、共享、RoPE、历史顺序、模型规模或目标任务。

**(2) 训练和推荐生成都是真ED。** 合法历史与任务文本进入独立全有效token双向encoder；decoder只接BOS和四SID前缀，因果自注意力加cross预测四SID+EOS。训练只移位一次，温度0.8及全词表分母保持，生成不加温度；beam全词表log-softmax后按位置约束，EOS计分，长度分母5，保留目录外与重复组合。训练仍int8/BF16，生成BF16存储base与FP32decoder，数值执行差异已明确，不改变条件概率任务。

**(3) 参数、显存、磁盘和时间。**

| 参数口径 | 标量数 |
|---|---:|
| Beauty词表 | 32,965 |
| ED总/唯一活动参数（759张量） | 6,799,880,192 |
| ED可训练（470张量） | 323,608,576 |
| 冻结base | 6,476,271,616 |
| cross合计 / 每个 | 33,570,816 / 8,392,704 |
| LoRA | 19,988,480 |
| 全embedding / LM head | 各135,024,640 |
| Beauty A′/B活动逻辑参数 | 6,766,309,376 |
| Beauty A′/B实际PEFT登记唯一参数 | 7,036,358,656 |
| Beauty A′/B可训练 | 290,037,760 |

A′/B额外登记270,049,280个不用的冻结original_module embedding/head副本；ED没有这两个wrapper副本。活动路径增加正好cross的33,570,816，登记物理量反而少236,478,464来自副本差，不能当成研究容量降低。独立求和使用Beauty实际inventory，不借Instruments。

FP32 trainable与同尺寸gradient各1,294,434,304 bytes；AdamW两矩共2,588,868,608 bytes（另有step scalars）。实际GPU总容量25,252,724,736 bytes；训练峰值allocated/reserved为16,417,971,200 /17,618,173,952 bytes。最终生成与持留样本的峰值见各原始receipt：heldout为{held['peak_allocated']:,}/{held['peak_reserved']:,}，校准为{cal['peak_allocated']:,}/{cal['peak_reserved']:,}；单张4090可容纳，无全模型FP32上卡。

| 最终路径外推 | 小时 |
|---|---:|
| 训练 | {hr('train'):.4f} |
| 四次完整验证 | {hr('validation_all_epochs'):.4f} |
| 五条件生成 | {hr('generation_core'):.4f} |
| 加载/保存/生成额外 | {(h['load']+h['serialization']+h['generation_extra'])/3600:.4f} |
| GPU阶段总wall估算 | {hr('gpu_device_time'):.4f} |
| CPU计分+配对分析 | {hr('cpu_metrics_and_pairing'):.4f} |

含CPU约{(h['gpu_device_time']+h['cpu_metrics_and_pairing'])/3600:.4f}小时。GPU阶段相对旧74.88小时约+1.16%，均值未显著膨胀；小窗口不保证正式全量时间。保留原p90/max再加25%方法，训练建议213,579秒=59.3275h，比59h runner多1,179秒；生成建议170,585秒=47.3847h，加两项CPU各600秒为47.7181h，比47h runner多2,585秒。原内部58h/46h也不足该保守包络。**时间/正式准入PARTIAL，不降低余量或悄改限额。** 后续最小决策为批准适配stage/job预算；整小时runner最低约60/48h，若保留原约1h阶段缓冲则建议61/49h并同步内部预算。此为建议，未实施、未提交。

磁盘最小预测27,917,287,424 bytes（26GiB），入口保留30,064,771,072（28GiB）足够；运行8GiB停止新增写入不变。最大实际checkpoint5,178,476,710 bytes（cursor20含pending）；最终latest40为3,883,875,760 bytes。完整selected状态在本包，其余大资产及真实空间见large-state-assets.json和disk.txt。所有估算输入、长度分布、逐批时间、近邻长度映射、保守包络在resource-envelope和独立复算原件中；不把外推写成正式实测。

## 5. 验收与旧失败对照

| 验收项 | 结论和实际范围 |
|---|---|
| 数据/信息边界 | PASS；未变CPU全量映射源码按hash复用，131413原样本、四轮525696呈现、8214更新；完整验证44726；五条件各22363用户。有效source双向，未来target/padding/otheruser负控0，历史对早期decoder有作用。 |
| 训练/梯度 | PASS；逻辑40微批×8行=320呈现、5更新，两次各32行验证；额外cursor21–24连续对照4微批，实际执行44微批。零初始化cross首步QKV梯度可0，后续有效更新各关键梯度非0。289冻结张量全hash未变、470训练张量全hash变化；optimizer唯一覆盖。checkpoint on/off loss及24关键梯度probe一致。 |
| 保存/恢复 | PASS有界范围；新进程cursor20恢复全部470trainable、470pending gradients、470optimizer entries、scheduler/RNG逐值精确；续跑21–24样本/模板/loss及24张量probe精确无残差。不是全模型全续跑轨迹逐bit审计。 |
| 数值独立参考 | PASS；预先冻结budget2.44140625e-4。2校准用户×5条件max全词表logp {maxcal:.12g}；8保留用户×5条件max {maxheld:.12g}；相同形状重复及各prefix未来padding精确。实际mixed projected-cross与单条差max {maxshape:.12g}；未要求不同形状任意前向逐bit一致。 |
| beam/正式替代路径 | PASS；20套真实GPU logits共400有序候选，独立CPU重放5步top40、parent、EOS、未归一化sum、排序；CUDA与HF最终归一化分别精确核其运算顺序。不能把普通beam20当全树精确top20。两端点实际40候选teacher逐token/5对发布分数差max3.3985304437e-7。 |
| 正式支持范围/退役 | PASS；生产单用户20beams、固定5位置无selfcache，仅source/crossKV复用；旧cache没有修好并已拒绝进入生产。其他batch形状用于语义与误差诊断，不作为多用户GPU正式吞吐声明。 |
| 真实7B完整预跑 | PASS；同一最终快照新训练/恢复/严格重载、生成首块退出及新进程接续，原generation/final正常发布；7phase全部exit0，runner最终SUCCEEDED/exit0/cleanup verified，非audit-view或diagnostic替代。 |
| 指标 | PASS协议；全部60真实用户条件行、1200候选、960逐用户指标值独立复算；与CCE/frozen evaluator最大5.55e-17，全部目录外、没有命中，均值全0；2000fixture覆盖真实候选未触发的正例、碰撞、重复与rank。不能用全0一致单独证明指标。 |
| 正式入口/资源 | dry-run和失效传播PASS；预算PARTIAL。59/47限额、28GiB启动/8GiB停止不变；不得正式提交。 |

旧自由beam 12/20与0.1级差原件保留。round2普通FP32 self-cache两例全词表logp差0.000485/0.000758仍超过原预算，未删断言，也没有把阈值改为12/20或0.13。最终用固定5位置、独立native reference与保留集验收替代失效路径；容差依据是预先写入policy的32×64×eps32工程预算，并经参考和保留集检验，不声称严密全网络误差上界。全词表logit常量平移通过log-softmax处理，原件同时保存abs/rms/relativeL2、chosen token、sequence及完整剪枝边界，不只看最终19/20名gap。

## 6. 实际闭环、轮次与未验证范围

| 阶段 | exit | wall秒 |
|---|---:|---:|
{lines}

最终job实际wall区间为{final['started_at']}至{final['ended_at']}；各phase合计{math.fsum(x['elapsed_seconds'] for x in done['phases']):.3f}秒。全部本轮attempt的真实runner wall汇总另附task-execution-duration.json，包含CPU和失败尝试，不冒称GPU busy time。

历史上一轮三轮失败保持原记录，本轮新授权为round0定位+最多三轮集中修正：round1受控FP32路径及初始审核工具；round2纠正reference head、加shape/尾批RNG保护，self-cache数值校准失败；round3固定5位置nativeFP32、退役self-cache，并在同轮有证据纠正独立scorer两种除法算序。没有第四轮研究优化、改seed或测试集搜参。运输收集器的bytes/str join错误保留初始脚本和失败，修正为string join后编码，不涉及模型修正轮次或研究变化。

限制：本轮未做正式训练/完整GPU验证或五条件全轴GPU生成，未证明推荐效果提高；保留RoPE不代表排列不变；单seed配对bootstrap只表示固定模型和扰动下用户轴不确定性。当前epoch20 latest按原协议原子覆盖为cursor40，因此不能离线重新打开同一个epoch20完整optimizer/pending原件，也不提供不存在的hash；其真实读取和全量瞬间恢复检查、续跑原始证据已保留。这不等同于完整训练全轨迹审计。旧self-cache内部kernel未完全定位、未验收，不再作生产声明。

## 7. 内部审核与真实非作者复核

主控 `/root` 是生产修复作者；内部静态语法/接线审查与真实执行分别标识。`/root/independent_review` 独立读原代码、原失败、新生产源码、实际配置和原始输出，亲自重算真实beam、全逐用户指标、参数、恢复轨迹和资源。该代理参与独立reference/scorer工具，未编写生产generate/inference；其工具缺陷和纠正如实记录。`/root/delivery_audit` 独立审查正式入口、Beauty参数及944行合成effects；其编写formal_gate原模块、主控整合，因此其gate测试是作者验证，另由independent_review读gate并跑隔离fixture形成非作者检查。

两阶段正式CLI dry-run均exit0/gatePENDING；六项缺门禁负控在写入/submit前拒绝，runner/write/Popen/resources调用0。另真实CPU缺模块子进程exit1，start_phase保存error/exit/elapsed并向父抛失败，未写COMPLETE。仅为有界控制流fixture，不代替真实7B。原始命令、stdout/stderr、源码hash和下载核对在nonauthor-current内。两代理的最终结论和未验证范围见各REVIEW/AUDIT原文，不能单凭PASS字样判定整个任务。

## 8. 正式分析、交付及最小待决事项

现有comparisons保留顺序：先ED Normal与Beauty A Normal；A′/B明确条件边界；再逐模型Shuffle相对自身Normal的百分点、相对变化和保持率（零分母留空），之后判断顺序敏感性；Shuffle绝对差、配对区间和差中差为补充。逐用户全精度矩阵、SID/item/CCE、PCG64 20261113、5000次配对bootstrap及线性95%区间沿用，不启动新A/A′/B或多seed。

单一完整ZIP采用筛选、来源标注、整字节去重及无损压缩，包含当前任务/授权、执行源码和依赖、全部必要旧失败、新数值/逐层/逐token/beam原件、真实7B恢复/五条件原始候选/逐用户指标/独立复算、资源、正式dry-run、内部和非作者审核。最终完整selected470tensor（含embedding/head）纳入。原LLaMA 13.48GB大资产不入包，其hash/来源和server路径保留；最终latest40 optimizer文件留server，其字节/hash/取得方式在large-state-assets.json。旧selected用于原失败诊断的完整状态仍在server，本包保留其cross+LoRA和全tensor身份及最小充分witness，不冒称全部base/optimizer已捆绑。

交付ZIP预定名 `LETTER_Beauty_LLaMA_ED_repair_review_20261204.zip`，WSL路径 `/home/addaswsw/recommend/LETTER_Beauty_LLaMA_ED_repair_review_20261204.zip`；GitHub单文件Release tag `letter-beauty-llama-ed-repair-review-20261204`。**文档生成时不预填交付成功；GitHub实际回读映射在包内publication-binding，ZIP CRC/真实解压/成员hash/秘密检查及上传后重新下载的整体字节、SHA在包外最终交付回执。** 包内不可能预先认证其自身最终ZIP hash，最终回复给实际值。

服务器本轮真实实验进程已全部终止且清收，无训练或生成继续；其后材料压缩/传输属于交付操作，不是正式计算。新系统包/语言包/工具链均无，全局/共享环境配置无改动。未清理任何失败、历史包或他人文件。

下一步：网页GPT二审，同时明确上述stage/job预算适配；用户后续正式启动指令到来前不提交。当前缺口只是预算准入，未改研究方案，未降低验收。未达到PRE_FORMAL_READY_PENDING_WEB_REVIEW，不以近似均值落在74.88小时附近替代保守限额检查。

## 9. 本文件封包前状态

```text
'''+ '\n'.join(f'{k}: {v}' for k,v in status.items())+'\n```\n'
(s/'FINAL_REPORT.md').write_text(text)
print(json.dumps(dict(status='PARTIAL',report=str(s/'FINAL_REPORT.md'),characters=len(text)),indent=2))
