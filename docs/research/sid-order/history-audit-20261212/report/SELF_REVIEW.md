# 审核范围、自审及集中修订

2026-12-12，America/New_York。一次性任务。按当前授权完成历史核查、发布和交付。未改模型、配置、原始记录、研究分支归属、前期任务或调度。没有新增实验或新架构设计。

## 范围与现场

- 首条命令 ls -la 核实 /home/addaswsw/recommend 是含 AGENTS.md、PROJECT_RULES.md、REMOTE_EXECUTION.md、既往包与 .audit 工作目录的规则入口，本身无 Git 根。显式读取这三份正式规则并核对实际工作树。所检入口、本机项目目录、支持目录、Windows 下载目录、对应分支树和 Drive 检索未取得 GRID_Research_Handoff_20261212.md，不能据此确认该文件不存在。任务范围和停止点以当前用户指令为准。
- 写入仅限 wbw-sid-order 的 docs/research/sid-order 及其历史审核子目录。依据是同目录的[分工与研究组织](https://github.com/woobowen/recommend/blob/ceaeb62d3d57148b4be7e49c9727213f70ce559a/docs/research/sid-order/README.md)。从该远端提交隔离检出，不覆盖已有工作树。跨分支材料只读，[GRID §2](../grid/GRID.md) 和 [LLaMA 运行表](../llama/LLAMA.md) 区分归档与实际执行。cdd8d1b63da95978cfee26d6f52cc251b91adc1c 到 86642e8f976b09d695827e0092b3229390232593 在原 Beauty DO、causal-beauty、causal-instruments、decoder-instruments、Follow-up 路径无差异，另取后者新增的补充记录。
- 尝试经 Windows OpenSSH 只读查看 new-server 时，/mnt/c/Windows/System32/OpenSSH/ssh.exe 在本地返回 126、Exec format error，未建立连接。未另配凭据、代理、网络或环境。只引用历史服务器记录，不能声称当前存量、GPU、活动作业或可恢复性已现场确认。没有安装系统包、语言包、工具链或改用户配置。

## 直接验证与继承范围

|问题|本次方法、环境与结果|证据上限|
|---|---|---|
|源码是否真实对应|[verify_git.py](verify_git.py) 从固定提交重新读树和对象，比 3,559 条路径、1,209 个不同 Git blob 的 SHA，见 [结果](verified-git.json)。[intake.py](intake.py) 对既有副本或 LFS OID 查字节。三个 LLaMA 部署 export 另按启动哈希和实际 import 核。|归档和实物绑定仍须区别于推断当时所有 import。上游代码与安装二进制分开判断。|
|GRID 实际用了什么|[grid_audit.py](../grid/grid_audit.py) 检 21 组训练、对应验证、预跑和后缀记录，约 1.08 秒。[history.py](history.py) 汇总 79 条、核 21 个 Release 身份及 43 个 seed 42 旧结果，约 0.14 秒。[trace.py](trace.py) 以 --git pub 读取指针并回查 75 条 logger 与终态，约 0.26 秒。字节和记录内同值直接比。|并未从权重重算验证曲线和全量预测。轴检查复用前次独立核对。原生 E 的三个 Instruments 训练配置要结合插值后的 hparams。|
|是否有候选层实证|[独立复核](../review/NONAUTHOR.md)完整读取四个 GRID 用户条件文件。LLaMA 的 [Beauty 直接检查](beauty_sources.py) 最终用时约 29 秒，[Instruments 投影](../llama/project_instruments.py) 约 27 秒。比较原始整数、顺序、行身份、摘要和不降精度的分数。另有 [均值与实现检查](../llama/ll_checks.json) 和 [输入轴](../llama/ll_inputs.json)。|只对明确列出的范围复算。位置、缓存、目标干预和 attention 的模型数值验证均来自历史有界检查，未新测模型。|
|原生基线与替换路线是否重复计数|按 checkpoint 和训练 stage 去重，后缀和原生 Instruments 同权控制分列。Beauty A′ 和 B 读取原生成总记录及逐项 rank，区分 eager 与训练内 efficient。|不从名称推测同权、同轨迹或同域迁移。|
|已有材料是否足够解释|[资料核验](SOURCES.md)按问题读取原文、作者源码、冻结依赖，保留实读位置、版本和适用差异。|论文结果不代替本地数据。由初始化代码推出的是分布规则，没有推算指标损失。|

本地 CPU 为 x86_64，Python 3.12.3，使用已有 PyYAML 6.0.1、NumPy 1.26.4。浮点容差与实际精度分别见两份专题及独立复核。身份核查、选择步号与计数为精确比较。各次实测时长以同名输出文件为准，下载与离线校验另计。

## 发现、修订与原件保护

**初查（round 0）。** 旧版 Git 不支持尝试的 no-lazy-fetch 参数，按树限定目录后批量提取所需对象。早期脚本名称与 Python select 重名，改作 collect_git.py。main 的中文路径使用 core.quotepath=false 读取。脚本 [collect_git.py](collect_git.py)、[extra.py](extra.py) 与 [提取输出](git-extract.log) 为现场取证过程，仅供追溯，需原工作目录、相应树列表和对象库，不能在证据原件上重跑。旧版采集清单范围宽于交付清单，以实际 MANIFEST.tsv、Git blob 复读为准。旧 Release 的 Range 请求返回 501，改用原地址普通 GET，取回完整包后按发布摘要和 CRC 验证。另一次 GitHub API 连通性探测超时，发布以远端 Git ref、树和文件实读为准。

初查训练 CSV 时，纯测试作业无验证列。收集上游记录时部分 .json 实为 LFS 指针，见 [初查日志](initial-scan.log)。试包发现三条跨目录链接少一层，见 [导航诊断](initial-links.log)。该次临时诊断仅供定位，不能视为交付验收。非作者直接复核也发现链接问题，建议补原生成总记录，并澄清答案可见提示和历史。

**第 1 轮集中修订。** 按训练、纯测试明确拆分，保留所有单次结果。LFS 的数据和 SID 走原指针及既有身份，能取得的上游 JSON 取 OID 匹配载荷。修正导航、答案可见范围和外部源码行号，补入两份 Beauty generation.json 及哈希，重新读取十份预测原文。总览复核再核实了各表键名差别，改用域、架构、seed 与配置 SHA 联查，注明 prior/ 只包含权重身份。历史模型和结果无修改。发布和交付验证使用完整门槛，按 [读包说明](../START.md) 重新从空目录恢复。逐次身份、原始数字和复核意见见 [独立报告](../review/NONAUTHOR.md)。发布后远端读取在独立对象目录进行，实际回执随 ZIP 提供，避免在提交前声称已推送。

**既往失败与新结论。** ed/5seed Results/delivery/control/first_round_20261104_preflight 下 T01、T03 的日志因以 list 读取 batch[0].mask 出错，_v2 和正式记录另存。原生 Instruments 的 failed_005511 是 TensorFlow 包元数据查询失败。Beauty DO 的展平、解包和续评接口错误见 GRID §5。以上均不是本次修改，也未充作成功训练证据。LLaMA 先前的执行拒绝、适配、错误轴标签及验证行数字段按原件留存。清单、日志、代码与科学使用逐项分开，历史报告中的时间性结论以当时范围为限。

## 发布前复验

第 1 轮修订后的[内部候选包复验](prepublication-check.json)从空目录解出及恢复 3,889 个逻辑文件，检查 70 处审查正文相对链接、所有成员 CRC、文件哈希、内容去重、资产及生成原件映射。七项 CPU 重放均与保存结果相符，另逐字节复核两个新 CSV。此回执中的内部候选哈希仅绑定发布前测试，最终单包还含回执、发布映射与交付复核，最终大小与包外摘要以实际交付为准。没有第二轮研究修改。
