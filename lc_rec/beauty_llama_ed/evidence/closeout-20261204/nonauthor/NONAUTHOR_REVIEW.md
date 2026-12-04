# LETTER Beauty LLaMA ED 收尾非作者复核

复核者为独立代理 `/root/review`。生产控制、模型代码、V2 提取程序与封包由其他执行者修改。受审执行提交为 `00693c7b793a5f2e6528159efe1617155bc36e50`。以下结论针对该源码、直接读取的文件和实测范围。最终网页二审及正式启动授权仍待真实记录。

| 验收项 | 独立核查与结论 |
| --- | --- |
| 研究载荷与预跑证据 | PASS。分别导出原 `d372569b26a377db598d5e6cdc9b57b195e1ca71` 与本轮执行快照，逐成员核字节。331 个本轮导出成员中 322 个与旧快照逐字节一致。差集只有三份说明、预算配置及五份控制代码。直接校验旧 generation、completion 及其 11 个成员，原 7 阶段 exit 0。独立向 new-server 回查原 runner，`SUCCEEDED`、exit 0、清收已验证。旧 runner 的 capture_version 是独立控制标签 `07b591e87d542701766448d6155336752eb1c36e`。实际研究执行由 cwd、清单、phase argv 和 generation 绑定共同指向 d372。 |
| 实际服务器版本和请求 | PASS。对 00693c7b 的 new-server 只读目录执行完整清单校验，清单为 `d138b79c03f424215be46cfe7808cbe0b44e7b1140f8c8a05ca5334806dfe2a5`。独立执行两个真实入口 dry-run，逐条比对 332 个请求输入（含清单），核对精确 cwd、解释器、配置、作用域和时间。两者均报告 `PENDING`，独立输出根在每次演练前后均不存在。另读服务器实际缺授权负例和任务原文 SHA，收尾授权未授权正式实验。 |
| 预算、恢复与工作进程 | PASS。首个训练/评价请求分别为 219,600 / 176,400 秒，子阶段为 216,000 / 172,800 秒，CPU 各 600 秒。总账 396,000 秒，保留 28 GiB 首启、8 GiB 保护及 900 秒约定。独立 fixture 检查多 attempt 墙钟扣减、单独 CPU/模型阶段扣减、缺最终 journal 时用已清收终态还原耗时、余额耗尽、前序仍活跃、评价接受后拒绝再启动训练。以真实隔离 CPU 子进程复核返回码 127、限时 124、磁盘保护 75、完整 checkpoint 保持。 |
| 正式门禁 | PASS。独立 fixture 核当前 production gate 的匹配记录、缺复审/授权、否定授权、错绑 GPU、错误复审依赖、原回执篡改、执行载荷被改及重生成清单后的研究变更。正例有意位于临时目录，只调用校验函数。实际 dispatcher 负例还验证外部同字节配置、接收时 GPU 环境漂移、错绑 selected SHA 的请求在 phase 前被拒。 |
| 两阶段与产物 | PASS。直接读 `test_chain.py`、真实 new-server fixture 请求和原 runner 状态，通过固定 runner 字节在隔离目录复跑 8 例。覆盖丢回执与重复调用、客户端退出、控制器被终止后重新识别原 job、训练 exit 143 及同 ID 系列恢复、缺选模、未验清收、绑定卡暂占、超时、暂停后续提交。另以隔离生产 dispatcher 真路径核对四轮 Normal receipt、真实 runner argv/plan/selection 绑定、训练阶段的独立结束、已提交生成复用、metrics 残目录隔离、CPU 无可见 GPU、整链 receipt 与产物漂移拒绝。 |
| 接续资产及解释器 | PASS。实查 new-server 系统 Python 无 NumPy、torch 或 Transformers。最终持久控制进程显式使用 `/data/bwwu/envs/letter-20261110/bin/python`。已通过冻结快照的原函数复查 base/tokenizer、V2 replay、A/A′/B 输入和两份评价源码身份，独立只读实测约 0.28 s。主控也实查选中状态读取约 3.67 s。固定研究路径的 75.7713 h 是上一轮有界外推，另有本轮小量接续开销和可变的排队时间。 |
| Beauty V2 原件 | PASS。实际来源 22,363 行，原完整 SHA 为 `2e69ea72e47eb978e3d7375c47aa62cd3d3588fa633bdf7b6d1cf7000adc23b2`。实际 12 final、2 calibration（与 final 重合）、8 heldout，共 20 行，新文件 SHA 为 `bb22b8d1ebbcc488d7bebf8c91d5103d34ca2c3997a215253b302a2b0b84e407`，逐原行字节相同。用独立实现和冻结交互、SID 索引、真实五条件预测重推全部 60 条原始及实际输入，包括 target item/SID、原 token、历史 SID 四位边界、排列编号、变化标志、mask、位置及输入哈希。读实际提取程序与结果并重跑验证。同样 20 行的旧错误原件被按缺 10、多 10 拒绝。 |
| 历史限制及说明 | PASS。四个 512 维 cross、四 SID 加 EOS、冻结共享基座/源双向/目标因果、整张 embedding/head 训练、单用户 20 beam 和固定五位置 FP32 decoder 均继承旧执行源码。整张 embedding/head 可更新旧词表行的表示或输出，涉及全部权重矩阵。确认每轮 44,726 个 Normal 验证样本，尾批 6 真行与 2 填充行，旧 A′/B 聚合差异和缺逐行 loss 已披露。40 个 native 对照的完整成对原矩阵未保存，cursor20 完整状态已覆盖，20 套同 logits beam 重放只约束固定输入，5 次更新与零命中只反映有界技术预跑。 |

集成初查发现训练成功到评价收据的 comparison 字段约定冲突，以及子进程退出码 143 的传播缺口，修后由真实隔离 runner 验证。再次复核发现正式管线的预算映射导入遗漏，生产 dispatcher 修正后通过。最终继续确认系统解释器依赖缺口与 worker 对外部配置的校验缺口，冻结 LETTER 解释器并补精确运行时绑定后重新校验。冻结版本复跑了 9 项现有控制测试、8 项固定 runner 链路 fixture 以及新增独立分支覆盖。所有 fixture 标有隔离身份，验证了执行控制、恢复和产物检查，正式模型计算及 22,363 用户×五条件实产出仍是未来正式链的验证范围。

本次报告审查发布候选的源码、服务器实际部署和核心包应纳入的证据。成品 ZIP 与 GitHub Release 的逐字节回读另做实际校验。
