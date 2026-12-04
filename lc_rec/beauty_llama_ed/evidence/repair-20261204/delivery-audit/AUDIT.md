# 独立审查：正式入口、参数、分析及交付准备

审阅者：本轮真实子代理 `/root/delivery_audit`。现场规则来源为 `/home/addaswsw/recommend/AGENTS.md`、`PROJECT_RULES.md`、`REMOTE_EXECUTION.md`，已显式读取。首次命令为规范入口 `ls -la`，确认入口不是源码根。源码读取位置为 `/home/addaswsw/recommend-worktrees/shuffle-v2/lc_rec/beauty_llama_ed`。本记录是本轮只读审查和有限辅助代码验证，不是最终真实 7B 预跑验收。

## 独立发现及处理

1. 起点 `launch.py` 的正式 `--submit` 只验证预算、源码与资源；`pipeline.py` 只验证 scope/env/job_id。文档中的「正式准入 NO」没有相应代码门禁。因此初始入口可绕过网页二审和正式授权。已向主控报告。
2. 应主控指派，在本目录编写 `formal_gate.py`，按项目现有 `beauty_history_attention.formal.gate_records` 的独立原件及精确版本绑定方式补齐门禁。未直接修改生产或 Git。主控自行整合 launcher/pipeline；整合 diff 已只读复看。三个外部记录分开绑定 implementation readiness、网页二审、正式启动授权。真实正式提交前及 pipeline 运行前都必须验证；预跑不调用门禁，dry-run 缺项明确 pending。
3. `test_formal_gate.py` 实际执行 8 项 CPU 测试，原始输出 `gate-tests.stdout`。唯一可通过的完整链是明确标注 SYNTHETIC TEST ONLY 的临时文件，不构成本轮任何批准。拒绝缺网页原件、原件改动、source manifest 改动、正式授权 false 等情况。**本代理是 gate 模块作者，对该模块这些测试属于作者验证，不能称独立非作者 PASS。** 最终整合仍须另一位真实审阅者检查。

## 参数及用户重点的可证范围

`audit_inventory.py` 从旧真实 7B `preflight-r3/training/attempt-2/effective.json` 的 759 项参数元数据逐形状独立计数，另外读取当前 `state.py` 与 Beauty A′/B 实际训练源码和 causal 配置。输入身份、源码身份及输出见 `inventory.stdout`。

| 项目 | 标量数 |
|---|---:|
| Beauty vocab | 32,965 |
| ED 活跃唯一总参数 | 6,799,880,192 |
| ED trainable | 323,608,576 |
| 四层新增 cross | 33,570,816 |
| 每层 cross | 8,392,704 |
| LoRA | 19,988,480 |
| 完整 embedding + LM head | 270,049,280 |
| 冻结 base（排除 trainable 两矩阵） | 6,476,271,616 |
| Beauty A′/B trainable | 290,037,760 |
| Beauty A′/B 活跃逻辑参数 | 6,766,309,376 |

原始 32,000 vocab LLaMA 共 6,738,415,616；Beauty 扩词后 base 共 6,746,320,896。A′/B PEFT 在 Python 中额外保留未使用的 `original_module` 两矩阵副本，按此物理所有权口径为 7,036,358,656；这不应与活跃逻辑容量混用。ED 直接保留一套实际使用的两矩阵，因此新增研究参数是 cross，不能把原已训练的完整 embedding/head 报成新模块。Beauty 实际源码本来就训练整个 `modules_to_save.default` 两矩阵，不存在「只训练新 SID 行」的原协议限制。

FP32 trainable 为 1,294,434,304 bytes，同尺寸 gradients；AdamW 两矩为 2,588,868,608 bytes，加上三者为 5,177,737,216 bytes。此为标量尺寸计算，不含 step scalars、bnb 元数据、allocator、activation、工作区，不能替代最终峰值实测。

上述参数计数绑定旧真实状态且与读取源码一致，本代理未重新加载当前 7B，也未进行 pointer alias GPU 检查。最终源码如改规模，须刷新清单。当前模型实际 encoder/decoder 语义另由主控和负责数值验证的非作者审阅者全面核验；本代理只确认源码明确独立 encode/decode 两次计算、共享 base/LoRA，未把它误读为必须复制两套权重。

## 正式分析入口

`audit_effects.py` 从真实 `comparisons.py` AST 只提取纯 `effects` 函数，用明确合成数组核验 944 行。实际原始输出为 `effects.stdout`。通过范围：先 Normal ED−A，然后 ED−A′/B；每模型每个 Shuffle 对自身 Normal；绝对变化、百分点、相对变化、保持率；零分母为空；配对 CI 为绝对单位；差中差为辅助。没有运行正式 ED 分析、A/A′/B 新实验或 Instruments A′。合成 fixture 不构成正式效果。

原入口把 bootstrap 限定在固定单 seed 模型和已实现 Shuffle 的用户轴变异；报告不能将其解释为多 seed 训练不确定性。ED 保留 RoPE，无依据称严格排列不变。正式叙述仍需先解释 Normal 和自身变化，再判断顺序敏感性，辅助绝对 Shuffle 差和差中差不得替代前两步。

## 交付准备

`prepare_review.py`、`PACKAGING.md` 已交主控。该脚本本次只进行语法、help 与 4 项小 fixture 安全测试（`packaging-tests.stdout`），未复制大型研究资产、未打包、未发布。最终树从精确 Git 快照导出现行源码，旧失败证据和当时源码独立保留；用户任务原文、最终报告与真实状态必须显式提供，避免旧失败被新 README 改写成成功。

所有文件包括二进制均跨块扫描凭据模式，拒绝危险路径、symlink 和环境/cache目录，复制后核 SHA 与独立 inode。现有 `build_review_zip.py` 继续承担 ZIP 成员、CRC、真实解压与全部逻辑成员 hash 检查。只有主控实际构建、上传、下载回读并核同一文件后，才能给 REVIEW_PACKAGE_DELIVERED PASS。本记录不预填此状态。

## 尚未由本代理验证

- 最终真实 7B 修复、逐层数值、beam、padding、保留样本与五条件正常发布；
- 最终新预跑梯度、恢复、严格重载与当前峰值；
- 最终新路径训练/验证/五条件资源外推和正式 59/47 h runner 边界；
- 全部正式依赖现场资产可取得、GitHub 发布和完整 ZIP 下载一致性；
- gate 模块的非作者复核（本代理参与实现，必须另派审阅）。

新增依赖、系统包、工具链、配置修改：本代理均无。未发 GPU 作业，未改生产、Git 或远端数据。

## 最终执行快照的正式入口定向复验

亲自核验服务器只读快照 `d372569b26a377db598d5e6cdc9b57b195e1ca71`，先执行 `sha256sum -c --quiet SOURCE.sha256` 成功，manifest SHA-256 为 `7b1bebb70b6068ddfe02b01cde617c867760cfcbc7f87e5c1d522ab0401a803a`。随后执行保存的 `audit_formal_entries.py`。原始远端结果在 `/data/bwwu/lc-rec/beauty-llama-ed-20261203/formal-entry-audit-d372569b`，下载原件在本目录同名子目录。

- 两个真实 CLI dry-run：train 与 evaluation 均退出 0，各自打印完整实际 request，stderr 均明确门禁 `PENDING`。请求 timeout 为 212,400 / 169,200 秒，即已批准的 59 / 47 小时。该数值核验不代表最终吞吐预算已通过。
- 每阶段分别执行 `launch.request(submit=True)`、`launch.main` 的 trapped `--submit` 和 `pipeline.pipeline` 缺门禁负控，共 6 项。三者均在 `formal_gate` 以明确理由拒绝。
- 测试在进程内把 runner、写 request、资源执行和 Popen 替换成必然报错的陷阱，调用数为 0；没有实际调用 runner submit，目标正式输出根和相应 runner job 均未创建。两个 CLI dry-run本身完全不带 `--submit`。
- 解释器 `/usr/bin/python3`；`torch` 没有导入，GPU 操作为 0。审核仅保存自己的小型记录目录。
- 17 个结果文件已经通过 Windows SCP 取回，另从原目录读取 SHA-256 清单逐文件复验。失败的初始审查脚本因不在源码根导致缺 `sys.path`，stderr 保留；修正仅发生在审核脚本，生产未修改。先前 `5b1af464...` 的相同审核原件也保留。
- `comparisons.py` 仍为 `5590886dd3f59764be9c624b28861ed723e79e7f4636aa3d31a7f93da59e5f3e`，在最终源码上定向复算 944 行合成 effects 再次通过，见 `effects-d372569b.stdout`。不构成任何正式推荐结果。

**结论：最终快照的正式 dry-run 与缺门禁负控 PASS；正式实际运行授权仍未提供、网页二审仍 pending，未启动正式实验。** 门禁模块由本代理提供实现，故此部分属于作者验证；本代理对主控集成的入口进行了独立回读，但不将自身实现测试伪称门禁模块的非作者 PASS。

## 真实子进程失败传播负控

在同一最终 d372569b 快照，另用保存的 `audit_phase_failure.py` 只调用未修改的 `pipeline.start_phase`。明确不存在的 `lc_rec.beauty_llama_ed.__audit_missing_phase__` 由真实 `/usr/bin/python3 -B -m` 子进程执行，`CUDA_VISIBLE_DEVICES=''`。该子进程确实以 1 退出，stderr 原文为 Python `No module named ...`；start_phase 向调用者抛出 `ValueError('phase __audit_missing_phase__ exited 1')`。

原始 `__audit_missing_phase__.json` 保存实际 argv/python/cwd、空 GPU device、30 秒上限、真实 exit_code=1、elapsed=0.1085467291995883 秒及 error。审核目录没有 COMPLETE/completion 标记。`phase-failure-audit-d372569b/` 保留 child stdout/stderr、原始 phase record 与 summary；服务器相同目录已取回并逐文件对照 SHA-256。没有调用 pipeline 整体、runner submit、模型或 GPU。

此项实际跨过 Popen 并等待了真实非零退出，补充前述停在门禁前的负控；仅证明该非零子进程失败传播及原件落盘，不声称 timeout、signal 或正式全链已执行。
