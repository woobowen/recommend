# 验证、证据重放与非作者记录

## 现场范围

工作入口为 `/home/addaswsw/recommend`。第一条命令为 `ls -la`，现场有三份 v1.5 规则、原 GRID 材料和已交付 ZIP，`git rev-parse` 确认此目录无 Git 元数据。显式读取了该入口的 AGENTS.md、PROJECT_RULES.md（重点第 9 节）及 REMOTE_EXECUTION.md。实际主工作副本为 `/home/addaswsw/recommend-worktrees/sid-order`，其 Git 共享根由 `git worktree list --porcelain` 定位至 `sid-extensions-p0`。sid-order 工作副本干净但落后。lc-rec 和 sid-extensions-p0 有未跟踪审核输出或缓存，保护原目录，用独立暂存索引制作发布提交。Git origin 是 `https://github.com/woobowen/recommend.git`。

八个相关分支先实查远端头，再只拉取五个落后的相关引用和需要的固定 Git 对象，保留原 checkout。用户指定的历史审计、补件、seed 43/44、LLM V2、我方 GRID 共五项入口均通过固定 Git 对象实际读取。采用 Git 原件内容及 GitHub Release/LFS 取得检查。公开 browser 在部分目录返回错误时，固定本地 Git 对象仍可读。浮动文档链接不用于证明实际版本或运行执行身份。

线上访问只使用既有 Windows OpenSSH `new-server` 和现成账号，读取已定位项目文件与两个 SHA 关键权重。系统包、语言包、工具链和配置新增均为 0。使用现有 Python 3、Git、OpenSSH 与 curl。远端候选以 `gzip -1 -c` 流式读出，只在 WSL 写核查副本。无模型加载、无 GPU/新生成和训练、无大档案重恢复。未切换 SSH、VPN、环境或权限。

## 执行与独立复核

| 执行方 | 直接读取和实际完成 | 可重放记录 |
| --- | --- | --- |
| 主控 | 固定两次 GRID 的原 request/status/argv/有效配置，读取冻结 loader、collator、模型、采集与 evaluator、共同轴、上游源码及正式报告。逐行复核三个 TFRecord 及四组已保存候选。实际读取两模型原件计算 SHA，同时核准各自 SID、相同测试文件、B adapter、base 两分片和候选路径的字节/访问范围。 | [GRID 离线复算](saved-grid-check.json) · [服务器文件证据](server-check.json) |
| 矩阵非作者 | 读取 58 项历史在范围保存指标的固定原件，另读两份新 seed 的 argv/终态/配置/结果/资产，并追溯八个 LLM 的正式条件和 main 参考。锁定六个 seed42 checkpoint 和 14 个缺项。 | [独立报告](matrix-review.md) · [脚本](check_matrix.py) · [输出](matrix-check.txt) |
| GRID 非作者 | 读真实冻结训练、生成、evaluator、注意力及原输入/输出，下载小型真正 Beauty G3 LFS SID 文件，按固定码表全码核对。直接检查传输入口及历史保存限制。 | [独立报告](grid-review.md) · [脚本](check_grid_sources.py) · [输出](grid-source-check.json) |
| LLM 非作者 | 读冻结 vendor、A0/B/ED 等执行链与原始终态/选模，独立检查实际 tokenizer 和目录数据、对全部 A0 保存投影敲定分数、排序与目标。实查公开 B Release 包内 A0 投影清单，19 份文件匹配 SHA 与成员大小。 | [独立报告](llm-review.md) · [脚本](check_llm.py) · [输出](llm-check.json) · [Release Range 核验](llm-release-readback.txt) |

本轮主控修正 1 轮。Round 0 将 Instruments B 五个候选目录误用展示标签，得到五个 FileNotFoundError；固定 LETTER 5200 派生目录也被错误类推为 refit 的 `catalog.json`。Round 1 以冻结 B 正式 `formal-originals/summary.json` 登记的 `normal/shuffle2/shuffle3a/shuffle3b/shuffle4` 重查，五份路径全部可读。5200 目录按实际固定 SID、三分片与运行原映射核对，catalog 是 refit 的独立产物。原记录及正式文件无变更。GRID 非作者根据实测 tensor stride (1,4) 修正只读核查脚本，随后逐元素对比全部通过。报告按非作者复核澄清逐条件哈希、LFS 载荷范围与共享参数。矩阵非作者在开发核查脚本时按保存格式将 main 单元素指标表规范化比较，必需字段、浮点结果和原件身份保持。未执行实验修正或计算重试。

### 脚本使用范围

- 在已有相关 Git 对象的工作副本中运行 `python3 -B /path/to/reuse-20261208/check_matrix.py`，输出去重后的运行计数、缺项及保存指标核对。脚本会读固定提交，不从 checkout 推断历史配置。
- `python3 -B check_grid_sources.py /path/to/repo` 按固定 commits 验证 GRID 原材料。该脚本只下载小型 Beauty SID，容器及元数据解释方式写在源码。
- `python3 -B check_llm.py /path/to/repo` 查看公开原数据与固定源文件。可另加 `--a0-projection /path/to/cpu-review-export-r0` 检查已封存投影。公开同字节成员来自 B Release 的正式 ZIP，以包内路径及 MANIFEST 定位。 [公开 B Release](https://github.com/woobowen/recommend/releases/tag/letter-instruments-llama-b-final-results-review-20261203)
- `check_server_assets.py` 在原项目有权限的服务器运行时，对其明确列出的路径做 stat/read check，并对不超过 8,000,000 B 的文件算 SHA。两个重点 checkpoint 的完整 SHA 另外用 `sha256sum` 对实际路径读取，均与历史清单一致。脚本面向已有授权账号，结果不代表其他登录身份的访问。
- `python3 -B check_saved_grid.py INPUT_DIR SPLIT_DIR --refit-candidates` 复算已保存 GRID 输出。数据别名及来源见 [输入清单](grid-inputs.tsv)，SPLIT_DIR 包含原训练/验证/测试三个子目录。本轮具体覆盖 74,316 行 TFRecord、99,088 个用户条件、990,880 个最终候选、四个原生指标每条件。完整原始 5700 候选与 per-user 文件见本轮单个用户补充 ZIP。程序核压缩容器、原字节 SHA、用户目标和历史、评分浮点与原生 top-k。它复算 native 指标，既有统一 SID/CCE 的全量重放见两套正式结果目录的历史回执。

本轮没有拿到新学弟账号视角或代为执行，公开匿名下载入口实测只代表该取得条件。未重验的大资产包含历史 checkpoint 全件（我方两项精确交付例外）、向量全件和模型基座分片。公开 LFS 原 Beauty SID 已实际取得并核真实载荷。公开 Release 资源一般按 API/HEAD 和既有成员 SHA 重用，B Release 另用 Range 读组织和清单，两类都未批量下载与加载模型。任何后续新前向、训练和采集均按各实验有效输入单独验证。

## 网页二审后的定向复核

修正 GRID 非作者报告的语义层级提交链接。审核脚本按冻结 GRID evaluator 的 `max(1, min(K, total_relevant))` 复算 Recall，并逐位核对每份保存 Top-k 的分数与全候选最高 K 个分数一致。同分候选继续用原保存索引计算指标。 [冻结 GRID evaluator](https://github.com/woobowen/recommend/blob/390df9f508b7dc11eaa57b79a5a91fb5a7f99385/experiments/letter_instruments_grid_normal/native/src/components/eval_metrics.py#L137)

`python3 -B test_check_saved_grid.py` 的五个回归用例通过，覆盖目标重复数大于或小于 K、零命中、截断处同分，以及有序但漏掉更高分的错误 Top-k。从原保存候选重放 best 5200 的 N、best 5700 的 N/S3a/S4，四组共 99,088 条用户条件，所有保存排名检查通过，复算 JSON 与 [原发布验证输出](saved-grid-check.json) 逐字节一致。
