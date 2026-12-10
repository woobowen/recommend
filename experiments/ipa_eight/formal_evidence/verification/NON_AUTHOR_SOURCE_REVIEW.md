# IPA 正式启动独立复核

审查基于本轮任务提示、`GRID_IPA_Eight_Variants_Research_Design_20261209.md`、原始预跑记录、既有 E 实验记录及本轮正式源码。历史预跑与本轮运行的结论独立计数。

固定执行版本为 `e73fd021ef48fcf033692c18a43312c65c304713`。我在服务器的固定 release 上重新运行了 SHA-256 manifest 全量校验，对回读的 209 个对象逐一比较该 Git commit 的实际 blob，并独立核对版本化 runner 及其部署描述文件。见 `independent-source-deployment.json` 和 `independently-read-server-SOURCE.sha256`。

我直接从 GitHub 固定 commit 回读启动说明、调度器、矩阵、GRID 入口、PU-LLaMA worker 和 runner 六份原文，逐字节核对本地 Git blob，并确认源代码发布时 `wbw-sid-order` 指向该 commit。见 `independent-github-source.json`。

## 矩阵、输入和研究路径

- `history_evidence.py` 依任务顺序从 104 个历史组合独立构建了 73 个正式候选。73 个组合各有两个历史真实 optimizer update 的原始记录、有效配置、逐步数值、参数检查、checkpoint、恢复和原生评价回执。`independent-history-eligibility.json` 保留逐组合定位和检查结果。该复核支持候选资格，正式产物需由正式 run 验证。
- `validation_evidence.py` 在 new-server 上使用原始 GRID 验证 TFRecord/SID 分别重建 Beauty、Instruments、Toys 三套 512 条原生有序验证窗口。重建输出与正式三套 manifest 的完整逐行内容、SID SHA-256 和验证分片 SHA-256 一致。Beauty 与正式 E 已冻结的 512 行和验证分片一致。正式 Beauty 9,600 个排程索引的 SHA-256 也与历史 E 的独立排程复算完全一致。三域轴各关联三个架构 B0，合计九个 B0。新轴记录的全量测试用户数分别为 22,363、27,530、19,412。
- `letter_asset_evidence.py` 直接读取 LETTER 作者原始索引和交互 JSON。实际范围为 9,922 件商品、24,772 名用户。固定验证轴 512 条均匹配其原始用户、倒数第二个目标、对应 SID 和最多 20 件历史。对同一组用户复核倒数第一个目标形成的测试窗口。校验了实际 A0 adapter 二进制 SHA-256、base 配置 SHA-256 和当前两分片大小，分片的完整二进制 SHA-256 承接已有固定核验回执。
- 静态核对 `formal_grid.py`、`formal_grid_freeze.py`、`formal_llama.py`、`formal_llama_worker.py`、`probe.py` 的实际调用。有边界的历史预跑沿用其原入口。GRID 从完整 native `train_rows` 按 seed-42 `torch.randperm` 固定 9,600 个窗口，以每 100 步的 512 条 Normal Recall@5 选择 checkpoint，同分保留最早一步，保留 best 和 step 600 的五条件评价且重合时复用。PU 从 LETTER 已审核 B0 step 8240 起步，384 步分成六段，外部 BF16 Normal Hit@5 选模，五条件测试固定在 best。新增每步奖励/系数计数沿用当前 IPA method 的计算张量。

## 资源、调度和时间

- `independently-observed-e-gpu.log` 直接记录原 E evaluator、父进程、GPU 物理 UUID、进程占用和现有排他 FLOCK。GPU1 的锁由 E 作业调度器及其后代继承，必须由原生命周期自然释放。GPU0 的外部作业与 E 任务没有改动。
- `dispatch_evidence.py` 对实际调度模块替换为合成 GPU 观测，并在本地进行真实 FLOCK 验证。复核 72 个唯一领取、框架 barrier、同框架局部故障边界、两槽动态退补、外部 PID/launcher 间隙、PU 单次准入和阶段 token、GPU1 已有排他锁保护、准入锁下资源复查，以及 GRID 启动前定向 GPU 检查的门控。以 E 已实测的 22,306 MiB 作为合成的本次 BF16 阶段占用，检查六次稳定采样和第一条预测之后才开放恰好一个 GRID，第二个继续等待，以及 +512 MiB 异常保留余量能重新触发合作暂停。具体已运行子情景详见 `independent-dispatch-fixture.json`。
- `forecast_evidence.py` 从历史原始矩阵、独立采样的 E 同路 BF16 全量吞吐和可选的正式更新日志生成条件预测。历史 PU 行的 `formal_wall_hour_*` 是包含训练和一套 best 五条件的整次预算。单次五条件的独立列是 `formal_five_once_hour_*`。预测分别列出训练、验证、测试和总体技术就绪时间。若资源释放或本轮实测尚无依据，日期显式写作相应情景的条件值。

## 现场回读

2026-12-10 01:53:15 America/New_York 重新建立独立 SSH 连接后，原 runner 报告 `ipa-formal-20261210-01` 的 workgroup 仍存活，队列 73 项均为 `PENDING`，实际 GRID GPU 回归也在等待。GPU0 有外部进程，free 13,820 MiB。GPU1 仍由原 E-LLaMA 原生评价占用，free 1,768 MiB，现有排他锁未释放。原 E 已写出 59,882／123,860 条评价结果。此次观察的新增正式 optimizer updates 为 0，有效正式训练监视为 0 分钟。原始查询和独立分析见 `independent-runner-query.json`、`independently-observed-formal.json`、`independent-live-observations.json`。

以上源码部署、资产、受控模拟、固定 GitHub 源码回读和现场调度器存活已完成对应范围的独立复核。GPU 回归、实际优化步、正式验证和评价生成、30 分钟监视均缺少新增运行证据。
