# 正式运行入口

正式作业需使用本分支最终部署的只读、完整 commit 命名的快照。固定输入与实现见 [实验说明](README.md)。本轮只验证有界路径与正式请求生成，下一次获明确启动授权后才提交正式作业。正式从固定 LLaMA revision、原 tokenizer 与新的 seed 初始化开始，预跑状态仅用于验收。

## 冻结与启动

从仓库根目录运行 `bash lc_rec/beauty_llama_ed/tools/deploy_snapshot.sh FULL_COMMIT`。该脚本通过既有 Windows OpenSSH 传输精确 Git 字节，在 new-server 验证 SOURCE.sha256，存到 `/data/bwwu/lc-rec/beauty-llama-ed-20261203/releases/FULL_COMMIT`。若同 commit 已部署，保留该快照并在其目录验证 `sha256sum -c --quiet SOURCE.sha256`。解释器、base 权重、Beauty 数据、V2 replay、A/A′/B 的固定结果均沿用服务器原件。索引与数据资产不随部署 tar 重复制。

在 new-server 从该快照根目录生成实际 runner 请求。选择当时真实空闲的 RTX 4090 UUID，设定任务独有且未占用的正式输出根。省略 `--submit` 会打印请求以供检查。

```bash
/usr/bin/python3 -B -m lc_rec.beauty_llama_ed.launch formal \
  --scope formal --stage train --commit "$ED_COMMIT" --gpu "$ED_GPU_UUID" \
  --output "/data/bwwu/lc-rec/beauty-llama-ed-20261203/$ED_FORMAL_RUN" \
  --attempt 1
```

正式启动使用上述命令加 `--submit`。训练 job 终态、进程组清收、完整验证和选模绑定通过后，在同一授权和输出根内以 `--stage evaluation --attempt 1 --submit` 续交生成、CPU 评价及分析。两个阶段依赖顺序执行，各自的硬限适配 runner 的单次 96 小时上限。每次请求绑定源码及配置成员哈希、设备 UUID、解释器、环境和 wall-time。runner 独立于 SSH。`GRID_JOB_ID` 形如 `letter-beauty-v2-ed-${ED_FORMAL_RUN}-formal-train-r1`。提交响应丢失时先查同名请求与原 job，确认原 ID 终态再判断是否恢复。恢复只递增 `--attempt`，保留同一输出根与 commit。launcher 查询所有前序 attempt 的真实进程组和已耗预算，pipeline 按完整 checkpoint 恢复，跳过已校验的阶段及已提交的预测块。

```bash
ED_RUNNER_ROOT=/home/bwwu/grid-audits/sid-extensions-p0
ED_JOB="$ED_RUNNER_ROOT/jobs/letter-beauty-v2-ed-${ED_FORMAL_RUN}-formal-train-r1"
/usr/bin/python3 -I -S -B "$ED_RUNNER_ROOT/scripts/runner-beauty-cbb963fab68c34cc.py" query "$ED_JOB"
tail -n 20 "$ED_JOB/work.log"
```

每 15 分钟检查原 job 的阶段、进度、显存、GPU 归属和存储。train 记录逐更新 loss/grad/LR 与统计。验证在实际 epoch 边界聚合，选择一次全局最低 Normal loss。保存会保留选中 epoch 状态，并原子替换最新可接续状态。独立恢复时重建样本/模板 replay，读回 optimizer、scheduler、cursor 和 pending gradients。在验证尾批 forward 中把最初的两行接在末尾六行后，以六个 genuine rows 对该批的标量 token-mean 加权。

generate 严格复载选中状态，用 32 用户的原子 chunks 写齐五条件，每块均按 manifest 核对。CPU 指标进程关闭 GPU 可见性，校验全部预测并输出 16 项候选与用户矩阵。比较阶段使用实际 A/A′/B 归档矩阵和共同用户重采样。pipeline 只有在各阶段退出和应有产物绑定校验通过后写 `complete.json`。归档包含正式请求、有效值、峰值、训练及恢复日志、选模、完整候选与逐用户指标、bootstrap 复算与版本映射。

## 资源与停止

冻结资源表以 [预算配置](formal_limits.json) 和 [原始实测](evidence/README.md) 对应。单卡使用场景与两张卡分开的设备身份一致。任何泄漏、数据身份/输出绑定错误、状态损坏、非有限 loss/grad、OOM、用卡冲突或存储/时限不足都须保留实际失败证据。阶段失败会传递到 runner；恢复沿用同一协议与权重初始化约定。短窗口 loss 波动、目录外候选多或正式指标不升不单独触发停止。

### 当前预算与准入

按实际 39 个去除每进程首批的训练观测、两个 32 行验证和 12 用户的原始缓存生成块外推，训练约 38.49 h，四次验证约 3.98 h，五条件约 32.20 h，额外读取与分块开销另计，合计约 74.88 单卡小时。CPU 计分与重采样约 91 秒，来自有界候选复算按行扩展及完整历史矩阵 bootstrap fixture。原始计时、长度重加权、假设和磁盘估算保存于本轮资源回执。实际工作盘最低估计 26 GiB，启动预留 28 GiB，运行低于 8 GiB 停止新增写入。

训练实测的高分位加 25% 得 57.54 h，按整小时向上留出 58 h 阶段预算及 59 h runner 限额。按来源长度的最大观测加 25% 得到 45.24 h，向上留出 46 h 生成预算。两项 CPU 各留 10 分钟，以覆盖冷启动、文件校验与 I/O 变化。评价链 runner 限额 47 h。总限额 106 h，全程使用一张独立显卡。第二阶段取得完整训练验收及终态后才进入。估算来自小窗口，不能作为全量吞吐实测。

本轮源于 G2 的 cache/no-cache 验收失败仍待解决。两阶段请求可 dry-run，正式运行准入仍为 NO。
