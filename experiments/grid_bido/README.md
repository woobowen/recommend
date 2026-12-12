# GRID 历史双向 Decoder-only

[设计与自审](DESIGN.md) · [论文和官方源码](SOURCES.md) · [预跑与资源](RESULTS.md) · [独立审核及修正](REVIEW.md)

本目录的研究标识为 `grid-bidirectional-history-do-v1`。执行快照为 [30146a36d137314e1391a1fa7ffea67d2bb1fdc3](https://github.com/woobowen/recommend/tree/30146a36d137314e1391a1fa7ffea67d2bb1fdc3/experiments/grid_bido)。所有新模型权重均标记为 engineering-only。正式训练、IPA 和后续机制实验均需另行授权。这里的 B 仅指 DESIGN 中第四格，与更早文档中的实验路线 B 分开使用。

## 真实调用与改动

1. [run.py](run.py) 用 [grid_identity](../ipa_eight/grid_route.py) 验历史 D checkpoint、SID 和全部数据分片，独立读 TFRecord 做轴和截断核对。原生 [launcher](../experiment_e/grid_native/src/utils/launcher_utils.py) 设置 seed 和 Lightning Trainer，使用各域最终生效 YAML，依次实例化 data、model、callbacks、logger、trainer。训练走原 [collate](../experiment_e/grid_native/src/data/loading/components/collate_functions.py) 与 [NextKTokenMasking](../experiment_e/grid_native/src/data/loading/components/label_function.py)，保留窗口、层号和四码监督。没有启动 IPA 的 Route 或训练排程。
2. [model.py](model.py) 继承 DecoderPolicy → SuffixPermutation → [GridDecoderOnly](../ipa_eight/grid_sources/native_decoder.py) → [ProtocolMixin](../experiment_e/grid_native/codex/plan_v1_1/protocol.py)。构造器直接沿用 D，新增普通 Python 身份字段。model_step 仅记 detached loss。forward 经父类 _history、_sequence 在逐行起点 gather 四个状态。full 计算有效块的浮点加性 mask。generate 在整段路径复用 full，在增量路径复用 T5Stack 自身的非方阵 mask 和 [原生 beam helper](../experiment_e/grid_native/codex/sid_order_launch/sid_order_shuffle_model.py)。按完整四码表反查商品只做审计，不影响排序。
3. B 与 D 的有效计算差异仅为历史右边。无效 query 调整为只看自身，解决左补齐整行遮蔽。用逐层不变量和双侧扰动核对其隔离性。原 D 未改，按原类可严格加载历史权重。新 checkpoint 通过 Lightning on_load_checkpoint 核对方法、用途、域及 SID。裸 state_dict 同形，绕过入口自行 load_state_dict 不带这些语义保护。
4. [checks.py](checks.py) 在训练及五条件计时外检查 B 和历史 D。只在 SelfAttention 内用临时 hook 读取权重，再恢复原调用返回结构。T5 4.47 顶层 output_attentions 会访问已移除的 cross-attention。每域实测一个混长 batch 的八层六头、移位、右向桶、扰动、首个 PRED、同前缀缓存、KV 重排及全量候选。逐层检查是定向样本验证。其余所有验证和测试批独立对齐真实历史及标签、逐槽复算。训练期每个微批核 mask、长度和标签范围，每个更新核全部梯度与优化器覆盖。
5. [settings.json](settings.json) 限制预跑。原 D 的正式设置另存 results 下各自 formal-template.yaml，路径为演示占位，run.config 按输出根重绑。未来正式入口为 run.py 的显式 --authorized-formal-b0 分支，必须另配经批准的 runner 任务、超时及资源，不能把当前预跑 request 直接改名。预跑无自动恢复提交，失败先按原 ID 查询。正式训练若中断需核实数据游标和 optimizer 后决定如何恢复。
6. 对照边界详见 [历史 GRID 审核 §3–5](../../docs/research/sid-order/history-audit-20261212/grid/GRID.md)。E/C 递归 reset 的 attention 线性层与偏置表初始化、独立 decoder 坐标及跨栈读取均不同于 D/B。此处保持 D 的 T5 post_init 分布及后置 FF。对两个 ED 架构只复核原件，没有重跑它们。

## 取数与独立运行

使用有权限的 new-server 上已有 GRID 解释器。当前入口 [grid_units.json](../ipa_eight/grid_units.json) 取 grid-{域小写}-decoder-42，配 [grid_axes.json](../ipa_eight/grid_axes.json) 和 [三域原生配置](../ipa_eight/grid_sources/)。每个 results 子目录的 inputs.json 给出数据根、分片、映射及实际校验值。历史权重可由 [grid-assets.csv](../../docs/research/sid-order/history-audit-20261212/report/grid-assets.csv) 按 release、member、SHA-256 恢复。Beauty/Toys 数据按对应 GRID baseline LFS 载荷取得，Instruments 按原生资产记录恢复。上游缺口与访问边界见历史报告。新预跑 checkpoint 只在服务器 result.json 的 best 路径，用外置 external.txt 核 SHA。仓库和审核包支持从原始候选离线复算，未附数据集、训练权重和虚拟环境。

WSL 在 Git 根使用既有 Windows OpenSSH 别名 new-server。若 WSL 未注册 PE 入口，沿用现有包装器经 /init 调相同的 ssh.exe 和 scp.exe，不改系统配置。原运行使用的 WSL 包装器在 .qf-20261212/bin/。部署从固定 Git 对象归档，回读 SHA 并设只读。原 job_id 已占用，以下是调用格式，重跑先另核权限和新身份。只有 pilot 由本轮 server.py 接受。禁止盲目重复提交。

```bash
python3 -B -m experiments.grid_bido.server --help
python3 -B -m experiments.grid_bido.server deploy "$COMMIT" "$RECEIPTS"
python3 -B -m experiments.grid_bido.server pilot "$COMMIT" "$RECEIPTS" --domain "$DOMAIN" --attempt "$ATTEMPT" --gpu "$GPU_UUID"
python3 -B -m experiments.grid_bido.server query "$COMMIT" "$RECEIPTS" --domain "$DOMAIN" --attempt "$ATTEMPT"
bash experiments/grid_bido/receive.sh "$JOB_ID" "$COLLECTED"
```

每个作业的 runner/request.json 提供准确 cwd、解释器、argv、环境、超时和全部输入。独立监督、持久领取和退出见 [runner](../../tools/sid-extensions-prep/runner.py)。提交后复连，短任务按阶段加密检查，长任务默认 15 分钟。结果目录位于 /data/bwwu/grid-bido-20261212/outputs/ 下，job 子目录与 /home/bwwu/grid-audits/sid-extensions-p0/jobs/ 同名。runner 的 artifacts 只统计自身 output 子目录，实际输出另以 REMOTE.sha256、external.txt、模型与结果逐项核对。观察文件是有时间的增量片段，完整原日志为 runner/work.log。gpu.jsonl 的 GPU 行依次为 index、UUID、型号、总量、已用、可用 MiB、利用率百分比，进程行为 UUID、PID、MiB。

## 不启动训练的复算

在 Git 根或审核包还原根执行以下命令。replay 和 budget 仅需 Python 标准库，attest 还用 PyYAML。不要使用 -O 禁用断言。三个输出分别是每域 JSON 行、预算数组及配置差异数组。先验证回执字节，再检查逐行评价，最后读取估算。evidence 对应服务器、离线复算与监控的不同来源。

```bash
cd experiments/grid_bido
python3 -B attest.py
python3 -B replay.py
python3 -B budget.py
```

- historical.py 在还原的历史审核根读取三套实际 D 的配置、历史入口、依赖及训练和补评事件。history 内 training.jsonl、suffix.jsonl 是原件。Toys 的原日志含 Infinity 表示无限加载器，使用 Python JSON 解析器读取，未重写日志。grid-sid-export.json 及 export_sid.py 复用历史审核的无损列目录，未重新量化。
- axis_extract.py 从先前 Postrun Compact 包取已经绑定 SHA 的原生有序测试轴，验证全体后逐字节保留实际预跑覆盖的前 1024 行。每行都有历史内部商品编号及目标。完整原生划分仍在服务器。replay 对测试全部行和前 512 条固定验证行重查历史，另外所有验证行均在运行时与 TFRecord 对照。
- selection.py 和 metric_control.py 是合成 CPU 对照，使用同一服务器解释器、固定 release 根，CUDA_VISIBLE_DEVICES 为空、OMP_NUM_THREADS=2，python -B - 读脚本 stdin。输出见 controls。没有把正例插入预跑、改动数据或用 test 选模。

## 来源与审计覆盖

Beauty 的 grid_axes 来源标签沿用旧 ED seed 43 的 input_provenance。已将全部 549 个文件和 SID 的哈希与本次选用的 **D seed 42** inputs 逐项比较，确系同一轴。Toys 核 480 个、Instruments 核 3 个文件，均保留归档所列范围，Instruments 另核原生映射。Beauty、Toys 的分片清单包含各自 24 个 items 文件。训练初始化没有使用历史 D checkpoint。

在此目录运行 `python3 -B report.py` 会从三套证据重新生成 RESULTS.md 及 attest、replay、budget 三份 JSON。它不会启动模型。attest 会按远端清单校验文件原始字节。若在自动替换行尾的文件系统提取，请保留 ZIP 原始字节。原事件、脚本及 raw 文件没有按 Markdown 样式重排。
