# GRID IPA 正式执行入口

`formal_grid.py --job-spec JOB.json --out ATTEMPT_DIR` 由正式 supervisor 调用。每个 job 固定 `id`、`family=grid`、`framework`、`dataset`、`seed=42`、`method` 和完整 `source_commit`。attempt 目录通过 `worker.claim` 排他领取，`result.json` 在正式检查与编译池收尾结束后写入。运行中的进度在 `progress.json`，每次 optimizer update 的数值和实际输入在 `updates.jsonl`。

## 输入和训练

三个冻结文件位于 `formal_grid_axes/`。每个文件绑定同一数据集的三个原始 B0、真实 SID 和 TFRecord、512 条 Normal validation、完整测试轴及 9600 个训练窗口的有序索引。Beauty 的验证轴与已公开的 Experiment E 逐项相同。Instruments 与 Toys 从各自原生验证分区读取。三套数据均与独立实现读取的源验证行和文件哈希一致。每个 GRID 实验再次验证活跃加载的 B0、SID、数据分区、训练窗口排程和验证行。

沿用 Experiment E 的原生训练窗口与 seed-42 的 `torch.randperm` 排程。在同一数据集上，三个框架和八种方法共享这份输入排程。每个实验从自身框架的 B0 创建 actor 和冻结的 reference，并独立初始化 optimizer 与候选 RNG。使用既有 IPA `probe.train_update` 的低开销路径，按训练方法执行四位采样或 beam、非法候选处理、整组 credit、actor、reference forward KL 和原生 gold CE。每次记录 ratio 一致性、梯度裁剪、候选有效与重复、完整 SID 命中、reward 分布和系数组稀疏程度。

## 选模与恢复

Normal validation 固定在第 100、200、300、400、500 和 600 次更新。选择最大的 Recall@5，并以最早步处理并列。保留六个候选 checkpoint、原始 B0 记录及 `last.pt`。当最佳步为 600，best 和 last 指向同一套完整评价。否则分别计算 Normal、S2、S3a、S3b 和 S4。每个条件核对全量逐用户记录、原生 beam-10、测试历史和目标顺序、实际分母及四项原生指标的逐用户复算。

`last.pt` 每 25 步保存，包含状态参数、Adam、当前 LR、Python/NumPy/Torch/CUDA 和候选 RNG、累计验证、选模和数据游标。将 `resume_from` 设为最近一份有效 `last.pt` 所在的历史 attempt，由新 attempt 严格检查版本、输入配对、参数、optimizer 和 RNG。异常可能需要重放最后一次持久化后最多 24 步的工作，原始 attempt 记录保留。完整测试条件可根据 checkpoint、轴和原始预测 SHA-256 复用。部分完成的测试条件从该条件开头重放。

监督进程可通过 `ATTEMPT_DIR/pause.request` 在安全边界请求让出 GPU。训练到下一步安全保存并退出。正在验证时先完成本次验证，正在测试时先完成当前条件。暂停的结果标为 `PAUSED`，原状态可接续。TensorFlow 和项目环境沿用已验证解释器。模型计算时期使用既有的 TorchInductor 编译池收尾路径。

## 验证入口

- CPU 生成与复核轴：`CUDA_VISIBLE_DEVICES= python -B -m experiments.ipa_eight.formal_grid_freeze --commit <commit>`。
- 本地静态和评价格 fixture：`python -B -m experiments.ipa_eight.formal_grid_check --commit <commit>`。
- 同一 formal 更新函数的定向 GPU 回归：上述检查增加 `--gpu-out <new-dir>`。真实运行两次 optimizer update、持久化恢复校验、完整 512 条 Normal 验证，以及 8 个真实用户的五条件原生测试。
