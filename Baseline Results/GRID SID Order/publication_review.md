# 发布时非作者核查

非作者为本任务中独立工作的 Codex `/root/review`。直接读 ECNU 服务器正式阶段、源码和原 shuffle 路径，复核了三份新增 checkpoint 的实际大小及 SHA-256，并逐文件核对了三个归档各 92 个源码文件。检查了 Instruments 双向对照及后缀置换设计。

发现旧 Beauty decoder-only 的 `inputs.json` 没有测试分母字段。导出改用正式记录的实际分母，评测在字段存在时也会交叉核对。置换计数覆盖 loss 和生成两次调用，含 padding 排除，作为应用次数报告。Beauty decoder-only 与 Instruments 双向的权重沿用历史资产入口。当前审核覆盖原件、导出与补充评测源码，尚无补充全量结果供审核。
