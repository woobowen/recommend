# 本轮自审

## 执行前检查

在 `/home/addaswsw/recommend` 执行 `ls -la`，确认是工作入口而非 Git 根。显式读取该处三份规范并核对 IPA 工作树内的 AGENTS。工作树起点与实际 GitHub 分支头为 `0ff61ae0a59d927cb91f4d310eca1cd65c864467`。同级 `sid-order` 工作树已有旧的分支检出，因此在已验收分支头的 detached 工作树实施。原先未跟踪的 Python 缓存留在现场。

查看历史矩阵、两条 route、固定排程、optimizer、reference 和原生评价。采用的研究条件、负载选择和范围见[测量方案](../BENCHMARK.md)。检查 new-server 的 4090 设备和使用权后选择空闲 GPU0，另一张卡有外部计算进程。复用既有 SSH、安装环境和 UUID 锁。变更 runner 以固定新文件名部署。

逐项阅读 owner 收尾、pidfd 归属检查、正常等待和原始失败路径。用捕获的历史预测与本轮真实输出独立运行 `verify_recheck.py`，复算回执与作者回执逐字节一致。修正后在 evaluator 仍存活时回收 TorchInductor pool，runner 首次收尾检查为空。

定向回归覆盖四次真实优化器调用的 CPU 语义对照、真实 LLaMA 失败传播、正常退出及有界强制清理，以及调度的共窗与异常接续。合成 fixture 的证据仅用于检查代码机制。

## 运行及结果检查

对终态捕获按清单逐文件校验。从两次作业的原始记录复算共同窗口并逐字节核对派生汇总。另直接复算全部六个单跑锚点前两步，12 条记录中检查的输入轴、loss、梯度检查与历史基线完全一致。混合训练以原始更新时钟和同卡 PID 采样确认三进程共同推进，独立 BF16 评价由原生生成期间的 GRID 更新和 GPU 采样证实。检查 evaluator 使用的是恢复后实际完成的 checkpoint。

R0 的评价进程退出与采样读文件交错，造成 I/O 计数 EACCES。该作业保留实际 FAILED 状态和两个成功子阶段。调整仅处理采样不可读，定向 EACCES fixture 保留其他 PID 证据。R1 执行后确有同样 I/O 缺失场景的观察也保留在资源采样中。外部占用的后续停机发生在 GRID 8 已完成共同窗口、训练保存及 Beauty 恢复验证之后。r1 的任务进程组已空，记录的 TERM 只对应任务自身的 Toys evaluator。

非作者复算见 [终态审核](verification/coordinator/NON_AUTHOR_R0_R1_TERMINAL_REVIEW.md) 和 [原始终态复算](verification/coordinator/independent-r0-r1-check.json)。
