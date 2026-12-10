# LETTER LLaMA 收尾验证

上一轮作业 `ipa-eight-llama-20261209-r0` 的训练和八次评价均退出 0。最后一个 QLU 评价的 PID 为 4012995，旧 runner 在队列 leader 退出后捕获到成员 4013043 并发送 SIGTERM。旧状态仅保存 PID、启动 tick 和任务组归属。该进程在 QLU evaluator 启动约七秒后出现，随后同一组短时间内出现约 32 个进程，历史记录未保存其 PPID 或命令行。

本轮复用历史代码 `bec2ccaab7f4a50793f9f22d7978513fd2dcabae` 和只读 QLU step-2 参数，令未调用 owner shutdown 的 evaluator 再跑一次原生 BF16 20-beam。进程创建调用栈及 runner 的 PID、PPID、命令行和状态显示，PyTorch 2.6.0 的 `torch._inductor.async_compile.AsyncCompile.warm_pool()` 创建 `SubprocPool` PID 4069940，约四秒后派生 32 个 worker。评价完成后，池进程晚于 evaluator 和队列 leader 退出，曾被 PID 1 接管，初次收尾观察时仍是唯一存活成员。新版 runner 等待 0.372 秒，观察其成为僵尸后被回收，没有发信号。这个复现确认了 TorchInductor 编译池的收尾竞态。历史 PID 的精确身份依然缺少直接记录。

在本轮使用的已安装 PyTorch 源码里，`shutdown_compile_workers()` 会调用该池的 `shutdown()`，向控制管道发送关闭消息并等待 `Popen` 子进程。原 IPA 入口未调用这个所有者 API。新入口在 train、resume、evaluate 的整个调用范围结束后关闭已加载的编译池，并在原阶段失败时保留原异常。这里通过 `sys.modules` 查询运行时模块，以免收尾步骤导入它并新建池。runner 同时保留至多三秒的正常退出等待，要求进程组、已见僵尸及未确认成员均清空，超出等待后仍按原有身份检查和 pidfd 流程处理。非零子阶段继续以 `FAILED` 和真实退出码呈现。

## 对照与验收

| 远端作业 | 实际结果 |
|---|---|
| `ipa-bench-lifecycle-normal-r0`、`ipa-bench-lifecycle-failure-r0` | 验证入口误用了当前 Git 的模块名 `run_queue.py`。历史快照仍使用 `queue.py`，两条作业在启动 evaluator 前失败且得到收尾确认。第一次集中修正只更正入口依赖。 |
| `ipa-bench-lifecycle-normal-r1` | 未调用 owner API，真实复现上述收尾竞态。进程自然退出，状态 `SUCCEEDED`，信号数 0，最终检查为空。 |
| `ipa-bench-lifecycle-normal-r2` | 在真实评价路径调用已验证的 owner API，保留 warm pool。父子 trace 记录 evaluator 4071076 创建池 4071148，池在父进程退出前被回收。队列 leader 退出后的第一次扫描已为空，状态 `SUCCEEDED`，信号数 0。 |
| `ipa-bench-lifecycle-failure-r1`、`ipa-bench-lifecycle-failure-r2` | 故意对真实 evaluator 隐藏 CUDA。评价入口在第一个 CUDA 同步处实际失败，队列及 runner 均保留退出码 1，终态 `FAILED`，无需发送信号，终末扫描为空。 |

两次真实评价均使用固定四个验证用户，历史长度为 17、4、18、5，覆盖 Normal、S2、S3a、S3b、S4。每次 20 条实际输入和 400 条候选的序列、未舍入分数、Shuffle 记录、相关性、指标和异常计数均与历史输出一致，复算忽略计时和 allocator 峰值字段。未运行测试集。单独的 WSL CPU fixture 验证了自然回收、超出宽限后的身份限定清理，以及带存活后代的退出码 7。独立启动的同账户进程在三个 fixture 中保持存活。

## 源码与复算

- [Owner 收尾实现](compile_workers.py) 与 [runner 的有界等待和成员追踪](../../../tools/sid-extensions-prep/runner.py)。
- [历史真实评价验证入口](recheck.py)、[版本化部署和原始请求](deploy_recheck.py)、[服务器证据读取与逐文件校验](collect_recheck.py)、[重复计算和断言](verify_recheck.py)。
- 验证路径位于 `/home/bwwu/grid-audits/sid-extensions-p0/jobs/<job_id>`。新版 runner 为 `/home/bwwu/grid-audits/sid-extensions-p0/scripts/runner-d03a91756ae1189e.py`，完整 SHA-256 为 `d03a91756ae1189e7e155d813caf8c080abaac6bc5c74df3b1ae3a6886acc2d6`。旧作业 `ipa-eight-llama-20261209-r0` 的原始终态和产物保留。

[运行证据](evidence/README.md) 包含 runner 请求与回执、原始终态、信号与成员、进程创建栈、历史与复现预测、实际评价配置、已安装 owner 源码摘录及逐项复算。大型只读 checkpoint 留在原服务器位置，路径与内容身份由作业请求固定。
