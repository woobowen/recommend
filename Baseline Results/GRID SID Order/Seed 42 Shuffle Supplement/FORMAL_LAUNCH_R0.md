# GRID 训练 seed 42 Shuffle 补评启动记录

- 启动时间为 2026-12-08 18:58:56（北京时间）。任务目录为 ECNU-Server 上的 `/home/jcy/GRID_wmh_Qwen_TIGER_20261009/experiments/shuffle_seed42_supplement_20261208/formal-7fed8e2647cc-r0`。
- 固定审核提交为 `7fed8e2647cc9a97e3df6b86593f28c60f9975b0`。部署的十份运行源码和绑定逐文件核对 SHA-256。Bash 入口副本仅将 CRLF 归一为 LF 并通过 `bash -n`。
- G1、G2、G3、G4 分别使用 GPU 0、1、2、3。每组按 S2、S3b 顺序执行。单条件上限 4,200 秒，上一条件通过覆盖和原生检索指标复算后进入下一条件。
- 启动前四张卡均为 6 MiB 且无计算进程，服务器可用磁盘约 544 GiB。第二条独立 SSH 连接确认各组活动。18:59:28 四组均已写出候选，四个进程各占约 494 MiB。
- 正式日志、候选、验证及退出码持续写入模型子目录。跟踪记录见 [launch-r0-observations.txt](launch-r0-observations.txt)。
- G5 和 G6 仍待原保管方提供已记录的冻结资产，尚未启动。
