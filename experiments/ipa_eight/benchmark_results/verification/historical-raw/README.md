# 历史预跑的逐步对照原件

此目录按原 job 和 run 相对路径保存六个代表负载的旧两步更新及有效配置。LLaMA 作业快照为 `bec2ccaab7f4a50793f9f22d7978513fd2dcabae`，GRID 快照为 `60dbe44b584a8912d8fb979e96e6f16281e69673`。另外保留 LETTER 单元的训练排程和 QU 的阶段记录，供诊断性能比较。当前同口径速度基线取自本轮单跑。

可用同目录上级的 `worker/check_historical_parity.py` 对每次新 benchmark 的 run 捕获与此目录复算。派生回执以 `historical-parity-` 开头。
