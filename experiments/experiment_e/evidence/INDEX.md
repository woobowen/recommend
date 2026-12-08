# 审核证据入口

实验方案和正式配置在上一层 README、GRID 和 LLaMA JSON 配置，实际验收在 RESULTS。以下文件为原始执行、来源记录或明示的派生复算材料。

| 需要核查的问题 | 包内原件 |
| --- | --- |
| 冻结 GRID 权重、源码、数据和路径 | 上一层 grid_assets、grid_native 中的生效配置和 manifest、grid-input 的精确 Range 取得记录与实际 549 文件 CPU 报告 |
| 冻结 LLaMA A0 step 8240、完整 tokenizer/LoRA/embedding/head、数据分割 | 上一层 llama_assets、llama_native/SOURCES、llama-b0-originals 和 llama-cpu-data-collator |
| 相对旧流程的受审改动 | 上一层 objective、train、grid_route、llama_route，source-diffs 含运行轮次和正式入口的差异 |
| 候选、奖励、梯度、KL、更新和停止 | grid-r2 和 llama-r2 的 output/train-0，含每组实际候选、old logp、支持、奖励/优势、三个 loss、分支探针及 optimizer 状态实配；check-objective 为独立数学范围的 CPU 回归 |
| 原始修正与失败 | llama-r0、llama-r1、两份 stopped/receipt、width5 coupling 和 quantizer 记录，grid-input 有前次传输/版本元数据失败 |
| 资源与主机竞争 | 每份作业的 preflight_gpu、gpu.jsonl、输出 stages.jsonl、capacity-sync、原始 start/end 和派生 summaries |
| 保存与重载、实际五条件 | 每份 probe 的 reload 与 evaluation 目录、runner status 的 checkpoint manifest 和每条件的逐用户候选/指标 |
| 非作者复核 | independent-review，原始记录来源及复算范围；原作者的补充 fixture 各自标明 |
| 独立启动、防重与错误 | 原样 reused-runner 与 96 h 版单行差异，部署/作业 request/accepted/status/cleanup 和独立 guard smoke |

日志里的服务器时间使用 UTC。报告中的观察时点用 EST。JSONL 为原输出，summary 为复算产物。B0 权重、完整训练数据和预跑 checkpoint 留在已登记的原服务位置。服务器 checkpoint 清单含实际文件字节数和 SHA-256。大资产取得方式随配置、源清单和路径记录一并提供。
