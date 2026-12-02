# LETTER Instruments LLaMA B — 网页 GPT 实验前二审确认

日期：2026-12-01

本文件为网页 GPT 在本次阻塞核查中直接出具的审核确认原文，用于传递此前已经通过的实验前二审结论。它是当前重新确认的审核意见，不是历史聊天消息的逐字导出，不声称存在未经核实的消息 URL，也不代替用户的正式运行授权。

## 对应实验身份

- experiment_id: `letter-instruments-llama-history-attention-seed42`
- run_commit: `6a80a381b867ccfc1faada494edb01af48bedbc2`
- plan_sha256: `aa730d107b9c273d133cc06977f953ef3fb52950eb9b0e6477c66cbb8c2601ea`
- snapshot_manifest_sha256: `6467fb12cb68bcf0dbd3f277f6a1f6cf6e72b66b5b1dd429c5ed1ce26d570143`
- 实验前发布提交: `de36c0c0da23813ec1cbcc79db33d4461bea9343`
- 上一轮实验前审核包: `LETTER_Instruments_LLaMA_B_preformal_review_20261201.zip`
- 上一轮审核包 SHA-256: `4b9e7b42bbfe47e574f0450fb7cf2436d25957afbaf607ab06ad442a499ef766`
- 本轮启动前阻塞审核包: `LETTER_Instruments_LLaMA_B_formal_startup_blocked_20261201.zip`
- 本轮阻塞审核包 SHA-256: `c7557fa4a4ae5e9225d654ad78178493ac2af056931e9879df492cec174ee1d4`

## 审核意见及范围

此前网页 GPT 已完成实验前二次审核，确认 Instruments B 的历史基线、双向注意力方法移植、实际训练与生成配置、Shuffle V2、真实 7B 有界预跑、正式执行计划、非作者审核及发布材料通过验收。本轮重新读取两份审核 ZIP，核实阻塞包整包 SHA-256、全部 220 个成员 CRC、219 项成员哈希、204 项冻结源码哈希；本轮冻结目录含清单共 205 项与此前预审包逐字节一致。通过 GitHub 实际读取固定版本 formal.py、正式执行说明、计划和门禁测试，并确认目标分支 HEAD 与此前发布提交一致。实际计划摘要与此前审定值一致。当前没有发现需要重新进行实验前审核或修改研究实现的实质性变化。

此前用户已在正式启动任务中明确批准执行本实验的完整正式计算链，Codex 应在本地实际用户授权记录中独立保存该授权，不将本文件冒充用户授权。网页 GPT 确认原有实验前 PASS 对上述固定版本与计划继续有效。Codex 可以将此真实审核意见文件保存至本任务持久审核证据位置，记录实际来源、文件路径及 SHA-256，并按现有 formal.py / FORMAL_LAUNCH.md 构建网页审核 JSON 和独立的用户授权 JSON，无需为已经明确批准的同一方案再次请求用户审批或强制要求公开分享聊天链接。不改变固定正式计划和源码，不删除门禁，不伪造来源。

```
WEB_SECOND_REVIEW: PASS
INSTRUMENTS_BASELINE_AUDIT: PASS
INSTRUMENTS_B_IMPLEMENTATION_AUDIT: PASS
REAL_7B_PREFLIGHT: PASS
SHUFFLE_V2_AUDIT: PASS
FORMAL_EXECUTION_PLAN_READY: YES
PRE_FORMAL_READY: YES
ADDITIONAL_PREPARATION_REQUIRED: NO
```

本确认仅适用于上述冻结实验条件。最后已知服务器观测为 2026-12-01 12:54:21 EST，runner=null、phase=null，尚未提交正式作业。GPU 当时空闲，不代表当前实时状态。实验室预约状态未获独立核实；正式启动前按既有规则刷新现场资源、检查已知预约冲突和实际载荷，执行原 gate 及 submit，真实运行后再取得同一 attempt 至少 30 分钟训练健康观察。本文件不声称已经执行正式 gate、提交、训练或运行中审核。
