# 本轮材料准备脚本

`prepare_review.py` 只准备审核树。未执行复制大型资料、打包、上传或读取服务器大状态。

执行前由主控把已筛选的新原件置于 `support/raw-new`，并提供本轮任务原文和真实最终报告。`--status` 不预填通过。脚本会保留旧失败原件和当时源码，把现行源码从精确 Git commit 导出，而非直接打包工作目录。旧 ZIP 不嵌套，新旧 README 分开，旧失败不改为成功。

示例（变量需由主控填实际路径与已冻结 SHA）：

```bash
python3 -B prepare_review.py \
  --git-root /home/addaswsw/recommend-worktrees/shuffle-v2 \
  --source-commit "$FINAL_SOURCE_COMMIT" \
  --old-stage /home/addaswsw/recommend-support/beauty-llama-ed-20261203/review_staging \
  --raw-new "$SUPPORT/raw-new" \
  --nonauthor "$SUPPORT/nonauthor" \
  --nonauthor "$SUPPORT/delivery_audit" \
  --current-task "$SUPPORT/task-original.md" \
  --report "$SUPPORT/FINAL_REPORT.md" \
  --status "$ACTUAL_STATUS" \
  --staged "$SUPPORT/review_staging" --plan-only
```

先看体积构成、必要性和来源；确认后同一命令去掉 `--plan-only` 准备新树。脚本不会修改旧 staging 或删除历史文件。

选中状态按实际新路径调用现有 `tools/export_review_state.py`，产物可放 `raw-new/selected-state/`；保留完整 cross+LoRA 张量和全训练张量清单。若嵌入/head、优化器或完整恢复文件不入包，需在报告解释身份、来源、范围、取得方式与对审核的影响。该提取不是完整重训环境，不得称完整权重已入包。

审核树准备后复用现有 `tools/build_review_zip.py STAGED FINAL_ZIP`，其行为包含：凭据模式检查、路径安全、整字节去重、成员列表、CRC、真实解压、全部逻辑成员尺寸与 SHA-256 复验。新脚本额外对所有文件（包含二进制）跨块扫描凭据模式、拒绝 symlink/cache/环境目录，复制后逐文件哈希并检查未与原件共享 inode。

构建器输出的整体 ZIP SHA-256 置包外。主控应另行发布到 GitHub Release 的单个资产并真实下载，核对下载件字节数、SHA-256 及成员；不能仅用上传退出 0 作为交付完成。

整理时跳过 `__pycache__` 及 `.pyc/.pyo` 运行缓存，并逐路径写入 `evidence/curation-exclusions.json`，`--plan-only` 也展示相同排除记录。缓存原件不删除。该筛选不影响脚本、原始输出、失败或其他必审证据，危险路径、凭据及 symlink 仍会拒绝。

本脚本的语法与 --help 可本地检查，完整生产打包需在最终证据齐全后执行；未执行前不宣称材料或 ZIP 验收已通过。
