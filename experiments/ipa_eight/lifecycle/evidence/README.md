# LLaMA 生命周期验证的原始记录

- 每个作业目录保存 runner 返回的原始 request、status、cleanup、成员观察与逐文件校验清单。两次正常运行还含原生评价配置、逐用户输出、资源采样、进程创建栈及阶段记录。文件名形如 `<job_id>.submission.json` 的回执记录 detached 接收。
- `historical/` 保存实际复用的上一轮 QLU checkpoint 身份、原始队列串行阶段、旧收尾事件与旧评价输出。权重保持原有只读服务器位置。
- `r0-recheck.py` 和 `r1-recheck.py` 保存两个早期验证入口实际部署的不同字节，以请求输入的地址和 SHA-256 核对。r2 使用同仓目录的 `recheck.py` 和 `compile_workers.py`。`torch-compile-owner-source.txt` 是现场 PyTorch 安装中的关键实现摘录及文件哈希。
- 工作区提交前的请求副本与服务器的 `request.json` 逐字段相同，每作业保留服务器原件。主控独立复算与 `verified-lifecycle.json` 逐字节相同，保留一份。各服务器归档的成员文件完整保留，并逐一复核其 SHA-256 和大小。
- `fixture-*` 和 `compile-owner-fixture.json` 是本地 CPU 合成验证。原生生成结果以远端各作业目录为准。

从仓库根目录复算结果。

```bash
evidence=experiments/ipa_eight/lifecycle/evidence
python3 -B -m experiments.ipa_eight.lifecycle.verify_recheck \
  "$evidence/historical/run/llama-letter-instruments-a0-42/QLU" "$evidence"
```
