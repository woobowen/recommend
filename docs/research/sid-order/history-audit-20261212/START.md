# 从这里读历史审核包

首先打开 [完整报告和逐次结果](README.md)，按问题读 [GRID](grid/GRID.md)、[LLaMA](llama/LLAMA.md)、[证据和文献](report/SOURCES.md)、[自审](report/SELF_REVIEW.md)、[独立复核](review/NONAUTHOR.md)。交付包附 PUBLISHED.json，记录固定 Git 提交、远端 ref 及每个发布文件的回读 SHA。报告提交只表示此次审核版本。

## 查找原件

ZIP 内的 MANIFEST.tsv 用 UTF-8 和制表符，logical 是文中原路径，member 是唯一实际成员，另列原字节数、SHA-256、来源和 Git blob。对每个相同内容只存一份，过长路径映射到 long/。可按 logical 搜索，再直接读 member。若要按原名打开全部文件，将 ZIP 解到 WSL 的一个短路径，在该目录运行以下命令，参数必须为新目录。

```sh
python3 -B restore.py restored
```

[restore.py](restore.py) 逐件核长度和 SHA，恢复独立文件副本。不会运行旧模型或调度脚本。旧 README 中相对链可能指向历史树的范围外文件，按原 commit 寻址。审核正文内部链接对应本次交付。新代码中使用 assert 的校验必须保持 Python 优化关闭。

|路径前缀|含义|
|---|---|
|ed/|SID-Order-Invariance 的 5seed Results/delivery，含按哈希定位的源码、运行记录、控制与环境。|
|do/|grid-decoder-only 的三个相关基线目录和后续补评，原生 Instruments 同权控制也在这里。|
|main/、g3/|分别是原生 Instruments 的基线和追加 seed，及 Beauty 商品轴恢复证据。原件只读。|
|ll/|wbw-lc-rec-shuffle-v2 中选取的正式报告、程序、计划、审查原件与日志。|
|recommend-support/|受审原 export、依赖、原方案和输入、用户矩阵或旧的无损字段投影。原落盘位置在规则目录的同级，路径在包内改用相对根。|
|prior/|既有 GRID 原件与限定字段的摘取，文件来源见 report/intake.json。axes.json 只取旧 independent-readback 的时点、grid_axes 和差异，lfs.json 为本轮 1,031 项指针原文及 Git blob 对。|
|beauty_extra/、instrument_extra/|两份完整旧 Release 中的必要原件及本轮 Instruments B 结构化提取。保留每个预测行的必要字段和全部候选，详见专题。原 ZIP 自身、原大模型、完整环境和全量 TFRecord 无需嵌套。|
|report/、grid/、llama/、review/|本次报告、审核及提取程序、实测输出、独立复核。早期异常见 initial 开头的日志。|

本轮专题源文件、每次配置和原始结果可按 [GRID 资产索引](report/grid-assets.csv)、[单次结果索引](report/grid-values.csv)、[LLaMA 选取清单](report/llama-files.tsv) 反查。联查 [Git 树核验](report/verified-git.json) 和 [本地历史副本对应](report/intake.json)。GitHub 上只发布本轮审核说明、非用户级结果、脚本、检查输出与入口，审核 ZIP 另含必要的原预测、用户轴与选中原件。包中含历史用户编号和序列，供受控复核。

## 验证

从可信的正式 ZIP 解出后，在解压根目录调用 [validate.py](report/validate.py) 并提供原 ZIP 路径。第二个参数可省略，给出时为本轮测试创建一个新目录并执行离线重放。使用 Python 3.12.3、PyYAML 6.0.1 和 NumPy 1.26.4，全部在 CPU 上执行。

```sh
python3 -B report/validate.py /path/to/GRID-LLaMA-Historical-Audit-20261212.zip fresh-check
```

校验器检查所有 CRC、成员与路径、文件长度和 SHA、去重、内部正文链接、79 行条件与 21 个配置及阶段身份、投影与发布记录。离线重放只在新副本运行本轮程序。history.py 会重制两个 CSV，校验器核其字节。其余输出只排除实际运行参数和计时字段，检查结果数据全等。脚本不会连接服务器。依赖外部的步骤（取 Release、Git 与官方源码、读取原存档并投影）已提供实际程序、版本和输出，不纳入离线重放。
