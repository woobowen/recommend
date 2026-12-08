# G6 源码复核与验证边界

主控在实现作者以外直接检查了 `v2/implementation/shuffle.diff`、`shuffle.py`、`evaluate_g6.py`、`g6-plan.json` 及原 `v2/original/shuffle.py`，并用后者作为独立的历史模式基准运行 `python -B v2/implementation/test_v2.py v2/original/shuffle.py`。测试覆盖 25,700 个合成坐标，原 Normal、S3a、S4 一致，S3b 与 S3a 复用同一宽度的相对排列。两档新模式各有恒等项，添加两位排列目录未改变历史位宽的随机键。

入口直接检查 best 步数和 SHA-256，严格加载并比较状态哈希。候选钩子保存测试全局行、目标、原排序、位模式、原历史与排列。审核范围为源码和 CPU 测试。原 best、重拟合 SID 及正式 bound 原件尚不可读，实际有效配置、原件绑定、测试运行、开关一致性和本机预算均待审核。有界运行及正式运行均未启动。
