# Task 2.7 Arena/Crius 官方 Philly 2,000 轮

**完成 2,000/2,000 轮。** 使用官方 Arena 87b09e9109158e351803a940ef089b75d581485a、Philly trace、1,280 张虚拟 GPU、300 秒模拟周期。由 Windows PowerShell 在后台启动 Task 1 的启动器。沿用 CVXPY 预加载、原 Crius、--sched_with_opt 与 --enable_alpa，无 GPU 训练或 profiling。启动器仅增加了指定独立目录、PID 记录和观察模式入参，原版运行未启用观察器。

| 原版模拟器指标 | 数值 |
| --- | --- |
| 已完成作业 | 828 |
| 平均和峰值集群吞吐，原模拟口径混合样本/s | 6,770.595 / 10,994.331 |
| 已完成作业平均 JCT，模拟秒 | 41,647.826 |
| 平均队列时间，模拟秒 | 29.209 |
| 墙钟耗时，秒 | 11,645.6 |

复用了 Task 1 验证函数，确认连续轮次、退出码、五类原生指标文件与 GPU 模块未加载。与历史 100 轮共有前缀的吞吐、完成事件、已完成作业 JCT 及排队逐元素一致。排除 100 轮模拟收尾时为未完成作业追加的队列计时。

[命令和输入哈希](../results/arena_baseline/crius_2000_cpu/run.json) · [原始输出](../results/arena_baseline/crius_2000_cpu) · [后台启动与监测](../results/task2_7/original_process) · [验证](../results/task2_7/original_validation.json)
