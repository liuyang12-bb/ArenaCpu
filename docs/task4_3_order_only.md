# Task 4.3 补充对照 OrderOnly

本对照在主实验冻结后追加，只用于解释性能来源。它不参与开发选型，不改变主检验，也没有新增测试窗口。使用[原主窗](task4_3_sources.md)的 4601 到 4608 号种子，每窗 320 个作业，共 2,560 个。各窗单卡初始请求占 30%，名义压力 3 倍，128 张卡，每卡 6 核及 62.5 GB 缓存预算。提交时钟从 300 秒起算。所有作业均运行至完成。

## 唯一修改

以 Arena-Share 为起点。直接复用 Task 4.2 的 `task4_2_priority.adapter`，将其接到只读的作业信息上。仅在原生 `_pending_jobs_restart_trial` 调用之前，且等待作业多于一个时调整 `decision_queue`。保留每个正在借用资源的作业的位置。把相邻的同类等待作业作为一段，阻塞者和普通等待作业分别处理，段内稳定升序排列。同分时保持原顺序。

每个等待作业的排序值为剩余样本数除以单卡参考吞吐量。分子取当前迭代账本的剩余迭代量乘批量，分母取以下两项的最小值。

1. 当前集群支持的卡型中，单卡 GPU 表速率的最大值。
2. 该作业的 k 乘以其主机模板在 6 核、62.5 GB 下的数据供给系数，再除以原请求卡数。

排序值只用决策当时可见的作业状态。新作业排序、放置、迁移、重启搜索、升级、检查点开销和其他队列操作都由原 Share 路径处理。CPU 和缓存仍按节点内实际使用的 GPU 比例共享，不调用主动分配器、LP、卡数转移或让卡机制。后续资源占用和动作可以因队列顺序而改变。

## 校验和比较

冻结控制文件、输入、代码及本文的哈希，读取相同的主窗输入。复用 Share 执行与资源审计，核对每次重启机会、等待集合、各作业排序分数、分段边界、借用资源作业的位置、排序结果和队列变更数。逐轮复核物理卡槽、重配扣费、主机和 GPU 配额、吞吐量与作业进度。原始执行清单保留 `policy=share` 和 `execution_policy=share` 以接受原生审计，另用 `variant=order_only` 和独立目录标明干预。

待主组与补充组的审计均完成后才执行配对比较。整体主指标为所有作业平均 JCT 降幅，辅以 P95、平均排队、胜负窗口数和受损作业数。沿用主组的 5,000 次配对整窗重抽和 95% 区间。输出逐窗、汇总与归因表。OrderOnly 对 Share 衡量单独加排序的净效果。Priority 和 Release 各自对 OrderOnly 衡量其他改动及交互作用留下的净差。归因表以 Share 的平均 JCT 为共同分母，报告排序降幅、完整策略降幅及二者的百分点差。百分比增益因分母不同不能直接相加。排序已使用主机模板，额外收益也同时包含多项决策变化，因此不能把这些差值单独归因于 CPU 或内存配额。

## 复现

在项目根目录使用 Arena 环境。先按主实验说明生成并审计主窗 Share，冻结主组矩阵。下列前三条命令不读取其他策略的结果。最后一条需要主组的完整审计。

```powershell
python -B tools/task4_3_order_only.py prepare
python -B tools/task4_3_order_only.py run --workers 4
python -B tools/task4_3_order_only.py audit --workers 4
python -B tools/task4_3_order_only.py compare
```

工作目录为 `results/task4_3/order_only`。本地 `runs/` 存放逐轮日志与排序记录，`ledger_cache/` 存放复核过程文件。保留 `freeze.json`、`audit.json`、`actions.csv`，以及比较生成的 `summary.csv`、`pairs.csv`、`attribution.csv` 和 `analysis.json`。若已运行部分完整窗口，可使用 `run --resume`，不会覆盖已有或不完整的目录。
