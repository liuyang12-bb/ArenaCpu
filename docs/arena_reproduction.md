# Arena 原始模拟器 CPU-only 复现

## 实验设置

依据 [官方 Artifact §2.3](https://github.com/sjtu-epcc/arena/tree/ae-eurosys#23-large-scale-simulated-scheduling-experiments)，固定 `ae-eurosys` 提交 `87b09e9109158e351803a940ef089b75d581485a`、官方 Philly trace `traces/simulate_trace_philly.csv` 和原始 `database/prof_database.pkl`。官方模拟集群由 `resources/sim_cluster_spec.json` 加 `resources/hardware_specs.py` 构成，320 A100（80×4）、320 V100（20×16）、320 A40（160×2）、320 A10（160×2），合计 420 节点、1,280 个虚拟 GPU。每轮 300 模拟秒。

README 指定 Arena 用 `--policy=crius --sched_with_opt --enable_alpa`，FCFS 用 `--policy=fcfs --enable_alpa`。两策略先以相同集群和官方 trace 运行前 100 轮，各重复一次，再运行 FCFS 的官方 2,000 轮。源码无 CLI 参数覆盖节点规格，因此缩短的是调度轮数；未替换工作负载、集群配置或数据库，未启用 `--dummy_test`、`--use_dummy_trace` 或 `--runout`。2,000 轮是论文 Artifact 的配置上限，允许结束时仍有进行中任务。未执行 2,000 轮 Crius、其他基线或 Figure 11–12 的全套复图。

这里 `--enable_alpa` 令模拟性能统计查询预存 `optimal`，`--sched_with_opt` 也令 Crius 候选评价用该分区。FCFS 保留原始代码的固定 GPU 数量/型号、队列和放置规则，且其模拟 admission 逻辑对初始任务传 `force_opt`。主库缺少 `all`，因此 FCFS 相关的 DP 查询分支可能读取同一 `optimal` 标量。这些差异影响指标解释，不能据此验证 DP profiling 或论文中的 Proxy Plan 质量。

## 运行方法

在 `hetero-arena` 根目录执行。若需重建环境，参照 [环境报告](environment_report.md)，用 Python 3.10.10 建立 `.venv-arena` 后运行 `python -m pip install --only-binary=:all: -r requirements.cpu-win.lock.txt`。下面的 `--label` 用于区分运行，已有同名目录时用不同标签以保留历史输出。

```powershell
$python = '.\.venv-arena\Scripts\python.exe'
& $python -B tools/run_arena_baseline.py crius --label cpu
& $python -B tools/run_arena_baseline.py fcfs --label cpu
& $python -B tools/run_arena_baseline.py crius --label repeat
& $python -B tools/run_arena_baseline.py fcfs --label repeat
& $python -B tools/run_arena_baseline.py fcfs --rounds 2000 --label cpu
& $python -B tools/verify_arena_runs.py
```

启动器读取 [实验配置](../results/arena_baseline/philly_config.json)，在原版仓库目录启动模拟器，将日志和指标写到外部目录。Windows 上唯一的运行兼容处理为先导入 CVXPY，再用 `runpy.run_path('simulator.py', run_name='__main__')` 调用原始 CLI。见 [环境报告](environment_report.md#依赖选择与兼容处理)。启动器设置 `CUDA_VISIBLE_DEVICES=-1`，所有成功日志结尾都记录 `GPU runtime modules loaded: []`，检查集合包括 `alpa/cupy/jax/jaxlib/ray/torch`。本次仅执行离线数据查询和集群模拟，未运行 GPU profiling 或真实训练。

每个 `run.json` 保存完整参数列表、工作目录、Python 版本、环境覆盖项、输入文件哈希、提交、UTC 起止时间、墙钟耗时与退出码。`stdout.log`、`stderr.log` 分别保存进程日志。原样保留 `metrics` 下的 `thr`、`jct`、`queuing_time`、`resched_num`、`sched_overhead` 文件。未成功的直接启动尝试仍单独保留供审计，退出码为 `0xC0000005` 的两组目录（原始、`_pinned`）不计入结果。

## 验证结果

2026-12-10（UTC−05:00）。以下来自原始 `.npy` 的 [验证汇总 JSON](../results/arena_baseline/summary.json)。全部成功运行退出码为 0，stderr 无错误，日志中每轮编号连续。按样本/秒逐轮聚合的集群吞吐量是模拟器的原始统计，跨作业包含不同模型。JCT 只统计已完成作业，表中队列时间包含模拟退出时仍在运行或待运行作业的已累积队列时间。

| 运行与命令记录 | 轮数 | 硬件墙钟秒 | 完成作业 | 平均集群吞吐量 | 峰值集群吞吐量 | 完成作业平均 JCT（模拟秒） | 平均队列时间（模拟秒） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Arena/Crius](../results/arena_baseline/philly_100_crius_cpu/run.json) | 100 | 61.793 | 10 | 4,047.775 | 6,250.070 | 12,930.000 | 0.000 |
| [Arena/Crius 重跑](../results/arena_baseline/philly_100_crius_repeat/run.json) | 100 | 59.109 | 10 | 4,047.775 | 6,250.070 | 12,930.000 | 0.000 |
| [FCFS](../results/arena_baseline/philly_100_fcfs_cpu/run.json) | 100 | 10.574 | 1 | 1,003.578 | 1,164.828 | 9,300.000 | 0.000 |
| [FCFS 重跑](../results/arena_baseline/philly_100_fcfs_repeat/run.json) | 100 | 10.950 | 1 | 1,003.578 | 1,164.828 | 9,300.000 | 0.000 |
| [FCFS 官方长度](../results/arena_baseline/philly_2000_fcfs_cpu/run.json) | 2,000 | 85.714 | 590 | 4,367.476 | 6,952.533 | 83,192.034 | 46,451.014 |

两种策略的 100 轮重跑均逐元素复现吞吐量、JCT 和排队时长三个数组。CPU 计时、UUID 和日志不纳入逐元素比较。100 轮前缀里两种策略完成的是不同的作业集合，完成作业数少，平均 JCT 不能外推为论文全 trace 的性能对比。两个 100 轮实验各有 35 条排队计时记录。最后一组有 986 条排队计时记录，其中 590 个作业有 JCT，余下记录未产生完成时间。

**结论为 B。** CPU-only 基线可用且可重跑。计划级研究仍要补齐可验证的 GPU 侧 AP 计划关联与 GPT 等缺失记录，并在 Windows 保留已验证的启动兼容处理。任务止于 Task 1。
