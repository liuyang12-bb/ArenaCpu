# Task 3.0 实验方法与复跑

[结论与窗口表](task3_0_report.md) · [内存报告](task3_0_memory.md) · [原始结果目录](../results/task3_0/)

## 输入、执行和观察

采用 [Task 2.9 执行器](../tools/task2_9_simulate.py)和[性能目录](../data/arena/task2_9/host_profiles.json)。所有模拟使用 Python 3.10.10 的 Arena 环境。只接受干净的官方 Artifact 提交 `87b09e9109158e351803a940ef089b75d581485a` 和既定 SHA-256 的官方 pickle。使用原版 GPU 查询、回退、Crius、`sched_with_opt` 和 `enable_alpa`。CPU 与 RAM 继续使用半合成响应，详见 [Task 2.9 方法](task2_9_experiment.md)。没有加载训练运行时。

[启动器](../tools/task3_0_indexed.py)只在当前模拟进程中安装[节点及作业索引](../tools/task3_0_fast.py)、[只读遍历和复制优化](../tools/task3_0_fast_extra.py)及[观察器](../tools/task3_0_observe.py)。所有候选搜索循环、选择与原始比较逻辑均由上游调用。加速包括缓存不可变 GPU 查询、按节点分离可写副本、索引已用卡、快速复制 Job 和更新资源映射。禁用 Python 的断言优化。每次由独立进程启动。性能日志包含观察和索引开销，不能用来宣称调度器加速比。

| 入口 | 记录方式 |
| --- | --- |
| `_fit_one_job`、`_print_modification` | 采集到达或重启时最终可交给评分器的候选表、得分与选择。无解记录为空集合。重启有保留卡和后续抢占，只审计计数 |
| `_running_jobs_upgrade_trial`、`_job_upgrade_search` | 每个内部选择步骤记录所有被扫描的运行作业，含没有执行任何升级的最后一步 |
| `_migration_search`、`_get_delta_thr` | 在换型和扩卡时记录实际试放置、迁移结果及外层原始增益。包装函数始终返回原值，不把分析结果送入搜索 |
| `resource_interface.apply_sched` | 以实际提交的候选表对象匹配最终选中索引。等待所有决策完成后从实际执行轨迹复核 |
| `_eliminate_unnecessary_suspend_resume` | 原始优化有时尝试用空槽做整机交换。仅在[兼容入口](../tools/task3_0_guarded.py)核实确切函数、835 行、断言文本、空槽和已提交资源表不变后才丢弃这一次未提交的可选交换。其他异常继续抛出 |

在普通回放中，3 核 2902 于第 1131 轮、12 核 62.5 GB 组于第 1374 轮停止。两次失败记录与错误信息分别存于 [3 核](../results/task3_0/failed/c3_s2902/failure.json) 和 [12 核](../results/task3_0/failed/c12_ram62/failure.json)。失败进程的 Python traceback 由启动终端捕获，目录中 `stderr.log` 仅覆盖被重定向的执行器内部。兼容复跑在失败前逐行一致，分别见 [1131 轮比对](../results/task3_0/guard_prefix_c3.json) 和 [1374 轮比对](../results/task3_0/guard_prefix_c12.json)。3 核 2902 实际跳过第 1131、1355 轮，3 核 2903 为第 664、1152 轮。6 核 2903 使用同入口，未触发处理。运行清单和 `swap_events.json` 保存触发点、作业和已提交放置的散列。未单独验证无索引的原生程序是否会在相同混合负载下触发，故将触发处理的场景单列。

## 单步比较口径

1. [放置和槽位](../tools/task3_0_slots.py)按上游 GPU 顺序重建。每步保存原节点表和候选涉及的完整替换行。轮末冗余交换可能置换整台节点，按最终作业集合、卡数和槽位重建。上轮未占用的槽位在本轮分配给作业时，扣除 `min(10 × 总卡数, 40)` 秒，原版本检查点恢复为 0。每一轮的重建结果必须匹配原执行日志的调优标志。所有同机作业均重新计算共享份额。
2. [候选分析](../tools/task3_0_candidates.py)固定当时的工作量，在每个候选表上假设立刻开始下一个 300 秒区间。按卡切分输入时，作业有效速度为 `V = min(G, K × n/q × min_i F_i)`。其中 n 为当前卡数，q 为最初请求卡数。K 固定为请求配置吞吐的 1.10 倍。G 通过原生 `_get_iter_time` 的舍入口径取值。节点系数取装机卡数除以占用卡数。固定比例取 1，限额共享截至 2，完全共享取实际值。0.80 与 1.25 只改变供给倍率。三类预算和倍率对照只对同一批候选重新打分。
3. 假设某作业剩余样本数为 W，每步推进量按 `min(W, V × (300 − 调优秒数)) / 请求配置参考速度` 计算，单位为等效参考秒，跨作业可加。净收益等于所有受影响作业新旧推进量之差的总和。每个候选只评估一个区间。它可以与同一步其他配置比较，不能在同一轮内逐次累加。暂停作业不推进。完整 AP 身份和真实缓存容量没有获得独立测量。
4. 严格命中要求受影响作业的初始参考、当前布局和候选布局均有直接 GPU 表记录。原始回退单列。没有有效速率的候选在 `excluded` 标明索引、缺失发生在变动前或后、作业、模型和布局。若原选择也缺失，则整步不做胜负判断。反转只数相对该作业当前配置，GPU 吞吐严格降低但主机限制后速度严格提高的同卡数换型。GPU 时间覆盖按同一轮同一作业去重，以轮末实际分配卡数计算。
5. [轮末比较](../tools/task3_0_gate.py)每轮仅保留最后一次提交的升级，并验证其完整槽位表等于轮末结果。所有严格候选分别按 GPU 速度归一化净增益、候选目标作业所在节点中最小空闲卡比例、主机约束后归一化净增益比较。各规则同分优先原选择。空闲度对照在配置中选择，另将不升级的零净增益作为独立对照。到达时不能跳过作业。必须同时优于原选择及所有对照才算一次胜出，容差为 1e-8。到达候选可能被本轮后续升级覆盖，单独报告。无其他作业受损指相对该步之前的放置，并不保证未来公平性。
6. [汇总](../tools/task3_0_summary.py)的 `one_interval_scale_pct` 把每轮最后一次可核验升级相对最强对照的正差相加，除以所有轮末实际放置按同一 300 秒口径计算的参考进度。未跨轮传播假想状态，不能预测 JCT 或多轮收益上限。主比较使用未触发兼容动作的四组，包含共同的到达序列和不同的标签种子。没有把多次搜索当成独立统计样本。
7. [并列换卡检查](../tools/task3_0_ties.py)只考察高负载时能维持目标速度、净进度不降并且无其他作业受损的慢卡替换。再限制严格命中和轮末仍有等待作业，检查原请求精确布局所需同型号空闲节点数是否由不足变为足够。轮末等待队列只用于事后审计。

## 文件说明

- [runs](../results/task3_0/runs/) 保存六组正式运行。每组 `run.json`、`metrics.json`、`jobs.json`、`rounds.jsonl.gz` 延续 Task 2.9 格式，`nodes.json`、`gpu_rates.json`、`decisions.jsonl.gz` 分别是节点类型与容量、官方速率与直接命中标志、搜索步骤。选择索引从 0 开始，空值表示保持现状或未能放入。
- [analysis](../results/task3_0/analysis/) 每组含 `load.json`、`candidates.json`、`gate.json` 三张汇总表。通过 `seq` 关联 `scores.jsonl.gz`、`gate_steps.jsonl.gz` 和原始决策。速率和净推进量向量按 `gpu, prop, cap2, share, supply080, supply125` 排列。非零混合工作负载中每个作业都有模板。空缺计数字段按零读取。
- [controls](../results/task3_0/controls/) 中的 plain 只保留未加速的 240 轮校验前缀。分层仍使用完整 1,440 轮的作业集合。另有 6 核关闭观察器的全窗对照和两档 12 核闭环内存对照。[memory](../results/task3_0/memory/) 包含独立内存重算和配对结果。
- [windows.csv](../results/task3_0/windows.csv) 中 `upgrades_taken` 计所有被选中的内部升级步，`upgrade_selected` 每轮最多计最后一次。带 `guard_count` 的列说明全轨迹触发次数。各时间窗重叠，不能相加。

## 复跑命令

在 ArenaCpu-publish 目录执行。原始仓库路径可用 `--arena` 指向干净的官方子模块。新运行只写入工作目录，已有正式结果不覆盖。

```powershell
$py = '..\hetero-arena\.venv-arena\Scripts\python.exe'
$env:PYTHONHASHSEED = '0'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONPATH = ''
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$out = 'results/task3_0/work/reproduction'
New-Item -ItemType Directory -Force -Path $out

& $py -B tools/task3_0_native_check.py --extra --out "$out/native_validation_extra.json"
foreach ($cpu in 3,6) {
    foreach ($seed in 2901,2902,2903) {
        $n = "c${cpu}_s${seed}"
        $script = 'tools/task3_0_indexed.py'
        if ($seed -eq 2903 -or $n -eq 'c3_s2902') { $script = 'tools/task3_0_guarded.py' }
        & $py -B $script --cpu $cpu --seed $seed --out "$out/runs/$n"
        if ($LASTEXITCODE -ne 0) { throw "Failed $n" }
        & $py -B tools/task3_0_load.py --run "$out/runs/$n" --out "$out/analysis/$n/load.json"
        & $py -B tools/task3_0_candidates.py --run "$out/runs/$n" --out "$out/analysis/$n"
        & $py -B tools/task3_0_gate.py --run "$out/runs/$n" --out "$out/analysis/$n"
    }
}
& $py -B tools/task3_0_indexed.py --cpu 6 --seed 2901 --no-observe --out "$out/controls/c6_s2901"
& $py -B tools/task3_0_indexed.py --cpu 12 --ram 125 --seed 2901 --no-observe --out "$out/controls/c12_ram125"
& $py -B tools/task3_0_guarded.py --cpu 12 --ram 62.5 --seed 2901 --no-observe --out "$out/controls/c12_ram62"
& $py -B tools/task3_0_parity.py --a "$out/controls/c6_s2901" --b "$out/runs/c6_s2901" --out "$out/parity.json"
& $py -B tools/task3_0_parity.py --a results/task3_0/controls/plain --b "$out/runs/c6_s2901" --prefix 240 --out "$out/plain_prefix.json"
& $py -B tools/task3_0_parity.py --a results/task3_0/failed/c3_s2902 --b "$out/runs/c3_s2902" --prefix 1131 --out "$out/guard_prefix_c3.json"
& $py -B tools/task3_0_parity.py --a results/task3_0/failed/c12_ram62 --b "$out/controls/c12_ram62" --prefix 1374 --out "$out/guard_prefix_c12.json"
& $py -B tools/task3_0_ties.py --base $out
& $py -B tools/task3_0_summary.py --base $out
$dirs = Get-ChildItem -Directory "$out/runs" | Sort-Object Name | Select-Object -ExpandProperty FullName
& $py -B tools/task3_0_memory.py --runs $dirs --start 960 --stop 1440 --out "$out/memory/high"
& $py -B -m unittest discover -s benchmark/tests -p 'test_task3_0*.py'
```

要复查已交付的官方失败前缀，可对相应的 3 核 2902 或 12 核 62.5 GB 组合改用 `task3_0_indexed.py` 并指定空目录。未加速原版前缀来自 `tools/task2_9_simulate.py share --cpu 6 --percent 50 --seed 2901 --rounds 1440 --max-drain-rounds 0`，需按本机路径指定 `--arena` 和独立的 `--out`，仅校验前 240 轮。单独指定 240 轮输入会改变模板分层。

直接复核归档结果时可在原目录运行 `tools/task3_0_summary.py`、`tools/task3_0_plot.py` 和 `tools/task3_0_memory_pair.py`，会重建对应汇总、图及内存对照。全套 benchmark 测试使用独立 CPU Benchmark 环境。27 项 Task 3.0 专测和含这些专测的 47 项全套测试均已通过。
