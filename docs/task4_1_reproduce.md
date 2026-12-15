# Task 4.1 复现及数据核对

[研究报告](task4_1_report.md) · [预设方案](task4_1_protocol.md) · [上轮前置归档与环境](task4_0_reproduce.md)

在 `ArenaCpu-publish` 目录运行 PowerShell。使用项目独立 Arena 环境，Python 3.10.10、NumPy 1.23.5、SciPy 1.15.3、Matplotlib 3.8.4，绘图需中文字体。上游位于 `../hetero-arena/repos/arena`，分支 `ae-eurosys`，提交 `87b09e9109158e351803a940ef089b75d581485a`。所有策略在独立 CPU 进程中运行。生产回放固定 Python 哈希种子和单线程数值库。上游源码和速率库只读。

## 检查当前归档

```powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
& $py -B tools/task4_1_verify.py
& $py -B -m unittest discover -s benchmark/tests -p "test_task4_1*.py"
& $py -B -m unittest discover -s benchmark/tests -p "test_task*.py"
& .\.venv-cpu-benchmark\Scripts\python.exe -B -m unittest discover -s benchmark/tests -p "test_benchmark.py"
```

[独立验证器](../tools/task4_1_verify.py)从作业记录复核来源隔离、逐窗与汇总指标、重采样区间和开发选型。[运行审计](../tools/task4_1_audit.py)进一步逐轮核算进度、主机配额、速率表、资源和重配收费。复核正式清单时需要保留本机归档和所有前置文件。仅下载 CSV 表格无法通过逐轮复核。

## 在另一个目录复现

首次重建必须先完成 [4.0 全流程](task4_0_reproduce.md)及其依赖，含 3.6 至 4.0 原始派生输入、运行结果、审计、3.3 的速率表和主机响应表。标准组按历史已执行 ID 排除。连续组固定从 `results/task4_1/holdout` 读取标准组。开发组直接复用 `results/task4_0` 的前四个 30% 窗口的两个对照。

若从未生成过 4.1 结果，在下方把 `$root` 设为 `"results/task4_1"`。在有完整归档的工作区使用示例的全新目录。连续组开始前会核对两组标准输入清单的哈希。禁止在已有部分写入的单元上继续覆盖。若仅在单元间中断，可用相应运行器的 `--resume`。

```powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
$root = "results/task4_1_repeat"
if (Test-Path -LiteralPath "$root/dev/freeze.json") { throw "Use a fresh directory" }
function Invoke-Arena41Step {
    & $py -B @args
    if ($LASTEXITCODE -ne 0) { throw "Task 4.1 step failed" }
}
function Invoke-Arena41Controls($scriptPath, $outPath) {
    Invoke-Arena41Step $scriptPath prepare --base $outPath
    Invoke-Arena41Step $scriptPath run --base $outPath --workers 3
    Invoke-Arena41Step $scriptPath audit --base $outPath --workers 3 --fresh
}
function Invoke-Arena41Experiment($stageName, $outPath) {
    Invoke-Arena41Step tools/task4_1_matrix.py $stageName --base $outPath
    Invoke-Arena41Step tools/task4_1_run.py --base $outPath --workers 6
    Invoke-Arena41Step tools/task4_1_audit.py --base $outPath --workers 5
    Invoke-Arena41Step tools/task4_1_analysis.py --base $outPath
    Invoke-Arena41Step tools/task4_1_diagnostics.py --base $outPath
}
Invoke-Arena41Controls "tools/task4_1_holdout.py" "$root/holdout"
if ((Get-FileHash -LiteralPath "$root/holdout/freeze.json").Hash -ne
    (Get-FileHash -LiteralPath "results/task4_1/holdout/freeze.json").Hash) {
    throw "Standard holdout mismatch"
}
Invoke-Arena41Controls "tools/task4_1_stream.py" "$root/stream/holdout"
Invoke-Arena41Experiment "dev" "$root/dev"
Invoke-Arena41Experiment "test" $root
Invoke-Arena41Experiment "stream" "$root/stream"
Invoke-Arena41Step tools/task4_1_verify.py --base $root
Invoke-Arena41Step tools/task4_1_roles.py --base $root
Invoke-Arena41Step tools/task4_1_repeat.py --base $root
Invoke-Arena41Step tools/task4_1_plot.py --base $root
Invoke-Arena41Step tools/task4_1_stream_extra.py --base $root --workers 6
```

正式运行并发数为标准对照 4、连续对照 3、开发 10、标准候选与 Compact 共 9、连续候选与 Compact 共 3。降低并发不改变模拟时钟。墙钟、压缩文件头及关联哈希可随执行环境改变。[复跑程序](../tools/task4_1_repeat.py)在临时目录重跑第一个主场景窗口，只比较作业文件、解压后的执行、槽位及规划日志和逐条配对记录。

## 从输入到结论的证据

最后一条命令是正式结果之后增加的[连续负载补充实验](../tools/task4_1_stream_extra.py)，本次实际使用 8 个进程。它在独立的 `stream_extra` 目录中增加 8 次 Density 和 Transfer 回放，对照和 Reclaim 直接读取 `stream` 的 12 次原始回放。脚本重新校验 20 个单元、配对指标及区间。补充输出不参与正式选型，不能把复用的 12 次回放再计一次。

- [标准组](../tools/task4_1_holdout.py)和[连续组](../tools/task4_1_stream.py)记录原始行、ID、时间、工作量和标签。模拟读取器使用 Philly 文件名，实际派生输入来自 `simulate_trace_row.csv`。[实验清单](../tools/task4_1_matrix.py)固定输入和策略依赖，开发组默认行 Density 只用于生成表格，正式选择在测试和连续组的 `freeze.json` 中。
- [回放](../tools/task4_1_run.py)装入[调度适配](../tools/task4_1_policy.py)与[配对动作](../tools/task4_1_exchange.py)。Share 保存在 `holdout/runs`，其他本轮回放在相应批次 `runs`。`bridge.json` 的 `moves` 记录配对步骤、作业、预计收益和预算，`slots.jsonl.gz` 是每个决策轮的整轮前后物理槽位，`rounds.jsonl.gz` 保存执行时实际配额和进度。最终状态不能单独还原中间所有候选，故另存配对动作并检查最终状态是否可达。
- [统计](../tools/task4_1_analysis.py)导出 `runs.csv`、`pairs.csv` 和 `summary.csv`。每行以 `control` 指定分母，正值表示缩短，分母为零时相对量留空。`mean_jct_gain_pct` 按所有作业合并，`seed_mean_jct_gain_pct` 是各窗百分比的均值。决策只用前者。队列包含中途暂停。
- [机制诊断](../tools/task4_1_diagnostics.py)导出相邻方案比较 `increments.csv`、开销 `actions.csv`、时长分组 `sizes.csv`、阶段分解 `phase_pairs.csv`、卡数分布 `widths.csv`、配对统计 `moves.csv` 和逐窗、逐次明细。`kind=all` 是汇总行。配对后双方仍可有普通升级，`both_kept_pct` 表示当轮结束时双方仍满足配对约定卡型及卡数的比例。卡时包括调优，不能视作硬件实际利用率。
- [事后角色核算](../tools/task4_1_roles.py)在标准结果根目录输出 `source_shift.csv` 及 `roles.csv`。前者按提交时的 `reference_seconds` 计算前 1%（人数向上取整）占比。后者按整个策略轨迹中是否曾经给出或收到卡分类，对照同 ID 的其他策略结果。分类由执行过程决定，不能解释成单次操作的因果收益。
