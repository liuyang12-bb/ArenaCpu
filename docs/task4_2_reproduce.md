# Task 4.2 复现与审计

[实验报告](task4_2_report.md) · [预设比较规则](task4_2_protocol.md) · [Task 4.1 前置归档](task4_1_reproduce.md)

在 `ArenaCpu-publish` 的 PowerShell 中运行。继续使用独立 Arena 环境与只读的 EuroSys 2026 源码，分支 `ae-eurosys`，提交 `87b09e9109158e351803a940ef089b75d581485a`。使用 Python 3.10.10、NumPy 1.23.5、SciPy 1.15.3 和 Matplotlib 3.8.4。每个模拟进程单线程使用数值库，哈希种子固定为 0。没有调用实机 GPU。

## 只读复核

```powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
& $py -B tools/task4_2_verify.py
& $py -B -m unittest discover -s benchmark/tests -p "test_task4_2*.py"
```

[独立复算](../tools/task4_2_verify.py)从逐作业 JCT 计算总体与逐窗指标、重采样区间、提交和排空阶段贡献。核对 5 批来源之间应互斥和应复用的关系、代码与归档散列，并重新计算开发选型。检查逻辑与正式统计分开。若需重新检查物理槽位、配额和逐笔费用，可在相应批次重新运行审计及下游分析。

## 完整回放

需要保留 4.1 及其前置归档，包含 4.0 的历史对照、4.1 的 `stream_extra` 回放、Task 3.6 至 4.1 的派生输入及审计、原始 Arena 时序表、主机响应和 GPU 离线库。原始日志和派生输入只在本机保存，仅凭摘要不能复算。首次在没有 4.2 归档的独立副本运行时，设 `$root = "results/task4_2"`。已有归档时使用下列新目录。连续长窗使用 `results/task4_2/holdout` 的标准输入，先对比来源清单。

```powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
$root = "results/task4_2_repeat"
if (Test-Path -LiteralPath "$root/dev/freeze.json") { throw "Use a fresh output path" }
function Invoke-Arena42Step {
    & $py -B @args
    if ($LASTEXITCODE -ne 0) { throw "Task 4.2 step failed" }
}
function Invoke-Arena42Control($file, $dir, $workers) {
    Invoke-Arena42Step $file prepare --base $dir
    Invoke-Arena42Step $file run --base $dir --workers $workers
    Invoke-Arena42Step $file audit --base $dir --workers $workers --fresh
}
function Invoke-Arena42Group($stage, $dir) {
    Invoke-Arena42Step tools/task4_2_matrix.py $stage --base $dir
    Invoke-Arena42Step tools/task4_2_run.py --base $dir --workers 6
    Invoke-Arena42Step tools/task4_2_audit.py --base $dir --workers 5
    Invoke-Arena42Step tools/task4_2_analysis.py --base $dir
    Invoke-Arena42Step tools/task4_2_diagnostics.py --base $dir
}
Invoke-Arena42Control "tools/task4_2_holdout.py" "$root/holdout" 3
if ((Get-FileHash -LiteralPath "$root/holdout/freeze.json").Hash -ne
    (Get-FileHash -LiteralPath "results/task4_2/holdout/freeze.json").Hash) {
    throw "Different holdout inputs"
}
Invoke-Arena42Control "tools/task4_2_stream.py" "$root/stream/holdout" 1
Invoke-Arena42Group "dev" "$root/dev"
Invoke-Arena42Group "test" $root
Invoke-Arena42Group "stream" "$root/stream"
Invoke-Arena42Group "recheck" "$root/recheck"
Invoke-Arena42Group "pressure" "$root/pressure"
Invoke-Arena42Step tools/task4_2_verify.py --base $root
Invoke-Arena42Step tools/task4_2_repeat.py --base $root
Invoke-Arena42Step tools/task4_2_plot.py --base $root
```

本机正式运行开发组 10 并发，独立标准、连续长窗、标准复测与连续复测分别使用 7、5、8、5 个工作进程。并发数影响墙钟，不计入模拟作业完成时间。跨单元中断可使用 `--resume`，已有部分写入的单元不会被覆盖。

## 文件指引

- [来源核验](../tools/task4_2_holdout.py)和[长窗构造](../tools/task4_2_stream.py)按官方 `simulate_trace_row.csv` 文件顺序和历史执行 ID 过滤。模型、初始 GPU 请求、主机敏感标签与到达时钟按旧方案派生。读取器沿用上游 Philly 文件名。
- [实验清单](../tools/task4_2_matrix.py)记录 5 批代码、输入与预选结果。开发组 `primary` 是占位行，实际开发结果按 `selection()` 从 4 个新臂选出。`test` 在结果根目录，其他在阶段同名子目录。归档路径由 `folder` 与 `source` 统一解析。开发组、旧标准与旧连续组三个对照从此前的已审计结果读取，其余全部回放。
- [运行器](../tools/task4_2_run.py)在 Arena 子进程内装入[调度策略](../tools/task4_2_policy.py)。[配对搜索](../tools/task4_2_exchange.py)继承 4.1 的升级仲裁和双步记账。新增互换以两次原生搜索完成，中间仅操作私有候选表，任何一方失败都不会提交。记录每个提交动作的迁移预算起点、中间值与终点。[时间估计](../tools/task4_2_score.py)复用 4.0 主机分配逻辑，按全表试算两种状态的预计耗时。各动作的预测窗口可重叠，不能相加当作实测收益。
- [审计](../tools/task4_2_audit.py)核对输入、配额、服务进度、最终物理槽位、收费、配对类型、单轮唯一参与、预算与后续普通升级的可达性。保留中间预算与动作日志，最终槽位不能单独复原未提交候选。`audit.csv` 为每次运行的记录。
- [统计](../tools/task4_2_analysis.py)生成 `summary.csv`、`pairs.csv` 和 `runs.csv`。降幅以 `control` 列给出的同场景对照为分母，正值代表耗时变短，分母为零的相对量留空。`mean_jct_gain_pct` 合并所有作业，而 `seed_mean_jct_gain_pct` 等权平均逐窗百分比。报告使用前者。只有一窗时不计算区间。正式选择只用开发组平均 JCT。
- [机制分解](../tools/task4_2_diagnostics.py)生成 `actions.csv`、`moves.csv`、`phase_pairs.csv` 和 `sizes.csv`。`moves.csv` 里 `all` 是合计项。仅缩卡动作计入 `donor_cards_released`，等宽互换单边卡数单列。`both_kept_pct` 为本轮结束后仍精确保留双方型号和宽度的动作比例。旧版 Transfer 无四轮预测，相关字段留空。
- [重复回放](../tools/task4_2_repeat.py)在临时目录重跑新标准组首个预选窗口，比对逐作业文件、解压后的逐轮执行、槽位和规划日志以及逐项配对记录，忽略墙钟与 gzip 时间戳。

## 观察结果后追加的实验

沿用前面的 `$root` 和 `Invoke-Arena42Step`，先完成正式回放。下面的复算依赖已经核验的旧归档。过滤实验固定引用标准路径 `results/task4_2/recheck`，4.0 连续组引用 `results/task4_0/stream` 和标准路径 `results/task4_2/priority/freeze.json`。在新目录回放时保留这些输入。初次从头运行时使用标准根目录，按顺序生成。

```powershell
Invoke-Arena42Step tools/task4_2_filter_probe.py prepare --base "$root/filter_probe"
Invoke-Arena42Step tools/task4_2_filter_probe.py run --base "$root/filter_probe" --workers 2
Invoke-Arena42Step tools/task4_2_filter_probe.py audit --base "$root/filter_probe"
Invoke-Arena42Step tools/task4_2_filter_probe.py evaluate --base "$root/filter_probe"
Invoke-Arena42Step tools/task4_2_priority_run.py --base $root --workers 6
Invoke-Arena42Step tools/task4_2_priority_check.py --base $root --workers 5
Invoke-Arena42Step tools/task4_2_stream_check.py --base "$root/stream_check" --workers 6
Invoke-Arena42Step tools/task4_2_priority_plot.py --base $root
```

- [去掉四轮时间检查](../tools/task4_2_filter_probe.py)只对 4201–4208 的 30% 配比做消融，比较方向是 Balance 相对关掉检查的版本。
- [重启顺序](../tools/task4_2_priority.py)只在待重启队列有多名作业时尝试改序。[运行器](../tools/task4_2_priority_run.py)锁定四组输入，[复核器](../tools/task4_2_priority_check.py)根据逐轮实际进度重建剩余时间，并核查重启资格、顺序、槽位及费用。
- [4.0 连续组](../tools/task4_2_stream_check.py)在 4101–4104 另跑 Balance 和 Priority，对照读取已核验的 Share 和 Compact。已有逐轮日志时追加 `--audit` 只执行审计与统计。
- [额外收益复算](../tools/task4_2_priority_effect.py)对全部 31 窗逐项核对 Share、Balance、Priority 的作业输入、时钟和文件散列，把 JCT 差异分别按等待与运行、提交与排空两种口径拆开。两种拆分不可相加。[绘图](../tools/task4_2_priority_plot.py)自动调用复算并生成 `priority_effect.csv` 与 `priority_effect.png`。P95 按作业合并后取最近秩。汇总表的 saved 和 gain 为正表示节省，图中最后一列改为 P95 增加分钟数。
