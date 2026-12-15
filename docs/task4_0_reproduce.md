# Task 4.0　复现与原始记录

[报告](task4_0_report.md) · [预设方案](task4_0_protocol.md) · [Task 3.9 环境与前置归档](task3_9_reproduce.md)

在 `ArenaCpu-publish` 下用 PowerShell 执行。本轮使用 Arena 独立环境，Python 3.10.10、NumPy 1.23.5、SciPy 1.15.3、Matplotlib 3.8.4。上游仓库为 `../hetero-arena/repos/arena` 的 `ae-eurosys` 提交 `87b09e9109158e351803a940ef089b75d581485a`。绘图需要微软雅黑等中文字体。没有调用 GPU。主实验和连续到达的子进程均使用固定哈希种子和单线程数值库。

## 核对现有结果

```powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
& $py -B tools/task4_0_verify.py
& $py -B -m unittest discover -s benchmark/tests -p "test_task4_0*.py"
```

[核对程序](../tools/task4_0_verify.py)验证三份实验清单、审计散列、配对作业和输入来源。它绕开汇总函数，直接按每个作业的完成记录再算平均 JCT、P95、排队、逐窗方向与 5,000 次配对重采样区间，并按开发组记录复算选型。验证成功只说明数据吻合，是否达标看报告。

## 从头重跑

必须保留 Task 3.9 及更早的依赖，包括 3.9 已验证的 `holdout`、`runs`、`audit.json`、3.3 离线速率、主机响应表和官方原始输入。开发对照直接读取 3.9 结果，3.9 的复现链须保持完整。原始逐轮日志与派生输入仅在本机保存，Git 中的摘要不能代替这些材料。

以下命令默认写入新路径，避免覆盖已验证的目录。`task4_0_stream.py` 固定读取 `results/task4_0/holdout` 的标准输入生成连续到达组，脚本会对比重新生成的输入散列。在没有任何 4.0 输出的独立副本中，首次执行将 `$root` 设为 `"results/task4_0"` 即可，从标准输入开始构建。已有归档旁路重跑时保持示例默认值。

```powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
$root = "results/task4_0_repeat"
$env:PYTHONHASHSEED = "0"
if (Test-Path -LiteralPath "$root/dev/freeze.json") { throw "Use a fresh results path" }
function Invoke-Arena40Step {
    & $py -B @args
    if ($LASTEXITCODE -ne 0) { throw "Task 4.0 step failed" }
}
function Invoke-Arena40Controls($scriptPath, $outPath) {
    Invoke-Arena40Step $scriptPath prepare --base $outPath
    Invoke-Arena40Step $scriptPath run --base $outPath --workers 3
    Invoke-Arena40Step $scriptPath audit --base $outPath --workers 3 --fresh
}
function Invoke-Arena40Experiment($stageName, $outPath) {
    Invoke-Arena40Step tools/task4_0_matrix.py $stageName --base $outPath
    Invoke-Arena40Step tools/task4_0_run.py --base $outPath --workers 6
    Invoke-Arena40Step tools/task4_0_audit.py --base $outPath --workers 4
    Invoke-Arena40Step tools/task4_0_analysis.py --base $outPath
    Invoke-Arena40Step tools/task4_0_diagnostics.py --base $outPath
}
Invoke-Arena40Controls "tools/task4_0_holdout.py" "$root/holdout"
if ((Get-FileHash -LiteralPath "$root/holdout/freeze.json").Hash -ne
    (Get-FileHash -LiteralPath "results/task4_0/holdout/freeze.json").Hash) {
    throw "Standard holdout mismatch"
}
Invoke-Arena40Controls "tools/task4_0_stream.py" "$root/stream/holdout"
Invoke-Arena40Experiment "dev" "$root/dev"
Invoke-Arena40Experiment "test" $root
Invoke-Arena40Experiment "stream" "$root/stream"
Invoke-Arena40Step tools/task4_0_verify.py --base $root
Invoke-Arena40Step tools/task4_0_plot.py --base $root
```

本机正式运行中两个对照组分别采用 4 和 3 个工作进程。开发组与标准测试各用 10 个工作进程，连续到达候选用 3 个。可下调并发，外部墙钟和 gzip 头的散列可能不同。仅在完整单元间中断时使用 `--resume`。已有部分写入的目录不会被静默覆盖。

## 读表与排查

- [输入生成](../tools/task4_0_holdout.py)在旧窗之后取出未使用的连续区间，核对 ID、来源、实际负载与工作量。派生文件沿用原生读取器的文件名，源时钟与时长来自 `simulate_trace_row.csv`。按名义负载重新缩放时间，模型与主机敏感标签为半合成。
- [连续到达](../tools/task4_0_stream.py)合并相邻两窗并统一到达间隔。每个连续窗口的两段之间不重置。该组与标准测试的 30% 组共享作业 ID、工作量、模板和初始规格。
- [实验清单](../tools/task4_0_matrix.py)记录代码、协议、固定输入和选型散列。`dev/freeze.json` 的默认行是 Short。`freeze.json` 和 `stream/freeze.json` 的 `selection` 记录按开发组均值选出的策略。
- [运行器](../tools/task4_0_run.py)在独立进程内装入[调度适配](../tools/task4_0_policy.py)与[候选评分](../tools/task4_0_score.py)。Share 位于各批的 `holdout/runs`，其他分支位于 `runs`。开发窗的 Share 与 Native 在 `results/task3_9` 中。`bridge.json` 是运行计数，`targets.jsonl.gz` 是原 3.8 的参考规划。只有部分分支使用规划输出决定执行动作，命中率不作为目标。
- [审计](../tools/task4_0_audit.py)调用[槽位核算](../tools/task3_9_slots.py)和[资源核算](../tools/task3_9_audit.py)。从 `slots.jsonl.gz` 重建整轮前后 GPU 归属，按新占有槽位的作业去重，再与 `rounds.jsonl.gz` 的实际配额、收费、进度、完成边界及 `jobs.json` 的等待逐一核对。
- [分析](../tools/task4_0_analysis.py)导出 `summary.csv`、`pairs.csv` 和 `runs.csv`。正收益表示改善，基线为零的相对变化留空。提交期按冻结的提交轮数划分，排空到最后完成结束，除去最末空结算行。卡时含重配，不代表硬件计算利用率。`target_and_no_regressions` 等沿用的辅助字段不参与最终选型。
- [诊断](../tools/task4_0_diagnostics.py)导出相邻策略的配对差异 `increments.csv`、按提交时预测时长分为四组的 `sizes.csv`、计费和决策计数 `actions.csv`。`share_pp` 以同场景 Share 总 JCT 为分母。`first_accepted` 表示一次原生试放成功，后续升级或缩卡可能改变最终配置。`preview_node_plans` 包括多次使用相同缓存解，不是独立背包求解次数。墙钟包含原生调度和主机分配的实测时长，随并发和记录成本变化，不进入模拟 JCT。
