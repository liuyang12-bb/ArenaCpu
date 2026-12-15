# Task 4.3　复现与验收

[实验结果](task4_3_report.md) · [策略与选型规则](task4_3_protocol.md) · [生成负载与时钟修正](task4_3_sources.md) · [追加的排序对照](task4_3_order_only.md)

在 `ArenaCpu-publish` 目录用 PowerShell 运行。使用前期独立 Arena 环境、4.2 的原始回放归档及其依赖、官方 `ae-eurosys` 提交 `87b09e9109158e351803a940ef089b75d581485a`。本次使用 Python 3.10.10、NumPy 1.23.5、SciPy 1.15.3、Matplotlib 3.8.4。沿用上游目录 `..\hetero-arena\repos\arena`。运行不需要 GPU，不执行训练或 profiling。

## 核验本地归档

```powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
& $py -B tools/task4_3_verify.py
& $py -B -m unittest discover -s benchmark/tests -p "test_task4_3*.py"
```

[独立复算](../tools/task4_3_verify.py)按原始输入重建作业、到达轮、JCT 及开销，核对物理槽位的占用时间、重启搜索、最终卡数、开发选型和所有配对比较。写入 [verification.json](../results/task4_3/verification.json)。若只保留 CSV 和摘要而缺少本机 `inputs`、`runs` 中的回放，不能进行此项复核。

## 从头复现

示例用新目录避免覆盖。脚本中的 `--base` 指向该阶段目录。生成器根据父目录名 `short` 区分两套时钟。以 `results/task4_3` 为根目录时，先保留旧归档并在单独副本运行。正式统计所用的主组和短组分别引用自己的 Share，开发组从已有 4.1、4.2 归档读取 Share 和 Priority。

```powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
$root = "results/task4_3_repeat"
if (Test-Path -LiteralPath $root) { throw "Use a fresh directory" }
function Invoke-Arena43Step {
    & $py -B @args
    if ($LASTEXITCODE -ne 0) { throw "Task 4.3 step failed" }
}
function Invoke-Arena43Batch($stage, $dir) {
    Invoke-Arena43Step tools/task4_3_matrix.py $stage --base $dir
    Invoke-Arena43Step tools/task4_3_run.py --base $dir --workers 6
    Invoke-Arena43Step tools/task4_3_audit.py --base $dir --workers 5
    Invoke-Arena43Step tools/task4_3_analysis.py --base $dir
    Invoke-Arena43Step tools/task4_3_plot.py --base $dir
    Invoke-Arena43Step tools/task4_3_opportunity.py --base $dir
}
foreach ($dir in @("$root/holdout", "$root/short/holdout")) {
    Invoke-Arena43Step tools/task4_3_holdout.py prepare --base $dir
    Invoke-Arena43Step tools/task4_3_holdout.py run --base $dir --workers 4
    Invoke-Arena43Step tools/task4_3_holdout.py audit --base $dir --workers 4 --fresh
}
Invoke-Arena43Batch "dev" "$root/dev"
Invoke-Arena43Batch "test" $root
Invoke-Arena43Batch "short" "$root/short"
Invoke-Arena43Step tools/task4_3_repeat.py --base $root
Invoke-Arena43Step tools/task4_3_verify.py --base $root
Invoke-Arena43Step tools/task4_3_order_only.py prepare --base "$root/order_only"
Invoke-Arena43Step tools/task4_3_order_only.py run --base "$root/order_only" --workers 4
Invoke-Arena43Step tools/task4_3_order_only.py audit --base "$root/order_only" --workers 4
Invoke-Arena43Step tools/task4_3_order_only.py compare --base "$root/order_only"
Invoke-Arena43Step tools/task4_3_cases.py --base $root
Invoke-Arena43Step tools/task4_3_breakdown.py --base $root
```

本机正式策略回放采用开发组 12、主组 11、短组 4 个进程，单进程限制数值库线程数为 1，`PYTHONHASHSEED=0`。并发会影响墙钟开销。重跑比较时忽略运行耗时、压缩时间戳及路径，比较逐作业结果、解压后的轮次、物理槽位、规划目标、排序与配对动作。中断后 `run` 可用 `--resume` 复用同一批次已完整落盘的单元，发现部分写入时会停止。已冻结的调度源码和方案不可在同一次比较的不同批次之间改动。

## 文件和读表方式

- [输入](../tools/task4_3_holdout.py)、[实验矩阵](../tools/task4_3_matrix.py)与[回放入口](../tools/task4_3_run.py)固定来源、哈希、种子、候选集合和开发赢家。`dev/freeze.json` 的 `primary` 为占位。正式赢家在主组和短组 `freeze.json` 的 `selection` 中，由开发归档逐作业 JCT 总和决定。
- [重启排序](../tools/task4_3_policy.py)与[配对缩卡](../tools/task4_3_release.py)仅通过模拟进程内的适配器工作。`bridge.json` 中 `moves` 是升级阶段的原有配对，`releases` 是重启阶段的新尝试中实际提交者，`orders` 是待重启队列的排序记录。
- [执行审计](../tools/task4_3_audit.py)核对输入、原生搜索预算、迁移与调优费用、服务量及 CPU 和缓存配额。根据上一轮执行进度和离开的作业独立复算动态空卡数量与排序。首次退出的无效零时钟对照及缺失 A10 单卡表项导致的失败开发批次均与有效矩阵隔离。各自位于 `holdout/invalid_zero_clock`、`short/holdout/invalid_zero_clock`、`invalid_profile_lookup`，不参与计算。
- [统计](../tools/task4_3_analysis.py)和[绘图](../tools/task4_3_plot.py)使用同一批复核后的记录。`summary.csv` 的 `control` 指明对照，`gain_pct` 为总体平均 JCT 降幅，正值表示时间缩短。`pairs.csv` 按窗口，`runs.csv` 按回放单元，`actions.csv` 按策略统计。P95 合并所有作业后取最近秩。升降幅以未四舍五入的值计算。
- [缩卡空间](../tools/task4_3_opportunity.py)统计发生排队时的执行快照。`phase=all` 为合计，`submission` 和 `drain` 为提交与排空阶段。`halving_coverage_pct` 是逐轮可减半所得卡数与等待人数的较小值之和除以全部等待作业轮数，不代表真实调度增益上限。
- [重跑核对](../tools/task4_3_repeat.py)使用第一主窗预选策略，在独立临时目录复现一次。[OrderOnly](../tools/task4_3_order_only.py)的比较表另存，未并入正式选型。
- [两次缩卡复盘](../tools/task4_3_cases.py)按轮核对 Priority 和 Release 的首次执行差异，再分解到让卡者、接收者和其余作业。[逐窗图](../tools/task4_3_breakdown.py)合并此处差异与单独排序对照，用不同计算路径检查每窗增加的秒数。
