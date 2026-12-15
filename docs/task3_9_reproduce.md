# Task 3.9　复现与核验

[结果与局限](task3_9_report.md) · [实验方案](task3_9_protocol.md) · [迁移与计费依据](task3_9_arena_rules.md) · [新窗口清单](../results/task3_9/freeze.json) · [旧窗口清单](../results/task3_9/recheck/freeze.json)

## 已有目录的检查

工作目录为 `ArenaCpu-publish`。本机沿用 Arena 专用虚拟环境，Python 3.10.10，NumPy 1.23.5，SciPy 1.15.3，Matplotlib 3.8.4。绘图需微软雅黑、Noto Sans CJK SC 或黑体。上游仓库位于同级 `hetero-arena/repos/arena`，提交为 `87b09e9109158e351803a940ef089b75d581485a`。不依赖真实 GPU，无须重新 profiling。主机响应沿用已有离线表。

以下 PowerShell 命令从 128 次回放核对文件散列、窗口与版本，直接从原始作业重新计算主指标和公平性计数。计费检查会用已有计费回放重建该目录的摘要和分窗表。单元测试使用 Arena 环境。

```powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
$env:PYTHONHASHSEED = "0"
& $py -B tools/task3_9_verify.py
& $py -B tools/task3_9_cost_probe.py verify
& $py -B -m unittest discover -s benchmark/tests -p "test_task3_9*.py"
```

预期输出新窗均值降幅 12.448%、区间下界 7.840%，旧窗 8.039%、下界 6.475%。两组均输出 `stable above 20%: False`。程序正常结束表示数据校验成功，研究目标是否通过由输出单列。

## 在新目录完整重放

依赖 [Task 3.8 的本地归档](task3_8_reproduce.md)及其前置材料。尤其需要 Task 3.3 的 GPU 速率表、3.7 的冻结输入、3.8 留出组 Share 与 Staged 的原始日志、冻结清单和审计。缺少原始日志时需先按前置步骤从头构建。工作树中的 `runs/`、`inputs/`、`ledger_cache/` 和计费诊断逐轮数据保存在本机，使用 Git 忽略规则排除。只下载汇总文件不足以重新做物理槽位核验。

以下命令将所有重跑数据写入一个新的 `results/task3_9_repeat`，保留原归档。可按机器负载调小并发。本次正式运行在新、旧批次分别用 6 和 5 个并发工作进程执行非 Share 分支，回放子进程单线程，固定哈希种子。运行时长会因硬件和并发量改变。

```powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
$env:PYTHONHASHSEED = "0"
$root = "results/task3_9_repeat"
if (Test-Path -LiteralPath $root) { throw "Choose a fresh output path" }
function Invoke-Arena39Step {
    & $py -B @args
    if ($LASTEXITCODE -ne 0) { throw "Task 3.9 step failed" }
}
foreach ($batch in @("new","old")) {
    if ($batch -eq "new") {
        $dir = $root
        $control = "tools/task3_9_holdout.py"
    } else {
        $dir = "$root/recheck"
        $control = "tools/task3_9_repeat_controls.py"
    }
    Invoke-Arena39Step $control prepare --base "$dir/holdout"
    Invoke-Arena39Step $control run --base "$dir/holdout" --workers 4
    Invoke-Arena39Step $control audit --base "$dir/holdout" --workers 4 --fresh
    Invoke-Arena39Step tools/task3_9_matrix.py --base $dir
    Invoke-Arena39Step tools/task3_9_run.py --base $dir --workers 5
    Invoke-Arena39Step tools/task3_9_audit.py --base $dir --workers 4
    Invoke-Arena39Step tools/task3_9_analysis.py --base $dir
    Invoke-Arena39Step tools/task3_9_wait.py --base $dir
    Invoke-Arena39Step tools/task3_9_exposure.py --base $dir
}
Invoke-Arena39Step tools/task3_9_plot.py --base $root
Invoke-Arena39Step tools/task3_9_verify.py --base $root
Invoke-Arena39Step tools/task3_9_cost_probe.py run --base $root --workers 2
Invoke-Arena39Step tools/task3_9_cost_probe.py verify --base $root
```

`--resume` 用于继续在完整单元之间中断的回放。对部分写入的目录会报错，不自动覆盖。原始工作量与压缩前的日志内容适合重复性比较，gzip 头和实际耗时可影响文件散列。旧窗口重跑会逐个比较归档 Share 和 Staged 的 `jobs.json` 与解压后的 `rounds.jsonl.gz`。另在临时目录复跑了 3901 Native，作业、逐轮、目标与槽位内容一致。

## 单元之间的数据流

| 工具 | 产物与检查 |
|---|---|
| [新输入](../tools/task3_9_holdout.py)、[旧输入](../tools/task3_9_repeat_controls.py) | 构造两套输入，复核来源互斥、到达、时长与资源。每套各运行 16 次 Share，验证 160 个作业全部完成。|
| [实验矩阵](../tools/task3_9_matrix.py)、[运行器](../tools/task3_9_run.py) | 每套 8 窗 × 2 配比 × 4 策略。Share 在 `holdout/runs`，另外三个分支在 `runs`。Free 沿用 3.8 的 Staged。|
| [原生适配](../tools/task3_9_policy.py)、[观测器](../tools/task3_9_trace.py) | 使用进程内回调。`bridge.json` 统计候选与主机合同，`targets.jsonl.gz` 记录型号与卡数目标。`slots.jsonl.gz` 保留决策前后物理槽位、阶段计数、预算峰值与收费作业。单次搜索的边界在执行时检查。|
| [执行审计](../tools/task3_9_audit.py)、[槽位审计](../tools/task3_9_slots.py) | 重建物理归属、等待、进度、逐节点预算和服务速率。复算节点内分配。校验静默轮、暂停、恢复、10 步升级、100 次重启和局部搜索上限。Free 使用 3.8 的放置级账本。|
| [配对分析](../tools/task3_9_analysis.py)、[等待核对](../tools/task3_9_wait.py)、[作业用卡](../tools/task3_9_exposure.py) | 按窗口与作业配对，检查 `JCT = 首次等待 + 再次等待 + 运行轮数 × 300`。输出六种比较、十个分组及两种配比，附主场景逐作业明细。|
| [事后计费诊断](../tools/task3_9_cost_probe.py) | 默认读取主归档的新 90% 组。`--base` 指定另一主目录，`--out` 可仅改变诊断输出位置。独立重建保留槽位、账本与首次收费分歧位置。|
| [绘图](../tools/task3_9_plot.py)、[复核](../tools/task3_9_verify.py) | 读取已通过审核的汇总数据，核对原始文件、审计、指标与各程序版本。|

[主审计表](../results/task3_9/audit.csv)中的 `slot_*` 是可求和的原生事件量，`peak_*` 取最大值，Free 对应列为空。`hits / targets` 只反映目标型号及卡数的匹配比例。`positive_gpu_trials` 包含可行性判定前试算的正收益调用，不能按可执行动作数解读。`schedule_total_wall_s` 对 Native 和 Target 不含后续节点分配，`bridge.json` 另记 `host_allocation_wall_s`。调度计算墙钟不计作模拟重配费。`pairs.csv` 和 `summary.csv` 的收益或节省为正表示改善。无定义的百分比或区间留空。
