# Task 4.4　复现与读表

[实验报告](task4_4_report.md) · [主实验设计](task4_4_protocol.md) · [Task 4.3 归档要求](task4_3_reproduce.md)

## 运行条件

在 `ArenaCpu-publish` 根目录使用 PowerShell 和独立的 Arena 环境。官方 `ae-eurosys` 提交为 `87b09e9109158e351803a940ef089b75d581485a`。使用原 Python 3.10.10、NumPy 1.23.5、SciPy 1.15.3 和 Matplotlib 3.8.4。图表使用系统中文字体。官方目录为 `..\hetero-arena\repos\arena`。本轮没有新增依赖。

[实验矩阵](../tools/task4_4_matrix.py)固定读取 `results/task4_3` 下的主窗、`holdout` 和 `order_only`，并追溯旧实验依赖的冻结清单。必须具备对应的本地输入和逐轮归档。仅有提交的汇总 CSV 无法复跑模拟。若在另一台机器复现，先按照 4.3 的说明恢复完整前置实验，使用上述规范目录名。主实验原始轨迹、长日志和验证缓存留在本地，未重复复制 4.3 数据库或轨迹。

## 核验已完成的结果

下列命令不重新启动模拟器。`verify` 检查冻结指纹，独立复算脚本根据原始作业文件重建统计表，并将核验结果写入 `verification.json`。要从头核查逐轮日志可先执行下节的 `task4_4_audit.py`，不加 `--resume` 即不使用缓存。

```powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
& $py -B tools/task4_4_run.py verify
& $py -B tools/task4_4_verify.py
& $py -B -m unittest discover -s benchmark/tests -p "test_task4_4*.py"
```

## 从 4.3 归档开始复现

使用新目录防止覆盖本轮结果。正式实验采用 10 个主回放进程、7 个审计进程、8 个补充回放进程。每次回放启动独立进程，设置 `PYTHONHASHSEED=0`，数值库线程数为 1。并发度影响墙钟，不作为调度收益指标。

```powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
$base = "results/task4_4_repeat"
if (Test-Path -LiteralPath $base) { throw "Choose a new directory" }
function Invoke-Arena44Step {
    & $py -B @args
    if ($LASTEXITCODE -ne 0) { throw "Task 4.4 step failed" }
}
Invoke-Arena44Step tools/task4_4_run.py start --base $base --workers 10
Invoke-Arena44Step tools/task4_4_audit.py --base $base --workers 7
Invoke-Arena44Step tools/task4_4_analysis.py --base $base
Invoke-Arena44Step tools/task4_4_verify.py --base $base
Invoke-Arena44Step tools/task4_4_response.py --base $base
Invoke-Arena44Step tools/task4_4_repeat.py --base $base
Invoke-Arena44Step tools/task4_4_cross.py run --base "$base/cross_pair" --workers 8
Invoke-Arena44Step tools/task4_4_plot.py --base $base
```

`start` 同时冻结和执行，也可先 `freeze`，再分别 `run --stage A`、`run --stage B`。中断后使用 `run --resume` 跳过已完成且摘要匹配的单元。程序拒绝覆盖残缺的目录。执行中可以用 `task4_4_audit.py --partial --resume` 预核验已完成的单元，最后去掉 `--partial` 再执行。保留 `--resume` 时仅复用脚本、输入、输出签名仍一致的审计记录。

正式运行器先关闭槽位压缩流，再签名并写入完成标志。初版对未关闭的日志计算摘要，23 份试跑目录已单独隔离在本机 `results/task4_4_unsealed_trial`，没有参与主组统计。修正后重跑全部 88 个新增单元，核验后结果归入 `results/task4_4`。原始清单中的 `policy` 和 `move_ram` 保留上游适配接口语义，分析按 `variant` 与 `switches` 区分具体消融，实际配额还会逐轮核实。

## 文件与指标

| 文件 | 用途 |
|---|---|
| [freeze.json](../results/task4_4/freeze.json)、[addendum.json](../results/task4_4/addendum.json) | 8 组全因子和 6 组单项消融的代码、输入与归档指纹 |
| [运行器](../tools/task4_4_run.py)、[主机开关](../tools/task4_4_host.py)、[GPU 开关](../tools/task4_4_gpu.py) | 进程内挂接，原始 Arena 代码保持不变 |
| [逐轮审计](../tools/task4_4_audit.py)、[审计表](../results/task4_4/audit.csv) | 检查排空、排序、配额、服务量、物理卡槽和重配费用 |
| [分析](../tools/task4_4_analysis.py)、[独立核验](../tools/task4_4_verify.py) | 主统计使用配对矩阵，独立脚本使用 Python 标准库和原始作业账本 |
| [arms.csv](../results/task4_4/arms.csv)、[summary.csv](../results/task4_4/summary.csv)、[pairs.csv](../results/task4_4/pairs.csv) | 各策略分钟数、按具名对照汇总的秒数、每窗配对 |
| [effects.csv](../results/task4_4/effects.csv)、[shapley.csv](../results/task4_4/shapley.csv) | 单开关比较和六种加入顺序的平均分摊 |
| [runs.csv](../results/task4_4/runs.csv)、[actions.csv](../results/task4_4/actions.csv) | 每次回放的指标和各策略合计的调度动作、费用、墙钟 |
| [响应表检查](../tools/task4_4_response.py)、[重放检查](../tools/task4_4_repeat.py) | 分离主机供给上界与实际效果，重跑 4601 的两种策略并比较确定性轨迹 |
| [跨型配对补充实验](../tools/task4_4_cross.py)、[补充结果](../results/task4_4/cross_pair/summary.csv) | 在原生换型保持启用时，只过滤新增跨型配对。补充组单独冻结并审计 |
| [绘图脚本](../tools/task4_4_plot.py) | 从验证摘要后的主表及补充表绘图 |

`gain_pct` 取 100 × (control 的 JCT 总和 − policy 的 JCT 总和) / control 的 JCT 总和，正值表示缩短。`mean_queue_s` 包含首次及中途等待。`mean_run_s` 为 JCT 减排队。`slot_reconfig_s` 排除首次启动，`slot_charge_s` 包含首次启动。P95 以所有作业合并后取最近秩。每次重抽以固定随机种子 3301 同步抽取八个完整窗口，允许重复，重新计算合并指标。5,000 个样本的第 125 和 4,875 个顺序统计量构成区间。
