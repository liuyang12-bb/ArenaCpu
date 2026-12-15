# Task 4.5　三级启动队列的复现与核验

[研究报告](task4_5_report.md) · [预先固定的规则](task4_5_protocol.md) · [上游负载和时钟](task4_3_sources.md) · [上游归档依赖](task4_4_reproduce.md)

## 环境与输入

使用 `ArenaCpu-publish` 根目录和独立的 Arena Python 3.10.10 环境。上游为 `..\hetero-arena\repos\arena` 中的 `ae-eurosys` 提交 `87b09e9109158e351803a940ef089b75d581485a`，沿用任务 4.4 的 NumPy、SciPy、Matplotlib 与求解器，不依赖 GPU。此处不启动真实训练。

[矩阵脚本](../tools/task4_5_matrix.py)通过 Task 4.4 的校验器追溯 4.3 正式主窗、4.4 的代码签名和之前的性能表。须保留这些规范目录及本机归档，单独使用汇总表无法还原模拟。首次复现时先按上游说明生成或恢复这些归档。新实验只引用同一份训练轨迹、拓扑、资源敏感性标签、GPU 速率和主机模板。新增的业务优先级记录保存在 [levels](../results/task4_5/levels) 下。

每窗作业按其固定序号 `job_001` 至 `job_320` 命名。按字符串 `arena-mq-45/{seed}/{alias}` 的 SHA-256 字节序从小到大排列，按照预设人数依次分配 1、2、3 级。级别与耗时、卡型和模型无关，有限样本仍可能偶然不均衡。调度只读取已经到达的作业。所有场景均从相同输入重跑，无旧策略结果混入新的对照。

## 从现有结果复核

在 PowerShell 运行。第一条验证冻结清单，第二条独立核对逐作业、逐窗口与汇总统计并重写验证摘要，第三条执行本轮单元测试。

```powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
& $py -B tools/task4_5_run.py verify
& $py -B tools/task4_5_verify.py
& $py -B -m unittest discover -s benchmark/tests -p "test_task4_5*.py"
```

如要重做完整逐轮核验，可先运行 `& $py -B tools/task4_5_audit.py --workers 4`。省略 `--resume` 会逐一重建全部槽位、配额和优先级顺序。

## 从头运行本轮

以下命令写入另一目录，不覆盖既有实验。正式主回放使用 12 个进程，每个回放只运行一个策略、场景和种子。数值库每进程单线程，固定 Python 哈希种子 0。可减少并发以降低主机负载。墙钟耗时取决于机器和并发度，不作为模拟性能收益。

```powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
$base = "results/task4_5_repeat"
if (Test-Path -LiteralPath $base) { throw "Use a fresh directory" }
function Invoke-Arena45Step {
    & $py -B @args
    if ($LASTEXITCODE -ne 0) { throw "Task 4.5 step failed" }
}
Invoke-Arena45Step tools/task4_5_run.py start --base $base --workers 12
Invoke-Arena45Step tools/task4_5_audit.py --base $base --workers 6
Invoke-Arena45Step tools/task4_5_analysis.py --base $base
Invoke-Arena45Step tools/task4_5_verify.py --base $base
Invoke-Arena45Step tools/task4_5_paths.py --base $base
Invoke-Arena45Step tools/task4_5_repeat.py --base $base
Invoke-Arena45Step tools/task4_5_plot.py --base $base
```

`start` 可以拆成 `freeze` 和 `run`。可加 `--limit 6` 先试一个窗口的六组策略，之后用 `run --resume` 补足全部回放。程序不会覆盖部分写入的回放。运行期间可使用 `task4_5_audit.py --partial --resume` 分批预核验，完成后去掉 `--partial` 才生成正式审计表。预核验缓存同时检查脚本、数据、原始文件与缓存自身摘要。

## 调用路径和复核范围

- [回放入口](../tools/task4_5_run.py)在进程内安装[队列适配器](../tools/task4_5_queue.py)，然后安装物理槽位观察器，再启用对应的资源策略。原仓库无改动。Share 使用原生 GPU 搜索与按卡共享主机资源，Joint 使用 4.4 的联合资源策略。所有尝试都经过 Arena 的 `_fit_one_job`。入队顺序完全由三级适配器给出，原 4.4 的新作业和重试排序钩子不会再次运行。
- 同轮有完成和到达时，完成事件先释放资源并尝试整理，旧的 RESTART 阶段不接纳作业，再由 FIT 阶段统一接纳所有未启动者。当轮仅有完成时，由 RESTART 执行统一接纳。新作业仍保留新到达身份，以便联合策略只对真正的新作业做首次配置。存量运行作业不再进入等待列表。
- 启动阶段每轮从 4096 全局预算和 256 局部预算开始，成功提交时沿用剩余预算。配对升级仍受原有 10 步上限约束。执行器按物理槽位新归属收取启动与重配成本。每次重配最多扣 40 秒，一轮 300 秒。工作量用模拟器已知剩余量。
- [审计工具](../tools/task4_5_audit.py)从 GPU 卡槽变化、作业完成记录和原始提交表独立推导新启动者，验证每个事件的候选顺序、成功者、停止条件、晋级、暂停次数。独立重算各节点的 CPU 和缓存配额、有效速度、工作量、费用和 JCT。[独立统计核验](../tools/task4_5_verify.py)只用标准库直接读逐作业文件复算平均值、P95、逐窗差异、区间及初始三层统计。[独立复跑](../tools/task4_5_repeat.py)重放均衡 4601 的 Share-FIFO 和 Joint-Short，比较队列、逐作业、解压后的逐轮执行及物理槽位，联合策略还比较规划目标和配对。
- 主结果为 [summary.csv](../results/task4_5/summary.csv)，逐窗为 [pairs.csv](../results/task4_5/pairs.csv)。`gain_pct` 按 100 × (对照 JCT 总和 − 策略 JCT 总和) / 对照 JCT 总和计算。正值表示缩短。以窗口为单位配对抽样，固定种子 3301，有放回抽 8 窗，共 5,000 次。取第 125 和第 4,875 个有序统计量。任务级 P95 合并各窗作业后取最近秩。
- [arms.csv](../results/task4_5/arms.csv) 用分钟列出各策略。其它表中 `_s` 表示秒。[tiers.csv](../results/task4_5/tiers.csv) 按初始等级报告，[actions.csv](../results/task4_5/actions.csv) 中 `mq_level_*_starts` 按实际启动时等级统计。`mq_promotions` 为晋级总级数，`mq_promoted_starts` 为至少晋升一级的作业数。`mq_backfill_starts` 为本次事件中首次尝试失败后同级作业中成功启动的数量。[paths.csv](../results/task4_5/paths.csv) 区分改序机会与实际改序，跨等级以当时有效级别为准。
- [实验清单](../results/task4_5/freeze.json)、[逐次审计](../results/task4_5/audit.csv)、[签名](../results/task4_5/audit.json)、[统计复核](../results/task4_5/verification.json) 和 [复跑记录](../results/task4_5/repeat.json) 随结果保存。大型逐轮结果在本机 `results/task4_5/runs`，按场景、种子、策略命名，队列事件见每个目录下的 `queues.json`。
