# Task 3.6　复现与核对

从 ArenaCpu-publish 目录运行。当前实验目录为 results/task3_6。新实验使用另一个空目录，避免覆盖已有输入和逐轮记录。

## 运行依赖

- 本机沿用 [Arena 环境](environment_report.md) 的 Python 3.10.10、官方 ae-eurosys 提交 87b09e9109158e351803a940ef089b75d581485a、原始 traces、GPU 性能数据库和资源表。运行器优先读本项目 repos/arena，缺少时读同级 hetero-arena/repos/arena。也可为生成器、回放和审计同时指定 --arena。
- 需要已有的 Task 2.9 主机响应表、Task 3.2 的 r1440_c6_m62p5_s2901_joint_retry/run.json、Task 3.3 的 [GPU 速率表](../results/task3_3/oracle/gpu_rates.json)及其清单、Task 3.4 与 3.5 各自的 dev/freeze.json。旧策略实现和原始表的字节散列必须匹配，换行转换也会改变散列。新版将每次实验的原始输入与相应冻结记录关联，无需读取 Task 3.5 主实验的逐轮日志。
- 每个回放均在单独的进程中启动，固定 PYTHONHASHSEED 为 0，BLAS 限单线程，对进程隐藏 CUDA。并发数按本机容量选取。本次使用 9 个回放进程。在内存较小的机器上可以降低 --workers。绘图需要 Matplotlib 和中文字体。

## 重新运行

在 PowerShell 中逐条运行，遇到非零退出先检查对应错误。

~~~powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
$base = "results/task3_6_repeat"
& $py -B tools/task3_6_matrix.py --base $base
& $py -B tools/task3_6_matrix.py --base $base --verify
& $py -B tools/task3_6_run.py --base $base --workers 9
& $py -B tools/task3_6_audit.py --base $base --workers 4 --fresh
& $py -B tools/task3_6_analysis.py --base $base
& $py -B tools/task3_6_diagnostics.py --base $base
& $py -B tools/task3_6_widths.py --base $base
& $py -B tools/task3_6_plot.py --base $base
& $py -B -m unittest discover -s benchmark/tests -p 'test_task3_6*.py'
& .\.venv-cpu-benchmark\Scripts\python.exe -B -m unittest discover -s benchmark/tests
~~~

已有本机原始结果时把 $base 设为 results/task3_6，从 --verify 和审计开始，跳过新建输入和回放。单独核验已完成子集可以给审计加 --cache-only，不发布汇总。正式审计可复用已按原始数据和审计代码散列校验的缓存。--fresh 强制逐条重算。仅当已有运行目录完整、其余目标尚未创建时，回放器支持 --resume。程序拒绝覆盖残缺的运行目录。

## 文件与统计口径

| 文件 | 用途 |
|---|---|
| [freeze.json](../results/task3_6/freeze.json) | 主比较、代码版本、输入和拓扑散列、各窗口原始位置、模型和请求构成、轮数与实际名义负载 |
| inputs、runs、ledger_cache | 本机派生 CSV、拓扑、原始逐作业及逐轮日志、审计缓存。由脚本生成，不随汇总表分发 |
| [audit.json](../results/task3_6/audit.json)、[audit.csv](../results/task3_6/audit.csv) | 独立重建到达、工作量和标签，复核节点预算、GPU 布局、速率、重配损失、等待和已记录的决策 |
| [runs.csv](../results/task3_6/runs.csv)、[pairs.csv](../results/task3_6/pairs.csv) | 各回放的绝对量及各窗配对差值。run.json 内的 philly 和 simulate_trace_philly.csv 为 Arena 原生读取接口名，实际内容按 scenario、seed 和派生文件散列区分 |
| [analysis.json](../results/task3_6/analysis.json)、[summary.csv](../results/task3_6/summary.csv) | 主检验和全部配对。scope 取 all。1-4 与 all 重合，1、2、4 是初始请求子集。control 指实际分母 |
| [diagnostics.csv](../results/task3_6/diagnostics.csv)、[families.csv](../results/task3_6/families.csv) | 按原始作业复算整批 JCT 和等待，按模型族分解贡献。各族贡献之和等于全量平均 JCT 缩短百分点 |
| [widths.csv](../results/task3_6/widths.csv) | 事后按请求卡数复算各组贡献、实际分配卡数、扩卡、GPU 型号与卡时。每组的贡献等于该组缩短率乘以该组在对照 JCT 总和中的权重 |

同一场景和预算内，每个窗口两端使用相同作业、原始顺序、标签和时钟。比较汇总使用所有作业的均值之比，P95 取所有作业合并后的最近秩。5000 次配对重抽，每次有放回抽取 8 个窗口，同步抽取策略和对照的全部作业，重新计算比值及 P95。使用随机数种子 3301，取 2.5% 和 97.5% 最近秩。若某次重抽的对照等待为 0，则相应百分比区间留空，仍可用秒数比较。逐窗胜负不把持平算成获胜。loo 两列是逐一去掉一个窗口后的整批缩短率极值。

累计等待涵盖首次运行前和暂停后的等待。活动时间等于 JCT 减去累计等待，含模拟的重配损失。各项节省均除以对照的 JCT 总和，得到可相加的百分点。GPU 分配率以提交期已分配卡轮除以提交轮数和 320 的乘积，满卡率按轮数加权。共置占比的分母为已占用节点轮。统计调度耗时使用所有 schedule 调用，包含无决策轮、诊断与记录开销，未计入后续 snapshot 中实际求解配额的墙钟时间。并发会影响绝对耗时。

normalized_rate_gain_pct 固定已执行的 GPU 布局，逐作业轮计算当前配额和按卡共享配额的有效速率，各除以本作业的请求参考速率再分别累加，求两者的相对差。ram_delta_pp 固定实际 CPU，仅把内存改回共享，按相同分母计算速率差的百分点。两者都没有重放改变配额后的后续调度，不能解释成 CPU 或内存单独带来的 JCT 缩短率。

widths.csv 中的 mean_assigned_cards 以运行作业轮为分母。expanded_jobs_pct 按作业统计至少一次超过初始请求卡数的占比。各 GPU 类型的 active_pct 以运行作业轮为分母，limited_active_pct 是有效速率低于当轮 GPU 速率的作业轮比例。临时缩卡后恢复到原请求卡数不计为超过请求。记录覆盖提交和排空两段。
