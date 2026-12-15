# Task 3.7　复现命令与统计口径

[事前实验方案](task3_7_protocol.md) · [实验报告](task3_7_report.md) · [输入清单](../results/task3_7/freeze.json)

## 本机运行

从 ArenaCpu-publish 执行。使用与 [Task 3.6](task3_6_reproduce.md) 一致的 Python 3.10.10 模拟环境、官方 ae-eurosys 提交 87b09e9109158e351803a940ef089b75d581485a、离线性能数据库、Task 2.9 主机响应表、Task 3.2 参考清单、Task 3.3 GPU 速率表、Task 3.4 和 3.5 的开发冻结记录。保留旧工具源文件及其原始换行。只需要之前的代码和这些依赖，无需重跑 Task 3.6。环境中需有 NumPy、Matplotlib 和中文字体以生成图。原始 Arena 路径优先取 repos/arena，其次为同级 hetero-arena/repos/arena。生成、运行与审计可以统一指定 --arena。

已有结果在 results/task3_7。以下命令使用新的输出目录，以免改写原始运行。依次运行并检查退出码。要复核本次结果，将 $base 设为 results/task3_7，跳过生成和模拟步骤，先用 --verify 再做审计和分析。

~~~powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
$base = "results/task3_7_repeat"
& $py -B tools/task3_7_matrix.py --base $base
& $py -B tools/task3_7_matrix.py --base $base --verify
& $py -B tools/task3_7_run.py --base $base --workers 9
& $py -B tools/task3_7_audit.py --base $base --workers 4 --fresh
& $py -B tools/task3_7_analysis.py --base $base
& $py -B tools/task3_7_headroom.py --base $base --workers 4 --fresh
& $py -B tools/task3_7_witness.py --base $base
& $py -B tools/task3_7_diagnostics.py --base $base
& $py -B tools/task3_7_plot.py --base $base
& $py -B -m unittest discover -s benchmark/tests -p 'test_task3_7*.py'
& .\.venv-cpu-benchmark\Scripts\python.exe -B -m unittest discover -s benchmark/tests
~~~

每次回放独立启动 Python 进程，固定哈希种子和单线程 BLAS，隐藏 GPU。并发数可调低。--resume 仅跳过完整且冻结散列相符的回放，拒绝覆盖残缺目录。两项审计支持 --cache-only 提前核验已完成子集，正式检查去掉该参数。正式检查按原始记录与代码散列复用缓存，加 --fresh 强制重算。机器负载会影响墙钟耗时。

## 输入控制与配对分析

- [生成器](../tools/task3_7_matrix.py)按原文件顺序使用模拟原表中满足早期小卡条件的第 2049–3328 行。用 8 个种子分别固定每窗的作业顺序映射、模型、批量、请求 GPU 型号和主机模板。每窗 20 个等大分组，每组 8 个位置的模型与模板构成相同。四个配比的单卡组依次嵌套，每窗前 48 个随机位置总是请求一张卡。
- [回放器](../tools/task3_7_run.py)在新进程内替换输入读取路径及标签赋值。保留主机模型 K = 1.1 × 请求参考速度，每卡数据供给还与请求卡数相关。变更卡数比例会改变这两项标定和提交期跨度。扩卡上限组只在原生 _job_upgrade_search 的加倍分支将越过初始宽度时临时设置 disable_scaling 并复原。原始接纳、缩卡、恢复到请求宽度和换型仍可运行。
- [执行审计](../tools/task3_7_audit.py)独立重建 64 张输入表及主机标签，按原始记录重新核对工作量、速率、重配时间、节点预算、排队、完成时钟、卡数上限及已记录的决策。原生 trace_type 与 trace_filename 沿用 Philly 接口名，实际读取派生输入。每次用 mix、load、cpu、capped、seed、policy 和散列区分。审计没有重新生成全部候选或恢复所有未记录的邻居向量。
- [配对分析](../tools/task3_7_analysis.py)按全量 JCT 总和之比算缩短率，P95 对整批作业取最近秩，等待包括启动前和暂停后。相同设置合并 8 窗，不能跨压力、配比或预算将作业数相加。用随机数种子 3301 有放回配对抽取 8 窗，重复 5,000 次重算统计量，95% 区间取最近秩分位点。对照为零的相对值留空。逐窗胜利不含持平。扩卡模式的差值先计算各自相对同规则对照的改善，再用自由减限制，并在两模式同步抽窗。
- [独立复算](../tools/task3_7_diagnostics.py)从逐作业原始数据核验平均 JCT、P95、等待、超过 10% 变慢等指标。固定单卡人群统计和按资源敏感性及模型族的分解是事后诊断，各组有交叠。各组权重来自相应对照总 JCT。主机配额的同布局速率比较与 [Task 3.6 口径](task3_6_reproduce.md)一致。

## 3.7B 的可行机会与理论上界

[离线审计工具](../tools/task3_7_headroom.py)仅在通过执行审计的自由扩卡 Preview 历史上计算，不修改执行记录。每轮末已确定的 GPU 方案作为本轮起点，所有作业使用当时剩余工作和请求参考速率。令剩余样本数为 W、有效速度为 v、原重配损失为 d、额外动作损失为 e、请求参考速度为 u，进度的单位为参考服务秒。

\[
P=\min\{W,\ v(300-d-e)\}/u .
\]

每个作业的本轮进度均以剩余样本数封顶。分子为反事实进度减实录进度，分母是相应阶段所有运行作业的实录进度之和，包含不可移动的作业。完整排空后必须等于输入参考服务秒数的总和。每轮回到历史状态，不传递反事实结果，未计入等待者可能获得的收益。每组的配对窗口区间按进度总和之比重抽。下列数值都不能直接解释为 JCT 改善。

1. **不同节点之间的余缺。** 在另一轴保持不变时，让每个节点的作业退回不降低当前速率的最小配额。如果本节点仍不足以让目标作业升至下一有效档、同型号另一节点有足量余量，则计一个发生不均衡的作业轮。余量可以被多个作业观察到，不能直接相加作为可转移资源。
2. **同型号节点之间的动作。** 排除有跨节点作业的节点，保留当前卡数和型号。枚举整作业迁到足够空槽与两节点等宽作业对换。复用原 Planner.solve，对两端及所有同伴重算 CPU、缓存与有效速度。一次交换时两个迁移者各增加 min(10 × 卡数, 40) 秒损失，保留历史重配损失。收益小于等于 1e-7 参考秒的动作忽略。
3. **精确组合。** 一个节点一轮至多参加一个动作，构成加权匹配。每个节点对只保留该目标下最大的正边。按连通分量对节点集合做动态规划，取一个节点，比较跳过与配对任一相邻节点两种路径。每个分量至多 16 个节点。分别求不计新增成本、计成本、计成本且包括迁移者在内无人进度下降三种最优值。校验所选节点互斥，数值不低于贪心可行解，不高于各端点最大收益之和的一半。未施加额外的 Arena 全局迁移次数和候选生成限制，另列每轮全局只做一次动作的结果。
4. **同型号池化松弛。** 固定运行作业、GPU 型号、实际卡数、GPU 侧速率和已有损失。允许同型号节点间的主机预算无损池化，放宽物理放置约束。在每个非负 CPU 价格下，对每种缓存档最大化进度减核心成本，再按每卡增益对额外缓存做可分割背包，补回 CPU 预算的价格后取各价格中的最小值。现有表中高于第二档的缓存响应相同。跨节点瓶颈进度不高于各节点独立进度按卡数的加权平均，故松弛仍给出上界。该界可能较松，仅适用于上述固定条件。
5. **资源增加的假想上限。** cpu_only 或 ram_only 把该轴提升到响应表最高档，另一轴维持实录。joint_ceiling 将两者同时提升到表中最高档，gpu_only 去掉整个主机限制。此处不再约束现有预算。各项有交互，不能相加，也不能据此判断增加硬件后的实机收益。

## 见证与归档

[动作复算](../tools/task3_7_witness.py)在每个有正收益的回放中选取计费后额外进度最大的那一轮，把匹配中的所有迁移和交换同时应用于记录中的放置副本，重新检查端点、容量、受影响作业数、求解器配额和进度。按原执行器 HostModel.limit 重新估算各作业的有效速率，核对各动作和联合收益。结果写入 [witness_jobs.csv](../results/task3_7/witness_jobs.csv)。这些例子用于核验计算，不能代表典型收益。固定人群的实际 GPU 暴露见 [fixed_single.csv](../results/task3_7/fixed_single.csv)。

[输入清单](../results/task3_7/freeze.json)、[执行审计](../results/task3_7/audit.json)、[主结果](../results/task3_7/analysis.json)、[跨节点机会与见证](../results/task3_7/headroom.json)及[复算散列](../results/task3_7/checks.json)记录来源和指标。inputs、runs、ledger_cache、headroom_cache 目录保留在本机，可通过脚本重建。逐轮日志和事件中的作业别名只在该窗口内唯一。
