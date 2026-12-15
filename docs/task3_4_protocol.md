# Task 3.4　缩卡接纳与恢复实验方案

2026-12-14。围绕 [Task 3.4 路线图](task3_4_roadmap.md)中的缩卡问题做增量实验。只修改外围模拟控制器，保留原 Arena、GPU/AP 供给表、主机曲线、作业工作量、候选搜索和节点配额分配器。

## 比较顺序

1. 对 Task 3.3 已保存的 Philly 数据复算直接重试作业的排队、运行、重配和恢复。另用已审计的 Helios 8 倍到达数据，分析等待时间在哪些阶段、哪些作业上增加。两者均为事后诊断。
2. 先跑 Philly 前 1,440 轮、每卡 6 核、标签种子 2901。额外用不加载接纳和恢复监控代码的 Retry-only、Joint-Retry 跑同样的工作量，逐作业比较并检查解压后的逐轮记录、候选选择、接纳和额外拒绝日志。七组全部排空且资源和进度审计通过后记录冻结哈希。
3. 主比较使用 Philly 第 2,000 到 5,715 轮（从零编号），每卡 6 核，3 核单列作敏感性对照。两档每卡均配 62.5 GB 内存，每档完整运行标签种子 3301–3305，每个种子都跑七个策略。这个片段在 Task 3.3 中已经看过，不能作为新到达负载的盲测。种子只重新分配同一批作业的主机响应标签。每个回放独立从空集群运行到全部作业完成。
4. 所有组共用冻结执行器、1,280 张异构 GPU、300 秒决策间隔、50% 敏感标签、1.1 供给倍率、按卡分摊数据、Arena 重配开销。沿用交换异常保护，并统一加上 Task 3.3 小集群实验的最终可行性复核。检查工作量、吞吐、CPU、内存、GPU 及选择记录。不丢弃失败用例或只保留变快的种子。

| 策略 | 相对上一阶段的定义 |
|---|---|
| share | Arena-Share，保留原 GPU 决策，各组使用同一主机受限执行口径 |
| host_rank | 主机感知排序，按共享份额执行 |
| retry_only | 加入排队保护和失败后减半重试 |
| joint_retry | 再启用节点 CPU、缓存动态规划，作为直接对照 |
| admit | 在 joint_retry 上只增加首次到达时的接纳判断 |
| recover | 在 joint_retry 上只改变已有升级候选的优先级 |
| combined | 同时启用两项改动 |

## 决策边界

对于首次放置失败、Arena 减半重试通过的到达作业，按当前运行队列的剩余迭代、最近一次速率与未扣完的重配费用预测释放轮次。尚无速率的作业不提供预计释放量。以当前空闲和逐批释放的总卡数覆盖原申请及已有等待需求的第一批释放估计等待 W。恢复 R 还要覆盖在跑作业相对原申请缺少的卡数，已结束者不再占用缺额。R 至少比 W 晚一轮。估计不模拟将来的拓扑、卡型可用性、其他作业抢占或精确 AP 变更。没有足够依据时沿用原规则。

按请求的参考 GPU 速率与每卡标准主机预算供给的较小值定义目标速度 F。实际小方案的共享预测速度记为 L，剩余样本为 B，小方案和完整方案的重配费分别记为 a、b。两条路径的连续秒数如下。

- 等候完整配置需要 W + b + B/F。
- 立即缩卡可以保持小方案运行 a + B/L，也可以在 R 时切换。切换前完成 min(B, L × max(0, R − a)) 个样本，未完成才加切换费用 b 和后续按 F 运行的时间。选择较短的路径。
- 仅在到达当轮、非重启、预测等候更早完成时否决本次缩卡。把原失败结果和迁移预算交还 Arena。后续排队重启不再否决，防止新逻辑反复延迟同一作业。原模拟器仍决定下一次放置时点。预测不读取未来到达和实际完成时刻。

恢复评分对真实提交的缩卡接纳对象累计少完成的目标服务秒。每个区间按目标速度下本可完成的样本量（不超过剩余工作）减去实际完成量，再除以 F。暂停和重配消耗也计入，超额进度可偿还欠账，下限为零。沿用原 Arena 释放、重启、到达及升级顺序，有排队时限制扩卡。只比较 Arena 已生成且通过可行性检查的升级候选，保留每作业原搜索给出的选项。新到达走原接纳流程，享有先于可选扩卡的放置机会。

候选原分数为受影响作业下一轮参考进度净增量，包含重配、邻居损失和工作封顶。目标当前未达标且候选预测有效提速时，仅对自身和合计增益均为正的方案加分。加分为累计欠账、自身进度增量、净增量三者最小值。已饱和且扩卡无效的候选没有额外优先级。额外记录固定内存、可用整节点 CPU 的乐观速度上界，不把上界当作实际可分配速度。提交后仍由原节点分配器调整真实配额。未将节点动态规划移入 GPU 候选搜索。

## 验收和统计

以同种子同预算的 Joint-Retry 为主要分母，对比三项改动。另报对 Arena-Share 的累计效果。计算逐种子平均 JCT、最近秩 P95 和平均累计排队秒数，再等权平均改善率或差值，正值代表缩短。排队含暂停。拆分等待与运行，报告更慢超过 10% 的作业比例、改选和未恢复计数。区分提出候选、被选、同轮最终落地。按作业或种子归因仅供定位，其他作业的时序可能随决策共同改变。

平均 JCT 即使变短，如果 P95 或平均等待出现明显退化，保留数据并定位失败场景，不将新规则设为默认。开发与主比较分开，不用主片段的最优种子、预算或作业子组挑选默认策略。Task 3.5 的配额预演和 Task 3.6 的独立验证留待后续。

## 本地复现

从 ArenaCpu-publish 执行以下 PowerShell 命令。依赖已有的 Task 2.9 主机曲线、Task 3.2 冻结运行清单、Task 3.3 的 oracle 与原始回放。旧数据对账还会读取 Task 3.3 的审计文件和 small_checked/x8。每个回放启动独立 Python 进程，固定 PYTHONHASHSEED 为 0，禁用 GPU 并限制 BLAS 为单线程。绘图使用微软雅黑、Noto Sans CJK SC 或黑体。原始日志不随文档复制。

运行器拒绝覆盖已有的回放目录。建议复现时将 $base 设为全新路径，已有原始目录可直接重做离线分析。下列命令使用本次实验的默认目录，省略目录参数时的默认行为相同。回放并发数可按可用内存调低。

~~~powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
$base = "results/task3_4"
& $py -B tools/task3_4_history.py --out "$base/history"
& $py -B tools/task3_4_pressure.py --out "$base/pressure"
& $py -B tools/task3_4_run.py dev --shadow --policy joint_retry retry_only --workers 2 --out "$base/dev/shadow"
& $py -B tools/task3_4_run.py dev --workers 7 --out "$base/dev/runs"
& $py -B tools/task3_4_audit.py --runs "$base/dev/runs" --out "$base/dev" --workers 6 --require-complete
& $py -B tools/task3_4_parity.py --dev "$base/dev"
& $py -B tools/task3_4_run.py main --cpu 6 3 --workers 10 --out "$base/main/runs"
& $py -B tools/task3_4_audit.py --runs "$base/main/runs" --out "$base/main" --workers 8 --require-complete
foreach ($stage in "dev","main") {
    $d = "$base/$stage"
    & $py -B tools/task3_4_analysis.py --runs "$d/runs" --out $d
    & $py -B tools/task3_4_decisions.py --runs "$d/runs" --out $d
    & $py -B tools/task3_4_episodes.py --runs "$d/runs" --out $d --workers 6
    & $py -B tools/task3_4_effects.py --out $d
    & $py -B tools/task3_4_plot.py --out $d
}
& $py -B tools/task3_4_controls.py --out "$base/main"
& $py -B -m unittest discover -s benchmark/tests -p "test_task3_4*.py"
~~~

## 数据口径与局限

- 每个回放目录下的 run.json 记录源码、依赖数据摘要及耗时。rounds.jsonl.gz 是最终执行状态，decisions.jsonl.gz 保存候选选择，admissions.jsonl 保存经验证接纳的重试。events.jsonl.gz 仅适用于包含缩卡的五组，记录原额度失败、可行缩卡方案和跟踪对象的升级候选。首次失败没有已分配的主机资源。重启预留方案可能在提交时发生变化，实际恢复必须从执行记录判断。
- rejections.json 只记最终可行性保护额外排除的方案。policy.json 中 retry.failed 包含因新规则而未通过的试探，intervention.veto 是其中的子集。两者不能相加。
- episodes.csv 每次运行每个作业一行。transitions.jsonl.gz 按运行合并压缩流，保留首次失败、接纳、暂停、重启、变更、首次机会、选中和完成等事件。没有候选日志的控制策略、未达目标的恢复时刻使用空值。0 表示同轮发生。首次恢复后有可能再次降速。
- 主要结果见 summary.csv 中 scope 为 all 的行。pairs.csv 中每个种子单列。1–4、8–16 及单独请求卡数行不可与全体行相加。每个重复标签只占相同权重，区间是对这五次标签分配做配对重采样得到的条件区间。sensitivity.csv 里的无交换异常和无额外拒绝子集只用于检查结果敏感性。
- decisions.csv 独立核算路径算术、候选速度、奖励和原获胜者。episode_summary.csv 配套逐轮复核累计欠账与剩余工作。forecast.csv 只比较实际选择路径的结果。被否决后第一次启动可能仍是小配置，接受后也可能永不恢复，未观测的另一条路径没有真值。decomposition.csv 互斥分为被试验策略否决、其余在任一侧缩卡、其余作业三组。各组累计节省秒数统一除以全体作业次，求和等于整批平均变化。
