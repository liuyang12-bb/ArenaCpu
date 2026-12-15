# Task 3.5　候选配额试算与恢复机制实验方案

2026-12-14。沿用 [Task 3.4 的控制变量](task3_4_protocol.md)，在原升级与放置流程中研究三个问题。第一，预先算出候选对应的 CPU 核数和缓存配额后，能否选对更快的 GPU 方案。第二，恢复优先级能否少影响邻居及长尾。第三，已有的 CPU 调配能否替代没有净进度收益的扩卡。只验证目前已有的 Philly 回放，不启动新负载研究。

## 决策过程

每 300 秒结算上一轮工作和重配开销，沿用原 Arena 的到达、可行候选、GPU 型号与卡数搜索、AP 查询、排队保护及缩卡重试。沿用 Task 3.4 Recover，没有启用曾导致等待变长的接纳否决。政策输入只包括已出现作业的属性、当前资源、剩余工作、过去交付的进度和已知性能表。

1. 对到达放置的多选项和 Arena 返回的升级候选同时做共享评分及配额试算。共享预测沿用原 Host-Rank。试算复用执行侧 Planner.solve 逻辑，按作业别名排序、输入模板和 GPU 上限构造节点预算内的 CPU 与缓存方案，最大化对数相对速度之和，保留共享速度 80% 下限。独占节点、跨节点作业及有跨节点同伴的节点保留共享。试算覆盖发生变化的节点，并包括因同居作业跨节点状态改变而受影响的邻居。每个策略仅用指定分数作决定。
2. 比较新旧分配下一轮预计完成的参考工作秒数。对每个作业先取 GPU 速率与数据供给速率的较小值，扣除变更开销并以剩余工作量封顶。受影响作业增量求和得到净进度。到达阶段保留原有不损害邻居的替换条件，升级按分数、Arena 原 GPU 增益及原候选顺序决定。完整记录同一状态的候选次序变化。这种局部比较不能替代整批独立回放。
3. Recover 的原始加分仍取累计落后秒数、本作业下一轮进度增量、净进度增量中的最小非负值，并要求未达到目标速度且实际预测提速。启用保护时，排队非空或有邻居预计损失进度，额外加分为零。其他情况乘以 min(1, 作业预计 JCT / 在跑作业预计 JCT 的 P95)。预计 JCT 使用已过去时间与按目标速度完成剩余样本的时间之和。在每轮第一次有恢复候选时计算当下运行队列的 P95。它只能调整优先级，不能保证最终 P95 单调改善。
4. 对每个扩卡候选，用现有 GPU 布局做一次可执行的配额规划。如果当前配额下目标作业的速度同时超过完全共享与“固定当前内存、恢复共享 CPU”两种速度，且扩卡对目标作业和全体受影响作业的下一轮进度增量均不大于零，则 CPU 优先策略跳过该候选。其余作业照常竞争。所有候选都被跳过时结束此次升级。只有运行到轮末且实际保留合同才算兑现。原分配器本来就会分 CPU，跳过候选、改变胜者、最终少用的 GPU 小时必须分别检验。
5. 按原流程提交 GPU 放置并重新分配节点预算。用提交后的 GPU 布局在分配器运行前再预测一次配额，与实际核数、缓存和速度逐项核对。选中某作业后，同一轮可能继续调度而改变布局或邻居，因此还要比较该作业本轮最后一次选中时的预测与轮末速度。这个误差衡量模拟内部一致性，不代表真实训练吞吐误差。

## 对照和评价

| 回放名 | 节点规划参与候选排序 | 恢复保护 | CPU 优先 | 缓存可调 |
|---|---|---|---|---|
| share | 否，原 GPU 决策 | 无 | 无 | 否 |
| joint_retry | 否 | 无恢复加分 | 否 | 是 |
| recover | 否 | 原加分 | 否 | 是 |
| preview | 是 | 原加分 | 否 | 是 |
| protect | 否 | 是 | 否 | 是 |
| cpu_first | 否，仅检查是否应跳过扩卡 | 原加分 | 是 | 是 |
| combined | 是 | 是 | 是 | 是 |
| fixed_ram | 是 | 是 | 是 | 否，内存按当前占卡比例共享 |

前三组直接读取已审计的 Task 3.4 相同窗口、同预算、同种子的回放，逐项核对文件哈希、输入和版本。五个新回放都运行相同的双评分和观察逻辑。fixed_ram 仍然分配相同的节点总内存，CPU 可由规划器重新优化。另在同一布局、同一 CPU 核数上把缓存恢复为等比例共享，统计直接速度提高或降低的作业轮，避免把调度顺序和 CPU 改变归为内存收益。

先用 Philly 前 1,440 轮、每卡 6 核、种子 2901 开发。另跑仅附加诊断的 reference，要求与既有 Recover 的作业、逐轮执行、决策、接纳及额外不可行记录一致。核验后冻结源码哈希。主片段使用第 2,000–5,715 轮、952 个作业、1,280 张 GPU，每卡 3 或 6 核、62.5 GB，种子 3301–3305，各自排空。所有组合和失败均保留。五个种子只改变主机模板分配。Philly 片段及 75% 高需求分组已在前一阶段看过。

首要对照为 Recover，另与 Joint-Retry 和 Arena-Share 对比。按种子分别计算平均 JCT、最近秩 P95 与平均累计等待，再按种子等权汇总。正的缩短率和正的节省秒数都表示改善。持续报告各组超过 10% 的变慢比例、原请求卡数分组和高参考需求组。若平均改善主要依赖个别标签，或 P95、等待明显退化，不更换默认策略。10% 全负载改善是观察目标，不能用于筛除运行。

## 时间与误差

每个 schedule 调用记录墙钟秒数，单列执行调度逻辑的轮次与全部轮次的最近秩 P95。计入双评分和诊断日志开销，执行器 snapshot 中的后验复核及实际配额分配另计。评分时间区分共享、试算、包括候选比较在内的总时间。每轮试算记录节点求解请求和未命中缓存的求解数。绝对百分比误差以实际有效速度为分母，按作业轮加权。只对试算所用响应表和执行器的匹配度作判断，暂未校准真实硬件模型误差。

## 本地复现

从 ArenaCpu-publish 运行，使用和 [Task 3.4](task3_4_protocol.md) 相同的虚拟环境、官方仓库、原始轨迹、主机模板、Task 3.2 参考清单和 Task 3.3 GPU oracle。还需要 Task 3.4 的 dev 和 main 原始运行目录、完整审计、decision_audit.json、episodes.csv、transitions.jsonl.gz、dev/freeze.json。运行器在每个独立进程内固定哈希种子、单线程 BLAS 和 CPU-only 设置，检查已冻结的旧代码版本。原始运行与逐轮压缩日志留在本机。

以下回放命令用于新建实验目录。已有运行时保留原目录，直接从相应阶段的 audit 开始复核。运行器拒绝覆盖原始数据。复核可加 --fresh 跳过经过哈希核对的账本缓存。机器资源不足可减少并发数。

~~~powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
& $py -B tools/task3_5_run.py dev --policy reference
& $py -B tools/task3_5_run.py dev --workers 5
& $py -B tools/task3_5_audit.py --stage dev --workers 5
& $py -B tools/task3_5_trials.py --stage dev --workers 4
& $py -B tools/task3_5_trials.py --stage dev --reference
& $py -B tools/task3_5_realized.py --stage dev --workers 5
& $py -B tools/task3_5_analysis.py --stage dev
& $py -B tools/task3_5_telemetry.py --stage dev
& $py -B tools/task3_5_diagnose.py --stage dev
& $py -B tools/task3_5_plot.py --stage dev
~~~

检查开发结果和 [冻结清单](../results/task3_5/dev/freeze.json) 后启动主片段。并发与串行检查的审计范围相同。

~~~powershell
& $py -B tools/task3_5_run.py main --workers 10
& $py -B tools/task3_5_audit.py --stage main --workers 6
& $py -B tools/task3_5_trials.py --stage main --workers 5
& $py -B tools/task3_5_realized.py --stage main --workers 6
& $py -B tools/task3_5_analysis.py --stage main
& $py -B tools/task3_5_telemetry.py --stage main
& $py -B tools/task3_5_diagnose.py --stage main
& $py -B tools/task3_5_plot.py --stage main
& $py -B -m unittest discover -s benchmark/tests -p "test_task3_5*.py"
~~~

## 审计和结果文件

- [运行入口](../tools/task3_5_run.py)复用旧执行器和可行性保护。[配额试算](../tools/task3_5_preview.py)与执行器分别维护缓存。[策略](../tools/task3_5_policy.py)保存各候选的共享、试算、加保护共享、加保护试算四列分数。策略名 combined 在 Task 3.5 表示试算、保护、CPU 优先三项同时开启，与 Task 3.4 同名策略的含义不同。
- [执行审计](../tools/task3_5_audit.py)校验所有运行的工作量、速率、预算、队列和保护记录。audit.json 的 new 只计五个新策略，顶层合计还包括三组归档控制。不得将归档运行当作新增实验次数。
- [候选审计](../tools/task3_5_trials.py)核对 trials.jsonl.gz、decisions.jsonl.gz 和 events.jsonl.gz。共享与试算改选次数比较同一候选集的两种分数。保护或 CPU 筛除改选次数分别在相同状态下单独关闭对应开关。到达的邻居进度向量未完整保存，仅核验分数、原记录和获胜者一致性，升级可复算排名。trials.csv 记录次数，不能把同一作业的多次试探当作独立样本。
- [实际执行分析](../tools/task3_5_realized.py)使用最终 GPU 布局计算扩卡、达标及占用卡时。一轮内多次改动以最后执行的配置为准，重启时增加卡数也计扩卡。CPU 过滤后按作业轮合并，另列真正改变胜者的子集。GPU 小时按每个执行区间已分配卡数乘以 300/3600 计算，不能用未接受的候选卡数代替。
- [时间样本与误差](../tools/task3_5_telemetry.py)检查 timing.jsonl.gz 和 telemetry.json。selected 只覆盖最后一次被比较并选中、轮末仍运行的目标作业。stable_layout 进一步要求 GPU 型号、节点和各节点卡数未变。committed 使用最终放置且包含同节点所有作业的配额变化。
- [配对分析](../tools/task3_5_analysis.py)输出 runs.csv、pairs.csv、summary.csv、overhead.csv。[固定人群分析](../tools/task3_5_diagnose.py)按对照 Recover 的最长 5% 作业、曾排队作业和初始请求卡数分别拆分。分组之间有重叠。最长 5% 为每个种子对照中按最终 JCT 排序后向上取整个数，属于事后解释。sensitivity.csv 单列排除交换保护或额外拒绝后的敏感性结果。
- 主实验执行中观察到种子 3301 的等待较长，因此增加了事后的 leave_one_out.csv。它对每种策略逐一去掉一个标签种子，再对四组配对等权平均。没有据此更改回放规则和主表。
