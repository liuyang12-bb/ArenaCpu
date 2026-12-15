# Task 3.2 实验方法和复跑

[研究结论](task3_2_report.md) · [矩阵入口](../tools/task3_2_matrix.py) · [原始输出](../results/task3_2/runs/) · [上轮评分与时钟](task3_1_experiment.md)

## 研究问题与对照

检验两个可以分开回答的问题。在已有 GPU 放置下，调度器能否把节点里富余的 CPU 和缓存分给瓶颈作业？考虑放置、释放与等待队列的反馈后，能否同时缩短这批作业的平均完成时间和平均排队时间？

保留 Arena 的 EuroSys 2026 Artifact，分支 ae-eurosys，提交 87b09e9109158e351803a940ef089b75d581485a。只包装当前进程的 Crius 调度器和 [分段执行器](../tools/task2_9_simulate.py)。使用 1,280 张模拟 GPU、Philly 第 0–1439 轮、每轮 300 秒。794 个作业均跟踪到完成。停止到达后继续排空，最多再运行 250,000 轮。第 960–1439 轮称为高负载窗口，共有 263 个新作业到达。采用官方 GPU 查询和允许的估值回退，开启 enable_alpa 与 sched_with_opt。没有运行真实训练或增加 AP 搜索空间。

[主机响应](task2_9_experiment.md)沿用迁移自 Synergy 的半合成模板和 1.10 倍供给。以模型族、请求卡数及参考时长分层，50% 敏感标签，ResNet18、ShuffleNet 与 ResNet50 的响应迁移到 Philly 作业上。2901、2902、2903 只改变模板分配，作业和到达序列相同。每对比较要求 GPU 数据、时钟、工作量、标签、输入和预算相同。未在独立轨迹上检验。

| 策略标识 | GPU 决策 | 节点 CPU 与内存 | 等待时暂停扩卡 | 失败后缩卡重试 |
| --- | --- | --- | --- | --- |
| share | 原 Crius | 按当前占用卡数共享 | 否 | 否 |
| prop | 原 Crius | 按卡预留 | 否 | 否 |
| host_rank | Task 3.1 主机感知排序 | 共享 | 否 | 否 |
| joint | 同 Host-Rank | 主动分配两项资源 | 否 | 否 |
| queue_only | 同 Host-Rank | 共享 | 是 | 否 |
| joint_queue | 同 Host-Rank | 主动分配两项资源 | 是 | 否 |
| retry_only | 同 Host-Rank | 共享 | 是 | 是 |
| joint_retry | 同 Host-Rank | 主动分配两项资源 | 是 | 是 |
| reserve_retry | Host-Rank，扩卡预留 16 张卡 | 主动分配两项资源 | 是 | 是 |
| cpu_only | 同 Host-Rank | 只调 CPU，内存共享 | 否 | 否 |

- 主实验按每卡 3 或 6 核、62.5 GB 换算节点预算。每种预算和标签运行 joint、joint_queue、joint_retry、retry_only，种子 2901 另跑 queue_only。共 26 次。为分离主动分配的贡献，在第一批结果出现后补齐了 2902 和 2903 的四次 retry_only。分析将其作为探索性消融。
- 看到 3 核种子 2901 排队仍比 Share 长后，在全部三个 3 核场景追加 reserve_retry。单独报告这三次事后诊断，避免逐种子选择最有利的结果。
- 同预算的对照从[上一轮归档](../results/task3_1/runs/)读取，六组各有 Host-Rank 和 Arena-Share，另有种子 2901 的两组 Arena-Prop。Arena-Share 保留原 GPU 分配决定，同时使用本项目的主机执行上限。不能直接和不计主机瓶颈的原生模拟器日志相减。
- 内存实验按每卡 12 核、93.75 GB 单独运行 host_rank、cpu_only 和 joint，固定种子 2901。三者预算完全一致。本组观察在允许调 CPU 的基础上开放内存决策带来的增量，没有额外测试只调内存的策略。每卡 62.5 GB 是表格下限，满卡节点无法再借出内存。缓存敏感曲线只有每卡至少 12 核且内存达到 125 GB 才出现额外响应。93.75 GB 为 62.5 与 125 的中点，等分时仍落在低档，集中供给能使一半卡达到高档。这是有意检验机制的场景，不能用不同预算之间的差值估算内存收益。

## 主动分配的实现

[运行入口](../tools/task3_2_run.py)沿用 Host-Rank 到达评分、升级排序和停止条件。GPU 搜索按共享资源估计收益。到达或资源释放引发调度后，在 Arena 提交 GPU 放置、执行器结算进度前调用 [ActiveHosts.allocate](../tools/task3_2_allocate.py)。主动分配的结果作用于这轮执行速度，并通过完成时刻影响后续调度。无新事件时维持上次配额。GPU 搜索不会为每个候选放置再次求解 CPU 与内存。

装有 C 张卡的节点预算为 C 倍每卡核数和内存。若占用 U 张卡，在共享规则下，占用 n 张卡的作业分到两项总预算的 n/U。独占节点和有跨节点作业的节点都保持共享。只有同机多个单节点作业参与重分配。节点之间不能借用主机资源。

令 q 为原请求卡数，R 为固定参考吞吐，G 为当前放置的 GPU 吞吐，c、m 为该作业在节点上的总 CPU 和内存。按卡分片后执行速度单位为样本/秒。

    v(c,m) = min(G, 1.10 × R × n/q × F(c/n, m/n))

F 按两维分别向下查表。可用 CPU 档位为每卡 1、2、3、4、5、6、9、12、24 核，内存为 62.5、125、187.5、250 GB。超过表格上界使用末档，禁止低于下界。cpu_only 保持原共享内存。

[Planner.solve](../tools/task3_2_allocate.py)对每个作业剔除耗用更多且不更快的组合。要求当前放置下每个作业速度至少为共享速度的 80%。用二维多选背包动态规划，在节点总预算内为每个作业选一项，使各作业 log(分配后速度 / 共享速度) 之和最大。总收益不超过 1e−10 时保持原共享。达到同一速度后允许留空剩余资源。该目标衡量相对速度，无法保证平均 JCT、每个作业的最终慢化或排队时间。没有模拟修改配额、缓存预热和数据重载的时延。保留 Arena 的 GPU 调优扣费。

## 排队干预

1. [protect_pending](../tools/task3_2_run.py) 在等待队列非空时，仅于 _running_jobs_upgrade_trial 调用内临时禁止在跑作业扩卡，返回或异常时还原。保留同卡数换型、上游先尝试重启再升级的顺序和迁移预算。protected_trials 是触发保护的调用数，不能解释成实际阻止的扩卡次数。
2. [install_retry](../tools/task3_2_retry.py) 在原 _fit_one_job 为新到达或重启作业找不到方案时，最多额外尝试一次。按当前配额的一半向下取整，在复制的资源表上调用相同的搜索，结束后还原原配额对象。静态禁止缩放时不重试。上游还可以缩卡，返回时必须不少于初始请求的四分之一、不超过本次尝试规模，具备 _is_alloc_feasible 认可的布局和有效 GPU 时间。保留原工作量与迁移限额。没有绕过等待顺序。
3. [reserve_growth](../tools/task3_2_reserve.py) 在 joint_retry 上再限制可选扩卡。每步从已提交资源表读取当前全局空卡数。若目标作业翻倍后将剩下少于 16 张卡，本次搜索只允许换型。16 张等于集群卡数的 1.25%，对应这一窗口中最大的初始请求。新到达与重启可以用掉全部空卡，也没有保证余下的卡满足某种卡型或拓扑。只对可选扩卡设置限制。protected_searches 记录执行此检查并禁用扩卡的搜索调用数，可能包含本来就无法扩卡的作业。

admissions.jsonl 记录重试当时接受的方案，后续同轮仍可能换型、扩缩卡或调换位置。实际运行以 rounds.jsonl.gz 为准。重试会增加搜索调用，不能把 arrival_attempts 当作提交作业数。比较 joint_retry 与 retry_only 可检验相同排队规则下增加主动分配的效果。比较 joint_retry 与 joint_queue 检验增加缩卡重试的效果。每次改变决策都会改变后续轨迹，效果不可相加。

## 评估与核验

- [配对分析](../tools/task3_2_analysis.py)按作业核对输入。JCT 为完成减到达，等待包括首次开始前和暂停后的累计等待，均值含零等待作业。P95 按排序后第 ceil(0.95N) 项。改善率为 100 × (对照 − 策略) / 对照，节省秒数也以正为好。改善率只在分母非零时计算。各标签种子等权。beats_both 要求同一预算、种子下，平均 JCT 及平均等待相对 Host-Rank 和 Share 均严格下降。对照不全时留空。
- [时间分解](../results/task3_2/decomposition.csv)分别列出提交期与排空期的平均驻留时间节省，另列扣除等待后的 JCT 节省。按参考时长去掉最长 1% 即 8 个输入作业后再计算均值。同时固定对照中有等待的作业集合，观察这些作业的等待和 JCT，避免只比较两批不同的排队作业。
- [逐轮审计](../tools/task3_2_audit.py)逐节点汇总实际 GPU、CPU 和内存占用，检查分配档位、80% 下限和跨节点限制。独立读取 [Task 3.0 GPU 速度表](../results/task3_0/runs/c6_s2901/gpu_rates.json)，重算有效吞吐，逐作业核验等待、进度、调优扣费和完成。运行时未加载 GPU 执行模块。沿用原有快速跳过无事件轮及[可选换位保护](task3_1_experiment.md)，仅允许确认上游第 835 行特定异常且已提交资源表未变时跳过该未提交换位。发生保护的配对在 pairs.csv 标为 guarded。
- 同一条轨迹下固定实际 GPU 放置和同机作业，分别把两项主机资源还原为共享、只把内存还原为共享。normalized_rate_gain_pct 比较前者与实际的归一化吞吐总和，各作业每轮速度先除以自身 R。ram_gain_job_rounds 统计在实际 CPU 下比还原内存更快的作业·轮。这里没有扣调优时延、没有按剩余工作截断，也没有改变未来轨迹，不能把局部吞吐改善解读成闭环 JCT 改善。busy 是第 960–1439 轮正在执行的全部作业，busy_arrivals 是该窗口新到达的作业一直跟踪到完成。
- [验证入口](../tools/task3_2_validate.py)核验输入、代码及输出文件散列、升级胜者、重试规模和迁移预算、运行矩阵与审计完整性。按运行保存 audit 子目录，合并前再次核对结果文件。每个运行目录留存 run.json、jobs.json、metrics.json、policy.json、swap_events.json、逐轮及决策压缩日志、标准输出、错误输出和进度日志。

## 复跑

在 ArenaCpu-publish 下执行。使用同级 hetero-arena 的独立 Arena 环境和原始仓库，保留历史对照与 GPU 速度表。默认每个运行使用独立进程，固定 Python 哈希种子和单线程线性代数。将结果写入新的目录，矩阵拒绝覆盖非空目录。

~~~powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
$out = "results/task3_2/work/replay"
& $py -B tools/task3_2_matrix.py --list
& $py -B tools/task3_2_matrix.py --out "$out/runs" --workers 3
& $py -B tools/task3_2_validate.py --runs "$out/runs" --out $out
& $py -B tools/task3_2_analysis.py --runs "$out/runs" --out $out
& $py -B tools/task3_2_examples.py --out $out
& $py -B tools/task3_2_plot.py --out $out
& $py -B -m unittest discover -s benchmark/tests -p 'test_task3_2*.py'
~~~

只复跑一组消融时，为矩阵和验证命令同时增加 --cells r1440_c6_m62p5_s2901_joint_retry r1440_c6_m62p5_s2901_retry_only，再用分析命令输出配对结果。此时跳过需要其他运行的示例与图。分批验证完整矩阵后，可用 --merge 合并逐次审计。
