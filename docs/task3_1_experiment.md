# Task 3.1 闭环实验方法和复跑

[结果与判断](task3_1_report.md) · [实验矩阵](../tools/task3_1_matrix.py) · [完整输出](../results/task3_1/) · [上阶段机会审计](task3_0_report.md)

## 本轮具体检验什么

固定节点、候选搜索与迁移预算，比较改变新作业的落点、在跑作业获得升级的顺序及停止条件后，对同一批作业完成时间的影响。每次决策改变下一轮的进度、完成、资源释放、等待队列与搜索输入。不同策略只共享外生输入，各自在自己的状态上求解。这里的“原始决策”指 Crius 的 GPU 决策与搜索逻辑，执行时钟统一采用 [Task 2.9 分段执行器](../tools/task2_9_simulate.py)，因此数值不能和原版未施加主机上限的吞吐日志直接相减。

| 组别 | 到达 | 在跑作业升级 | 主机资源 |
| --- | --- | --- | --- |
| Arena-Prop | Crius | Crius | 按已分配卡数预留 |
| Arena-Share | Crius | Crius | 按节点已用卡数共享 |
| Arena-Idle | 目标节点最小空闲比例 | 同一指标排序，有可行方案则继续 | 共享 |
| Arena-GPU-Norm | 归一化 GPU 进度 | 同一指标排序，净收益不足则停止 | 共享 |
| Arena-HostAware | 归一化有效进度 | 同一指标排序，净收益不足则停止 | 共享 |
| Host-Upgrade | Crius | 同 HostAware | 共享 |
| Host-Arrival | 同 HostAware | Crius | 共享 |
| Host-Rank | 同 HostAware | 同 HostAware 排序，允许非正收益步骤 | 共享 |
| GPU-Rank | 同 GPU-Norm | 同 GPU-Norm 排序，允许非正收益步骤 | 共享 |

Host-Rank 是在发现短窗退化后增加的诊断消融。它与 HostAware 唯一的决策差异是升级搜索的停止门槛。它不能当作独立检验中预先指定的主方法。[GPU-Rank](../tools/task3_1_gpu_rank.py)是匹配这一停止条件的 GPU 评分对照。代码中的策略标识依次为 prop、share、idle、gpu_norm、host_aware、host_upgrade、host_arrival、host_rank、gpu_rank。

### 数据和预算

- 固定 EuroSys 2026 Artifact 的 ae-eurosys 分支提交 87b09e9109158e351803a940ef089b75d581485a、1,280 张模拟 GPU、官方 Philly、Crius、开启 enable_alpa 和 sched_with_opt。仅离线查询，无训练、无 GPU 运行时。输入哈希写入每个 run.json。
- 保留 [半合成主机曲线和参考配置](task2_9_experiment.md)。每卡按 3 或 6 核、62.5 GB 折算设备所在节点总预算。两档中敏感标签均为 50%，按模型族、请求卡数和参考时长分层。敏感组轮换 ResNet18 与 ShuffleNet 的响应，低敏感组使用 ResNet50 响应。这些是迁移到 Philly 任务上的外部响应模板。主机内存只对应缓存响应，不模拟常驻内存下限和 OOM。
- 独立低负载窗口接收第 0–239 轮的 86 个作业。长窗口接收第 0–1439 轮的 794 个作业并保留所有历史积压，其中第 960–1439 轮到达 263 个。两窗各自独立分层，不能将短窗当成长窗的同标签前缀。每一轮为 300 模拟秒。停止提交后继续排空，最后一行是空快照。上限 250,000 个额外间隔，未排空直接报错。
- 种子 2901 运行两档核数和全部五个主对照。长窗另做两种单一决策消融。两窗都补跑 Host-Rank。长窗种子 2902、2903 起初只配对 Share 和 HostAware，检验主问题的标签敏感性。看到 6 核 2901 的 Host-Rank 正收益后，另补两种子、两档 CPU 的四次 Host-Rank 检验，长窗 2901 另加两档 GPU-Rank。[分析清单](../results/task3_1/analysis.json)中这些组缺省的策略不计入统计。共 12 次短窗、30 次长窗。
- 同一提交窗口、核数、种子下检查每个作业的 ID、提交时刻、批量、模型、迭代数、请求卡数、参考配置及来源、模板、供给与共享设置。种子只变模板标签，所有长窗共用同一批作业。标准配置没有独立留出 Trace，没有基于作业条数或轮数求显著性。

### 在线决策

[策略文件](../tools/task3_1_policy.py)只操作当前 Python 进程的调度器实例。使用上轮已提交槽位、当时可见的任务属性、剩余工作和试放置表。标签与初始参考值由输入生成器预先固定。评分器没有读取后续到达、其他策略的决策或作业完成时间。评分与执行是两个独立调用，采用相同的半合成响应表和 GPU 查询，属于响应已知的理想预测假设。

令 q 为初始请求卡数，n 为试放置卡数，R 为该作业固定的参考吞吐，K = 1.10 R。节点 i 的装机卡数为 Cᵢ，已用卡数为 Uᵢ。共享时每张在跑卡获得基准 CPU 和内存各自乘 Cᵢ/Uᵢ 的份额，Prop 倍率恒为 1。按卡分片，主机可供给速度为 K × n/q × minᵢ Fᵢ，其中 Fᵢ 为按两维向下查表的响应。执行速度为该上限与 Arena 原生 GPU 速度的较小者。官方回退允许参与，直接命中和回退的 GPU·轮分别记账。无法取得有效速度的到达备选不参加改选，原方案无法评分时保持原选择，升级时不给无法评分的候选填值。

对每个被影响作业计算下一轮推进量

    P = min(剩余样本数, 预测速度 × (300 − 调优秒数)) / R
    候选分数 = 所有受影响作业的 P 之和 − 维持当前试放置时的 P 之和

单位为请求参考配置下的等效秒。GPU-Norm 用纯 GPU 速度，HostAware 用有效速度。两者都计算源、目标以及连带迁移节点上的同机作业。若得到本轮开始时未占有的物理卡位，调优成本取 min(10 × 新总卡数, 40) 秒。试放置可以多次变化，执行器按最终物理槽位变动实际收费。Idle 比较目标作业使用的所有节点中最小的空闲卡比例，不做主机预测、迁移扣减或同机进度保护。

1. 到达时，在非 verbose 模式下捕获 _fit_one_job 即将使用的可行方案列表。保持原接纳、优先顺序和重启，不改变迁移预算与方案的对应关系。多方案时仅在分数高于当前最优且不使任何其他作业的预测进度低于原选项时替换，容差 1e−8。这个保护适用于 GPU-Norm 和主机评分，不能保证后续公平性。
2. 升级时，保留 _job_upgrade_search 为每个作业给出的一个最佳正 GPU 收益方案，并检查 _is_alloc_feasible。_running_jobs_upgrade_trial 仍执行原循环和提交，在不同作业间按新分数选优。同分优先原增益，再按扫描顺序。GPU-Norm 与 HostAware 要求净分大于 1e−8。没有这样的候选就停止本次升级循环。只重排当前能通过搜索的作业，不引入新布局或完整 AP 搜索。
3. [Host-Rank 消融](../tools/task3_1_rank.py)在单进程同步升级循环内临时把上述门槛设为负无穷，返回或异常时恢复。到达的比较阈值不变。每一轮仍遵守 Crius 原本的升级步数和迁移限制。所有策略都保留原始 GPU 数据库与性能预测函数。

### 计时和校验

[启动器](../tools/task3_1_run.py)复用 Task 3.0 的[数据结构索引](../tools/task3_0_fast.py)、[只读加速](../tools/task3_0_fast_extra.py)与[可选换位保护](../tools/task3_0_guarded.py)。只有上游 scheduler.py 第 835 行指定断言、目标确为空槽且已提交资源表未变时，放弃一次未提交的换位。每次保留原始时间、作业、节点和已提交放置散列。所有组使用同一入口，实际触发的配对标记 guarded，不能声称其全程没有兼容处理。

无新到达、无完成、无分析中作业、未开启 DDL 和额外 profiling，且无原生跨轮调优欠时，才可略过当轮无需决策的资源表复制与 GPU 展示查询。仍逐轮调用原执行器的进度推进、队列和执行时间更新，并写完整快照。原生诊断查询计数可能减少。可在单次启动器加 --no-fast-quiet 关闭此优化。墙钟含索引、候选记录和本机并发干扰，不用于调度器加速比。

- [历史复验](../results/task3_1/validation/)对四次短窗 Prop、Share 全程核对逐轮记录、作业表与非墙钟指标。六次长窗 Share 与 Task 3.0 核对最初 1,440 行。历史固定截点不参与本次 JCT 估计。Prop 原先将 CPU 核数写成浮点数，本轮为整数，例如 12.0 和 12。因此逐字节检查 passed 为 false。补充检查先逐行要求 JSON 数值完全相等，再只将每个节点 CPU 数转成浮点数，要求重编码后与旧日志逐行一致。结果另存 values_passed，不改原始记录。
- [升级顺序检查](../tools/task3_1_chains.py)比较 HostAware 与 Host-Rank 的第一处日志分叉，核对相同候选以及当轮最终执行。另数 Host-Rank 同一轮内相邻两条、受益作业相同、第一条得分不超过门槛、第二条超过门槛的升级。该频数不能直接换算成 JCT 改善，也不能把轨迹分叉后的候选当成另一条路径上的已知选项。
- [逐轮审计](../tools/task3_1_audit.py)重算每个作业的执行及等待轮数、进度与扣费，核对完成时刻、GPU 来源计数、最终空队列、升级胜者与程序及输入散列。[持续时间](../tools/task3_1_duration.py)从改选当轮最终快照起，数受益作业在相同节点和每节点卡数上连续运行的轮数。0 表示同轮已被覆盖。这不保证物理槽位、共享份额、速度或收益不变。
- JCT 为完成时刻减到达时刻，排队包括被暂停后的等待。P95 按从小到大第 ceil(0.95N) 项。改善率为 100 × (对照 − 策略) / 对照，正值表示缩短，分母为零时留空。多种子按每个配对改善率等权平均。[分解](../tools/task3_1_decompose.py)把同一批作业在系统内的时间按截止点切为提交期和排空期。去尾检查按输入参考时长预先排序，剔除 ceil(0.01N) 个最大值。

## 复跑

在 ArenaCpu-publish 目录使用 PowerShell。官方仓库和虚拟环境位于同级 hetero-arena 下。默认读取保留的 Task 2.9 性能目录和 Task 3.0 历史记录。下例把复跑结果写入新的目录，以免覆盖归档。

~~~powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
$out = "results/task3_1/work/replay"
& $py -B tools/task3_1_matrix.py --list
& $py -B tools/task3_1_matrix.py --out "$out/runs" --workers 3
& $py -B tools/task3_1_analysis.py --runs "$out/runs" --out $out
& $py -B tools/task3_1_decompose.py --runs "$out/runs" --out $out
& $py -B tools/task3_1_chains.py --runs "$out/runs"
& $py -B tools/task3_1_audit.py --runs "$out/runs" --out $out
& $py -B tools/task3_1_duration.py --runs "$out/runs"
& $py -B tools/task3_1_plot.py --out $out
& $py -B -m unittest discover -s benchmark/tests -p 'test_task3_1*.py'
& $py -B benchmark/tests/test_task3_1_policy.py --check-archive
~~~

只复跑一对时，给矩阵命令加 --cells r1440_c6_s2901_share r1440_c6_s2901_host_aware，给审计命令加相同参数。矩阵启动器为每次运行配置单独进程、固定哈希种子及单线程线性代数，拒绝覆盖非空目录。只分析这一对时跳过升级顺序检查和全矩阵汇总图。

[逐次运行](../results/task3_1/runs/)下每个目录保留 run.json、metrics.json、jobs.json、policy.json、swap_events.json、rounds.jsonl.gz、decisions.jsonl.gz、stdout.log.gz、stderr.log 和 progress.log。没有开启相应评分的对照没有候选日志内容。进度日志列依次为已写轮数、累计墙钟秒、在跑作业数、等待数、累计无事件轮数和换位保护次数。单次决策日志的原索引只表示在该策略自己的当前状态下同一候选集中的原排序，不等于独立 Share 轨迹的实际动作。
