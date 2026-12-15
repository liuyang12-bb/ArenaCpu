# Task 3.9　Arena 模拟器迁移、重配与排队规则

核对对象为 [sjtu-epcc/arena 的 ae-eurosys 提交](https://github.com/sjtu-epcc/arena/tree/87b09e9109158e351803a940ef089b75d581485a) `87b09e9109158e351803a940ef089b75d581485a`，以及本项目沿用的 Arena-Share。以下仅审查离线模拟路径，未运行新实验。上游链接固定到该提交，数字均为源码行号。

**比较时要分开三种计数。** RHD 搜索轮数约束候选生成。物理 GPU 槽位的前后差集决定哪些作业付费。作业是否排队由本轮最终是否运行决定。三者之间没有固定换算关系。若要把收益归因于相同 Arena 搜索机制下的评分或主机分配改进，应保留 Arena 的事件、队列、搜索和最终放置流程，并让两边共用 Arena-Share 的执行账本。

## 一轮里谁能重排

[模拟器 245–283](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/simulator.py#L245-L283) 和 [TraceManager 63–85](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/trace_manager.py#L63-L85) 将到达时间落在窗口右端点的作业纳入当前轮。以第一个时间戳为原点，整数秒到达轮为 `max(0, (t - origin - 1) // 300)`。提交使用本轮调度时钟，同轮按输入顺序稳定排序。见 [Scheduler 145–147](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L145-L147)、[467–501](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L467-L501)。作业初始卡数单独保存，执行中会另写当前配额。

[Scheduler.schedule 3462–3533](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3462-L3533) 先推进上轮执行，记录刚结束作业的 JCT 与累计排队，再读取调度前的集群资源状态表（CRS）。此时已完成作业仍占据其物理槽位，释放发生在后面的完成阶段。

| 触发条件 | 处理顺序 | 源码 |
|---|---|---|
| 有完成 | 释放资源和更新决策队列，尝试改善跨节点局部性，重试等待者。如果没有新到达和正在 profiling 的作业，再试升级。最后消除不必要的整节点搬迁。 | [3362–3396](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3362-L3396)、[1260–1324](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1260-L1324) |
| 有到达 | 按提交优先级依次试放新作业，再试运行作业升级，再消除不必要的整节点搬迁。同轮也有完成时，此阶段在完成阶段之后。 | [3254–3360](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3254-L3360) |
| 没有到达或完成 | 不因仍有等待者就发起重排。Share 静默轮仍推进工作量、更新时钟和等待时间，清除上一轮收费集合。 | [task3_1_run.py 21–43](../tools/task3_1_run.py#L21-L43)、[100–108](../tools/task3_1_run.py#L100-L108) |

处理结束后，时钟前进 300 秒，更新等待和执行计数，然后比较整轮初末的 CRS。中间尝试次数、是否临时清空某个候选表都不直接产生费用。上游 [768–862](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L768-L862) 在同型、原先占整节点且节点数和每节点宽度等条件满足时，尝试还原旧位置。最终差分必须在该步骤后进行。

## 迁移额度如何产生、消耗和重置

[常量 105–129](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/macro/macro_def.py#L105-L129)、[150–156](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/macro/macro_def.py#L150-L156) 与 [Scheduler._get_migration_num_bound 1330–1349](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1330-L1349) 给出实际值。每次调用返回全局余额 4096，表内每个目标的局部上限 256。函数注释中的按卡数相除和取对数公式已经注释掉。这里的“全局”限于传递同一份余额的搜索路径。

1. [1796–1852](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1796-L1852) 可先移除目标在候选表内的旧占位。[1673–1724](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1673-L1724) 检查首选局部性和数据库可行性，先试空节点，再试部分占用节点。直接成功时原额返回，哪怕目标最终迁到了另一台机器。
2. 若需要整理碎片，[1726–1794](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1726-L1794) 最多循环 `min(当前全局余额, 局部上限)` 次。一次 [RHD 调用 1577–1597](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1577-L1597) 能处理多对同型节点，也可能没有实际迁动。一轮调用计一单位。达到首选局部性时返回扣去循环次数后的余额。用尽后尝试放宽局部性，成功扣满本次额度，失败返回输入余额。
3. [1599–1651](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1599-L1651) 逐次减半每节点宽度，跳过超出节点容量的宽度，在可行性检查失败时提前返回。合法放置要求同一作业 GPU 同型、各节点等宽，见 [599–633](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L599-L633)。只枚举单节点和多个整节点会少掉部分放宽布局。
4. 未采纳的候选也会调用 RHD，实际向后传递的是所选方案的剩余预算。局部上限按目标从表中取用，没有逐轮累积的“每作业已迁移次数”扣减表。用每轮最多 256 个变更作业代替这段逻辑，在 128 卡集群上甚至无法限制同时在跑的作业数。

| 阶段 | 何时重新取额度 | 额外约束 |
|---|---|---|
| 改善跨节点局部性 | 有部分占用的跨节点作业时取一次，采纳正收益方案后延续剩余额度 | [1854–1884](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1854-L1884)、[1942–1977](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1942-L1977)。虽有弃用注释，完成阶段仍显式调用 |
| 恢复等待者 | 每次进入重启循环且仍有等待者时重新取额，成功后跳出内层扫描，下一次循环重新取额 | [2734–2751](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L2734-L2751)、[2857–2863](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L2857-L2863)。默认最多 100 次迭代，一次最多恢复一个作业 |
| 处理新到达 | 本批一次，每个接纳成功的作业传递选中方案的余额 | [3268–3283](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3268-L3283)、[3295–3315](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3295-L3315) |
| 升级 | 每次进入非空升级阶段重新取额，各候选从该步相同余额试算，采纳后更新余额 | [3012–3088](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3012-L3088)。最多 10 步，每步采纳一个作业的升级，可重复选到同一作业 |

**候选路径也有限制。** [3116–3172](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3116-L3172) 先尝试当前配置，失败或局部性放宽才进入降配搜索。默认模拟深度在运行作业不超过 150 个时为 3，超过时为 2。Share 启动时清除 `DOWNGRADE_MAX_DEPTH` 覆盖值。缩卡按半数进行，[1996–2030](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1996-L2030) 可以只释放原有槽位。[2912–3010](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L2912-L3010) 的升级采取同卡数换型号，或同型号加倍到最多 16 卡，要求收益为正。[Task 3.7 的上限开关](../tools/task3_7_run.py#L20-L34) 只在 `capped` 组限制加倍超过原请求。自由扩卡组允许超过初始请求。不能将所有可查询的最终配置都视为从当前状态一步可达。

## 等待、暂停与进度

- [3291–3346](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3291-L3346) 将新作业放入决策队列。放不下的作业进入等待队列。队列中还有其他作业时，新接纳者可能成为机会运行者（`is_opportunism`），前面的普通等待者被标为阻塞者（`is_blocker`）。实际运行列表与决策队列可以重叠。
- [2579–2640](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L2579-L2640) 允许阻塞者在试放时将其后机会运行者的槽位置为可用，保留 owner 以便恢复。普通等待者没有这项优先权。[2747–2848](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L2747-L2848) 按决策队列扫描，在同次扫描中跳过已失败的相同模型和批量组合。若恢复成功，冲突的机会运行者即使只丢失部分卡，也会清空全部占位并暂停。任意剔除普通运行者会扩大调度自由度。
- [2642–2706](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L2642-L2706) 恢复时更新队列与标志。暂停时设置 `iter_num = remained_iter_num`、清空 `resource_alloc` 并回到等待队列，没有在这里清零 `exec_time` 或累计等待。恢复后是否收费仍由初末物理槽位决定。
- [423–461](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L423-L461) 对每个最终等待者累加 300 秒，包含暂停后的等待。首次直接运行者为零，之后恢复不抹除旧等待。运行中的调优时间属于执行区间。关闭 profiling、无丢弃的完整回放应按作业核对 `JCT = 完成边界时钟 - 提交边界时钟 = 排队秒数 + 300 × 运行轮数`。结束只在整轮边界结算。

## 哪些变化会收费

[1118–1147](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1118-L1147) 与 [3503–3513](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3503-L3513) 遍历每个物理 `(node_id, gpu_id)`。只要状态或所有者改变，就把**新所有者**加入本轮集合，排除空值和假作业，按作业去重。正常边界上槽位状态与所有者一致时，判据等价于 `本轮槽位集合 - 上轮槽位集合` 非空。每个入选作业按最终总卡数 `n` 支付一次 `min(10 × n, 40)` 秒，checkpoint 恢复项为零。适用条件是 Share 使用的 Crius 开剪枝路径，见 [375–410](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L375-L410) 与 [task2_9_simulate.py 283–287](../tools/task2_9_simulate.py#L283-L287)。

| 变化 | 当前作业的费用 |
|---|---|
| 首次启动或隔轮恢复到 1 卡 | 10 秒 |
| 2 卡扩至 4 卡，或 4 卡整体换型 | 40 秒，即使只获得部分新槽位 |
| 4 卡缩为原来 2 个槽位 | 0 秒 |
| 4 卡缩为 2 卡且获得至少 1 个新槽位 | 20 秒 |
| 同节点 1 卡从槽位 0 切换至槽位 1 | 10 秒 |
| 暂停、完成、只调 CPU 或缓存、同轮试搬后原位还原 | 0 秒。接手槽位的其他作业独立判断 |

首次启动包含在 `resched_num_table` 和 Share 的 `changes` 中。比较“后续重配”时，每个有服务记录的作业应减去**一次首次启动及当时的实际费用**，后续恢复仍计入。费用相加得到作业秒，不能直接当成集群墙钟时长或 JCT 缩短秒数。

## 对照适用范围与核查办法

**原生 Arena 与 Arena-Share 的执行差异。** 原生 [_get_cluster_perf](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L345-L421) 将本轮可完成的调优开销折入报告吞吐。[_update_and_check_end](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L658-L694) 仅跳过仍有跨轮债务的作业，其余调用 [Job.update_remained_iter_num](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/job/job.py#L249-L255) 累加整轮 300 秒，再按 `iter_num - exec_time // 当前迭代时间` 反算剩余量。短于一轮的费用没有在该路径逐秒扣除，换速后累计时间也会按新速度折算。原生 JCT 与下述账本有不同语义。

旧对照的调用链为 [3.8 留出入口](../tools/task3_8_holdout.py#L179-L195) → [3.7 注入输入和标签](../tools/task3_7_run.py#L43-L135) → [3.4 对照](../tools/task3_4_run.py#L22-L69) → [3.1 启动器](../tools/task3_1_run.py#L46-L108) → [2.9 执行器](../tools/task2_9_simulate.py#L260-L308)。`share` 不安装增强控制器，启用 `crius`、`enable_alpa=True`、`sched_with_opt=True`，按本项目冻结的到达表和拓扑运行。还保留以下处理。

- [查询与状态加速](../tools/task3_0_fast.py#L166-L206) 以及 [CRS 包装](../tools/task3_0_fast_extra.py#L60-L68) 保留上游物理差分。对上游整节点交换第 835 行确切断言，[保护器](../tools/task3_0_guarded.py#L14-L43) 仅在真实已提交状态未变且目标槽位空闲时跳过该次优化。对同作业多次修改，[最终状态复核](../tools/task3_3_small_checked.py#L16-L24) 保留所有原生拒绝，再对每个作业最后一次操作检查可行性。
- [执行器 121–144](../tools/task2_9_simulate.py#L121-L144) 接取原生收费集合，替换非原生模式的进度更新。[146–221](../tools/task2_9_simulate.py#L146-L221) 依节点占卡比例分 CPU 核和缓存。每节点给某作业的比例为本地占卡数除以该节点全部已占卡数。按卡分片，主机供给取最慢参与节点折算的全作业速率，再与 GPU 速率取小值。见 [55–100](../tools/task2_9_simulate.py#L55-L100)。主机内存指模拟的缓存预算。
- [224–257](../tools/task2_9_simulate.py#L224-L257) 建立独立浮点剩余量。每轮扣除 `有效样本速率 × (300 - 本轮费用) / batch` 个迭代，最低取零，小于 `1e-7` 清零。仅向 Arena 回写剩余量的向上取整值。暂停不重置浮点账本，原生报告吞吐不再参与一次进度扣减。排空后可能多一行无运行作业的结算记录，核对时应按有效作业轮及完成时钟比较。

**Staged 的可比性。** [3.8 Staged](../tools/task3_8_validation.py#L19-L50) 在 [Shared 选择及装箱](../tools/task3_8_plan.py#L95-L199) 后再分配节点配额。它允许从已到达未完成作业中重新选运行者，评分只预估型号与卡数改变，[执行判据](../tools/task3_8_run.py#L45-L110) 比较型号、卡数和节点元组。这样会给保留原卡的缩卡收费，也无法识别同节点内部的换卡。仅统一每次扣费的秒数仍不足以消除差异。

- 用原生候选机制比较时，沿用上述队列、分阶段预算、升级步数、可行性复核和最终 CRS 差分。若只在同一候选生成机制内改评分，先前选择依然可能改变后续候选，不能据此声称两条闭环轨迹的逐轮候选集合完全相同。
- 若保留全局装箱，可先为所有作业保留同节点旧槽位的最大交集，再按固定顺序分配余槽，最后同样按槽位差集收费。该分配约定应单独声明。仅凭旧 Share 的节点卡数不能推断物理设备变化，旧日志复核须保留 `changed`。复用计费规则也不会自动复用 RHD、准入和暂停限制。
- [3.9 跟踪器](../tools/task3_9_trace.py#L12-L102) 在非静默调度的物理表边界可核对每个槽位的前后所有者。`resets` 记录取额度次数，`iterations` 包括未采纳候选的 RHD 循环总数，`peak_iterations` 是单次内部搜索的峰值，`peak_pass_debit` 取所有搜索返回时 `4096 - 返回余额` 的峰值，可能来自未采纳分支。`commits` 统计被包裹阶段内写表调用，含原样写回。不要将这些指标直接解释成迁移作业数。静默轮仍需在执行日志核对等待、剩余量和零新增收费。
