# ArenaCpu · 异构 GPU 集群的 CPU 供给感知并行调度

**[论文资料入口](paper/README.md)** · [下载精选 ZIP](https://github.com/liuyang12-bb/ArenaCpu/raw/refs/heads/main/paper/ArenaCpu-paper.zip) · [实验总报告](docs/task4_24_report.md) · [方法及源码](paper/METHOD.md) · [数据与限制](paper/EVIDENCE.md) · [复现说明](docs/task4_24_reproduction.md)

本项目研究数据加载能力如何影响异构 GPU 放置、CPU 配额与并行计划的选择。论文版保留冻结的 Joint 策略，主实验中的 Synergy 对照采用 SRTF-Tune 异构适配。GPU 侧使用 Arena 性能表及估计，CPU 数据管线在本地实测，集群 JCT 来自离线模拟。

在 90% 图像作业、全部请求四卡的八个新窗口上，Joint 相对 Arena S0 的平均 JCT 在两档预算下分别下降 **30.67% 和 33.73%**。相对仅固定 GPU 首选并行计划的 Fixed，分别下降 14.53% 和 18.03%。[主实验、消融、实测曲线补测和新窗口的完整结果](results/task4_24/effects.csv)分别列出各项指标和区间。

使用 Python 3.10 或以上版本运行 `python -B -X utf8 paper/verify_results.py`，无需 GPU 即可复算 69 组比较。若只需写作参考，请使用顶部的精选 ZIP。

## 历史资料 · 截至 Task 4.5

以下保留以前已经发布的资料及其原始实验口径。当前稿件请使用上方的论文版。

本项目在 Arena 的异构 GPU 调度模拟器中研究 CPU 数据供给和主机缓存对训练作业完成时间的影响。仓库收录从原版复现、CPU 数据加载测量到 Task 4.5 的调度实现、测试、配置、结果与汇报。

**[研究汇报 PDF](reports/paper/arena_resource_aware_report.pdf)** · [在线阅读全文](reports/paper/arena_resource_aware_report.md) · [算法流程对照](reports/paper/assets/comparison.png) · [复算说明](reports/paper/reproduction.md) · [统计数据](reports/paper/arena_resource_aware_results.csv)

[下载完整汇报包](https://github.com/liuyang12-bb/ArenaCpu/raw/refs/heads/main/reports/arena_host_aware_scheduling.zip) · [归档范围与数据核验](archives/README.md)

## Task 4.5 · 早期实验

在 128 张异构 GPU、8 个窗口共 2,560 个半合成作业上，以相同三级启动队列、相同执行模型和重配计费进行对照。60 分钟晋级时，三种优先级配比下的平均作业完成时间降幅如下。

| 对照方式 | 平均 JCT 降幅 |
| --- | ---: |
| 双方都在同级按到达次序尝试启动，仅改变资源决策 | 18.26%–18.77% |
| 双方均在同级优先尝试短作业，仅改变资源决策 | 17.51%–17.71% |
| 联合资源调度与同级短作业优先，相对按卡共享与同级 FIFO | 23.90%–24.48% |

结果来自 CPU-only 模拟，GPU 性能采用 Arena 数据库及原生回退估计，主机性能采用归一化响应模板。完整结果包括负面结果及适用范围，见 [Task 4.5 报告](docs/task4_5_report.md)。此前的 26.44% 使用了不同启动规则，见 [Task 4.4 消融](docs/task4_4_report.md)。

| 入口 | 内容 |
| --- | --- |
| [调度实验](tools/task4_5_run.py) · [复现步骤](docs/task4_5_reproduce.md) | 主实验、输入来源、运行方式及核验 |
| [逐窗结果](results/task4_5/pairs.csv) · [冻结清单](results/task4_5/freeze.json) | 实验条件、对照数据和代码哈希 |
| [测试](benchmark/tests) · [CPU 测量](docs/task2_benchmark_report.md) | 回归测试、数据管线实测与实验环境 |
| [历次文档](docs) · [早期汇报](reports/history) | 各阶段实验与历史材料，当前论文口径见[论文资料](paper/README.md) |

## Task 1 · CPU-only 复现与数据库审计

Task 1 使用 EuroSys 2026 官方 `ae-eurosys` 分支（`87b09e9109158e351803a940ef089b75d581485a`）。官方仓库保存在 `repos/arena/`，原始源码、trace 和数据库均未修改。实验基线从 Windows 中隐藏 GPU 运行。

## 从 GitHub 获取源码

仓库用 Git 子模块记录 Arena 官方提交。下载后，从仓库根目录检出这一固定版本：

```powershell
git clone https://github.com/liuyang12-bb/ArenaCpu.git
cd ArenaCpu
git submodule update --init -- repos/arena
```

只初始化外层 Arena 子模块即可。Arena 上游的嵌套 gitlink 缺少 URL 映射，Philly 模拟无需该数据。虚拟环境请按[环境报告](docs/environment_report.md)在本地创建。公开版运行清单和日志用 `${PROJECT_ROOT}`、`${USER_HOME}` 代替本机绝对路径，原始测试指标保持原样。

## 交付文档

| 文档 | 内容 |
| --- | --- |
| [环境报告](docs/environment_report.md) | 版本、许可证、子模块和 LFS、本机检查、独立环境和 Windows 启动兼容 |
| [性能数据库报告](docs/prof_database_report.md) | 结构、覆盖、缺失、来源、精确查询与计划身份限制 |
| [源码调用图](docs/arena_code_map.md) | Grid/Proxy Plan、数据库访问、GPU 放置和作业生命周期 |
| [模拟复现报告](docs/arena_reproduction.md) | 命令、配置、日志、结果、时长和重跑校验 |

`data/arena/` 保存解析后的 JSON、主库与估计 data CSV。`results/arena_baseline/` 保存模拟配置、运行清单、原始日志、`.npy` 指标及 [汇总](results/arena_baseline/summary.json)。没有重复存放原始 pickle。

## 快速使用

下列数据库工具只要求 Python 标准库，`--export` 把解析结果保存到 `data/arena/`。

```powershell
python -B tools/inspect_prof_database.py --export
python -B tools/query_prof_database.py wide_resnet_1B_256 a40 4 optimal
python -B tools/query_prof_database.py moe_2.4B_512 a100 2 1,2,1
python -B -m unittest discover -s tools -v
```

`optimal` 选择主文件中的类别，其具体 AP 计划未知。数字三元组选择独立 Arena 估计文件。查询采用全量模型配置键和精确硬件键，缺失配置没有默认回退。模拟复现入口见[复现报告](docs/arena_reproduction.md#运行方法)。

**Task 1 结论。** 原版 Crius 和 FCFS 可用官方 Philly trace 进行 CPU-only 模拟。依赖隔离、Windows 导入顺序以及计划级和 GPT 数据缺口见复现报告。

## Task 2.7 决策关口

本阶段固定同一官方提交，补跑 Philly / Crius 2,000 轮，并实测原尺寸 JPEG 的 224×224 输入管线。节点 CPU 需求由只读 GPU 放置和显式的数据部署假设推导。原始 Arena 调度器和数据库保持原样。

- [原版 2,000 轮基线](docs/task2_7_crius_2000_report.md)
- [224×224 JPEG 实测](docs/task2_7_224x224_benchmark.md)
- [只读观察一致性](docs/task2_7_instrumentation_validation.md)
- [逐节点 CPU 需求](docs/task2_7_node_cpu_demand.md)
- [CPU/GPU 配比扫描](docs/task2_7_cpu_ratio_sweep.md)
- [NO-GO 决策报告](docs/task2_7_go_no_go_decision.md)
- [复跑命令](docs/task2_7_reproduction_commands.md)

## Task 2.8 混合负载可行性

引入单卡 V100 的 ResNet18、ResNet50 和 ShuffleNet V2，运行 Philly 派生混合负载。使用原版 FCFS 和 Crius 输出的放置，离线计算 CPU、主机内存瓶颈和固定放置下的可恢复训练进度。单独运行 CPU-only JPEG 共置实验。

- [实验结果与决策](docs/task2_8_report.md)
- [方法、外部数据口径与复跑](docs/task2_8_experiment.md)
- [Trace、配置与公开 profile](data/arena/task2_8)
- [运行日志、原始 CPU 测量与结果图](results/task2_8)

## Task 2.9 半合成性能与闭环基线

保留原版 Crius 的 GPU 决策，在统一执行器内比较按 GPU 比例预留与节点剩余资源共享。主机资源影响训练进度、作业完成、资源释放和后续排队。

- [实验结果](docs/task2_9_report.md)
- [数据来源、方法和复跑命令](docs/task2_9_experiment.md)
- [半合成性能目录与外部数据审计](data/arena/task2_9)
- [运行记录与配对汇总](results/task2_9)

## Task 3.0 高负载与候选配置审计

连续回放 Philly 前 1,440 轮，跟踪 Crius 实际换型、扩卡、到达与重启搜索，核验可行候选、物理卡位调优开销和同机作业影响。扩展实验对比每卡 12 核下的两档内存容量。所有替代方案只做离线分析。

- [结论和下一步取舍](docs/task3_0_report.md)
- [实验口径、兼容处理与复跑](docs/task3_0_experiment.md)
- [独立内存对照](docs/task3_0_memory.md)
- [分窗指标](results/task3_0/windows.csv) · [轨迹与核验](results/task3_0)

## Task 3.1 主机资源感知策略的闭环验证

使用同一套半合成响应和分段执行器，比较五种调度与分配策略。保留 Crius 搜索和接纳顺序，分别检验到达放置、升级受益作业排序与单步停止条件。短窗、长窗均跟踪到所有作业完成。

- [结果、反例和判断](docs/task3_1_report.md) · [实验设计与复跑](docs/task3_1_experiment.md)
- [策略实现](tools/task3_1_policy.py) · [矩阵入口](tools/task3_1_matrix.py)
- [逐组配对](results/task3_1/pairs.csv) · [提交期和排空期分解](results/task3_1/decomposition.csv) · [日志和核验](results/task3_1)

## Task 3.2 主动分配 CPU 和内存与排队控制

在相同 GPU 搜索和节点总预算下，为同机作业选择 CPU 与缓存配额。分开检验主动分配、队列非空时暂停扩卡、接纳失败后缩卡重试及扩卡预留。另用同预算内存对照核实缓存响应。

- [主要结果与局限](docs/task3_2_report.md) · [实验设计和复跑](docs/task3_2_experiment.md)
- [资源分配](tools/task3_2_allocate.py) · [排队保护](tools/task3_2_run.py) · [缩卡重试](tools/task3_2_retry.py) · [批量入口](tools/task3_2_matrix.py)
- [逐组结果](results/task3_2/pairs.csv) · [配对图](results/task3_2/paired.png) · [实际分配案例](results/task3_2/examples.json) · [逐轮核验](results/task3_2/audit.json)

## Task 3.3 留出负载上的性能复现

冻结 Task 3.2 的四种策略，在 Philly 第 2,000 轮以后的完整提交序列及 Arena 官方 Helios 和 PAI 轨迹上复核平均 JCT、P95 JCT 和排队。另将 Helios 到达间隔压缩到四分之一，单独检验有等待时的表现。

- [验证结论与适用范围](docs/task3_3_report.md) · [事前方案](docs/task3_3_protocol.md) · [实验方法与复跑](docs/task3_3_experiment.md)
- [输入核对](results/task3_3/inputs.json) · [矩阵入口](tools/task3_3_matrix.py) · [配对分析](tools/task3_3_analysis.py) · [审计](tools/task3_3_audit.py)
- [逐轨迹结果](results/task3_3/window_summary.csv) · [逐次配对](results/task3_3/pairs.csv) · [对比图](results/task3_3/vs_share.png) · [单列压力结果](results/task3_3/pressure/window_summary.csv)

### Task 3.3 补充分析与小卡数作业回放

- [优势场景和反例](docs/task3_3_scenarios.md) · [Philly 分组图](results/task3_3/scenarios/philly.png) · [单因素分组](results/task3_3/scenarios/slices.csv) · [缩卡接纳代价](results/task3_3/scenarios/retry_cost.csv)
- [请求卡数与提交时需求的交叉图](results/task3_3/scenarios/demand.png) · [交叉组数据](results/task3_3/scenarios/crossed.csv) · [敏感性检查](results/task3_3/scenarios/robustness.csv)
- [补充回放方案](docs/task3_3_small_protocol.md) · [实验结果与可行性核验](docs/task3_3_small.md) · [整批结果](results/task3_3/small_checked/summary.csv)

## Task 3.4　缩卡接纳与恢复优先级

在 Philly 的 952 个作业上完成七种策略、两档 CPU、五组主机标签的完整回放。相对 Task 3.3 的 Joint-Retry，仅调整恢复优先级使平均 JCT 在 6 核和 3 核下分别缩短 0.54% 和 1.38%，P95 改善不稳定。两项同时启用时，平均等待增加 22.63 秒和 86.91 秒。保留原默认策略。

- [实验报告](docs/task3_4_report.md) · [复现命令与统计口径](docs/task3_4_protocol.md) · [模拟入口](tools/task3_4_run.py) · [在线策略](tools/task3_4_policy.py)
- [相对原组合的增量图](results/task3_4/main/changes.png) · [机会与实际恢复](results/task3_4/main/recovery.png) · [逐次配对](results/task3_4/main/pairs.csv) · [固定作业分组](results/task3_4/main/fixed_cohorts.csv)
- [历史接纳复算](results/task3_4/history/recovery.csv) · [Helios 排队分析](results/task3_4/pressure/slices.csv) · [冻结核对](results/task3_4/dev/freeze.json) · [主审计](results/task3_4/main/audit.json) · [旧对照核验](results/task3_4/main/controls.json)

## Task 3.5　GPU 候选配额试算、恢复保护与 CPU 优先

主实验新跑 50 次，核验并复用 30 次原对照。每卡 6 核下 Preview 相对 Arena-Share 缩短平均 JCT 7.44%、P95 10.84%。相对 Recover，平均 JCT 基本持平，P95 缩短 2.69%，五组标签中三组改善。组合策略没有稳定超过 Recover，保留原默认配置。

- [研究报告](docs/task3_5_report.md) · [实验方案和复现步骤](docs/task3_5_protocol.md) · [回放入口](tools/task3_5_run.py) · [节点试算](tools/task3_5_preview.py) · [策略](tools/task3_5_policy.py)
- [增量图](results/task3_5/main/increment.png) · [预测误差图](results/task3_5/main/forecast.png) · [主结果](results/task3_5/main/summary.csv) · [逐次配对](results/task3_5/main/pairs.csv) · [敏感性分析](results/task3_5/main/leave_one_out.csv)
- [执行审计](results/task3_5/main/audit.json) · [试算审核](results/task3_5/main/trials_audit.json) · [实际扩卡和 GPU 小时](results/task3_5/main/summary_realized.csv) · [开销与误差](results/task3_5/main/summary_telemetry.csv)

## Task 3.6　独立小卡数混合负载与高竞争验证

对 8 个互斥的半合成作业窗口完成 192 次回放。每卡 6 核、3 倍名义负载下，Preview 相对 Arena-Share 的全体平均 JCT 缩短 6.06%，P95 缩短 5.81%，平均排队缩短 16.00%。全体未达到 20% 目标。初始请求 1 卡的作业平均 JCT 缩短 24.42%，对整批贡献 1.89 个百分点。

- [研究报告](docs/task3_6_report.md) · [冻结方案](docs/task3_6_protocol.md) · [复现与指标](docs/task3_6_reproduce.md) · [输入生成器](tools/task3_6_matrix.py) · [回放入口](tools/task3_6_run.py)
- [压力对比图](results/task3_6/pressure.png) · [逐窗结果图](results/task3_6/windows.png) · [整批结果](results/task3_6/summary.csv) · [逐次配对](results/task3_6/pairs.csv) · [初始与实际卡数](results/task3_6/widths.csv) · [审计](results/task3_6/audit.json)

## Task 3.7A 与 3.7B　单卡请求占比与跨节点 CPU、缓存调度空间

共完成 256 次回放。90% 作业请求单卡、3 倍名义负载、每卡 6 核且允许扩卡时，Preview 相对 Arena-Share 的全体平均 JCT 缩短 4.94%，P95 缩短 5.88%，平均排队增加 61.17 秒。16 组配置的最佳整批缩短率为 9.92%，未达到 20%。

对 96 次 Preview 回放逐轮审计。主场景固定运行作业、GPU 型号和卡数，在同型号节点间迁移、交换并重算主机配额，计入新增重配损失后可多完成 0.595% 的归一化工作。要求本轮无人受损时为 0.038%。这些离线增量没有计入后续排队和释放资源的影响，不能换算成 JCT 缩短率。

- [研究报告](docs/task3_7_report.md) · [事前方案](docs/task3_7_protocol.md) · [复现与指标](docs/task3_7_reproduce.md) · [输入清单](results/task3_7/freeze.json) · [运行入口](tools/task3_7_run.py)
- [整批结果](results/task3_7/summary.csv) · [逐窗配对](results/task3_7/pairs.csv) · [配比与扩卡图](results/task3_7/impact.png) · [固定单卡人群图](results/task3_7/composition.png) · [执行审计](results/task3_7/audit.json)
- [跨节点审计工具](tools/task3_7_headroom.py) · [机会对比图](results/task3_7/opportunity.png) · [分组结果](results/task3_7/headroom_summary.csv) · [窗口区间](results/task3_7/headroom_intervals.csv) · [动作复核](results/task3_7/witness_jobs.csv)

## Task 3.8　异构 GPU 与主机资源联合调度

在新的 1,280 个半合成留出作业上，90% 初始请求单卡，3 倍名义负载，每卡 6 核。Staged 按主机供给预测选择 GPU 布局和卡数，再分配节点 CPU 与缓存。相对 Arena-Share，全体平均 JCT 缩短 **21.68%**（配对窗口 95% 区间 20.59%～22.86%），P95 缩短 **22.50%**，平均排队缩短 **48.15%**。8 窗中 4 窗平均等待增加。独立的缓存调度收益接近零。

最初主检验 Joint 在旧负载上只缩短 19.93%，未达标。Staged 的留出验证和返回旧负载的事后复查单列。新回放允许更广的 GPU 调整与迁移范围，结论限于本次模拟条件。

- [完整报告](docs/task3_8_report.md) · [主检验方案](docs/task3_8_protocol.md) · [独立留出方案](docs/task3_8_validation_protocol.md) · [复现与核验](docs/task3_8_reproduce.md)
- [集群规划](tools/task3_8_plan.py) · [逐轮执行](tools/task3_8_run.py) · [分阶段方案](tools/task3_8_validation.py) · [单轮上界](tools/task3_8_bound.py)
- [留出结果](results/task3_8/holdout/probes/summary.csv) · [逐窗结果](results/task3_8/holdout/probes/pairs.csv) · [分组复算](results/task3_8/staged_cohorts.csv) · [原主实验](results/task3_8/summary.csv) · [事后复查](results/task3_8/recheck/summary.csv)
- [留出对比图](results/task3_8/validation.png) · [逐窗图](results/task3_8/windows.png) · [四场景图](results/task3_8/scenarios.png) · [资源诊断](results/task3_8/diagnostics.csv) · [上界汇总](results/task3_8/bound_summary.csv)

## Task 3.9　统一 Arena 迁移限制和重配成本

新窗口的 1,280 个半合成作业中，90% 初始请求单卡。原生候选方案 Native 相对 Arena-Share 的平均 JCT 缩短 **12.45%**（配对窗口 95% 区间 7.84%～16.34%），P95 缩短 **14.12%**，平均排队多 3.98 秒。8 窗仅 1 窗降幅超过 20%。230 个作业变慢超过 10%，其中 197 个为 MoE。30% 单卡的混合负载平均 JCT 缩短 16.44%，平均排队缩短 33.81%。

原 3.8 窗口的自由重排结果 21.68% 可复现，同一批作业使用原生候选后为 8.04%。两批均未证明在相同迁移限制下稳定超过 20%。

- [完整报告](docs/task3_9_report.md) · [预设口径](docs/task3_9_protocol.md) · [迁移与计费规则](docs/task3_9_arena_rules.md) · [复现与核验](docs/task3_9_reproduce.md)
- [主结果](results/task3_9/summary.csv) · [逐窗比较](results/task3_9/pairs.csv) · [逐作业明细](results/task3_9/exposure.csv) · [旧窗复核](results/task3_9/recheck/summary.csv) · [计费诊断](results/task3_9/cost_probe/summary.json)
- [原生适配](tools/task3_9_policy.py) · [槽位核验](tools/task3_9_slots.py) · [审计表](results/task3_9/audit.csv) · [配对区间图](results/task3_9/comparison.png) · [公平性图](results/task3_9/fairness.png)

## Task 4.0　以全体作业平均 JCT 为目标

在独立的 1,280 个半合成作业上，30% 初始请求单卡时，Compact 相对 Arena-Share 的平均 JCT 缩短 **20.90%**（配对窗口 95% 区间 18.60%～23.58%），相对 Task 3.9 Native 再缩短 **7.44%**。8 窗均改善，5 窗过 20%，尚不能证明稳定超过 20%。90% 单卡和同源连续到达组的降幅为 14.28% 和 16.11%。选型只使用开发组的平均 JCT。

- [完整报告](docs/task4_0_report.md) · [预设方案](docs/task4_0_protocol.md) · [复现与核验](docs/task4_0_reproduce.md)
- [调度逻辑](tools/task4_0_policy.py) · [候选评分](tools/task4_0_score.py) · [执行审计](tools/task4_0_audit.py) · [独立复算](tools/task4_0_verify.py)
- [主结果](results/task4_0/summary.csv) · [逐窗结果](results/task4_0/pairs.csv) · [相邻方案增益](results/task4_0/increments.csv) · [连续到达](results/task4_0/stream/summary.csv)
- [配对区间图](results/task4_0/comparison.png) · [收益来源图](results/task4_0/contributions.png)

## Task 4.1　动态 GPU 回收与跨型号调配

在新的 1,280 个半合成作业上，30% 初始单卡场景中，预选的 Reclaim 相对 Arena-Share 平均 JCT 缩短 **19.37%**（整窗配对 95% 区间 17.61%～20.83%），相对同输入 Compact 再缩短 **0.89%**（−0.85%～2.18%）。90% 单卡及连续到达时相对 Share 分别缩短 13.60% 和 16.80%。连续组相对 Compact 慢 0.74%。探索性 Transfer 的主场景降幅为 20.15%，仍未证实稳定超过 20%，未达到 25% 目标。

- [完整报告](docs/task4_1_report.md) · [预设方案](docs/task4_1_protocol.md) · [复现与核验](docs/task4_1_reproduce.md)
- [策略适配](tools/task4_1_policy.py) · [回收和评分](tools/task4_1_exchange.py) · [审计](tools/task4_1_audit.py) · [独立复算](tools/task4_1_verify.py)
- [标准结果](results/task4_1/summary.csv) · [逐窗配对](results/task4_1/pairs.csv) · [回收贡献](results/task4_1/increments.csv) · [作业角色](results/task4_1/roles.csv) · [连续到达](results/task4_1/stream/summary.csv) · [补充诊断](results/task4_1/stream_extra/increments.csv)
- [整体降幅图](results/task4_1/comparison.png) · [相对上一版](results/task4_1/incremental.png) · [收益分解](results/task4_1/contributions.png)

## Task 4.2　跨型号换卡与等待作业重启

以全体平均 JCT 选型。预选的 Balance 在 3 个新标准窗口相对 Arena-Share 缩短 18.06%。观察长窗排队后追加的 Priority 在 1 个同源长窗及两批历史连续负载分别缩短 34.12%、26.15%、23.60%，但 P95 相对 Balance 增加 55、5、15 分钟。标准窗口中改序的收益很小。以上均为 CPU-only 半合成模拟。

- [实验报告](docs/task4_2_report.md) · [预设方案](docs/task4_2_protocol.md) · [复现与核验](docs/task4_2_reproduce.md)
- [调度策略](tools/task4_2_policy.py) · [配对放置](tools/task4_2_exchange.py) · [重启顺序](tools/task4_2_priority.py) · [独立复算](tools/task4_2_verify.py)
- [标准结果](results/task4_2/summary.csv) · [重启收益分解](results/task4_2/priority_effect.csv) · [排队与 P95 对照图](results/task4_2/priority_effect.png) · [过滤消融](results/task4_2/filter_probe/filter_summary.csv)

## Task 4.3　新负载验证与缩卡重启

8 个新生成的连续窗口共 2,560 个作业。Priority 相对 Arena-Share 的平均 JCT 降低 26.44%，开发组预选的 Release 降低 26.36%。6 窗逐轮执行相同，2 窗 Release 较慢。单独调整重启顺序降低 10.40%。另 3 个突发短窗内两种完整策略均降低 24.46%。继续保留 Priority。

- [实验报告](docs/task4_3_report.md) · [选型规则](docs/task4_3_protocol.md) · [合成负载](docs/task4_3_sources.md) · [复现](docs/task4_3_reproduce.md)
- [动态排序](tools/task4_3_policy.py) · [配对缩卡](tools/task4_3_release.py) · [排序对照](tools/task4_3_order_only.py) · [独立复核](tools/task4_3_verify.py)
- [逐窗图](results/task4_3/breakdown.png) · [全部策略](results/task4_3/summary.csv) · [缩卡空间](results/task4_3/opportunity.csv) · [缩卡案例](results/task4_3/release_cases.csv) · [归因](results/task4_3/order_only/attribution.csv)

## Task 4.4　联合资源调度与启动顺序的消融实验

复用 4.3 的 8 个连续窗口和 2,560 个作业。保留公开模拟器原始排序时，联合资源调度使平均 JCT 下降 18.50%。两边都按相同的短作业规则排序时，资源调度仍带来 17.70% 的降幅。其余机制保持开启时，主动 CPU 配额的增量为 3.77%，主动缓存增量为 0.07%，后者区间跨零。验证范围限于本次半合成负载与主机响应模板。

- [报告](docs/task4_4_report.md) · [实验设计](docs/task4_4_protocol.md) · [复现](docs/task4_4_reproduce.md)
- [同排序对照图](results/task4_4/factorial.png) · [消融图](results/task4_4/components.png) · [对照汇总](results/task4_4/summary.csv) · [逐窗表](results/task4_4/pairs.csv) · [跨型补充对照](results/task4_4/cross_pair/summary.csv)

## Task 4.5　三级业务优先级下的联合调度验证

在同一套三级启动队列下，比较两种资源策略和三种同级启动顺序，共 240 次回放。每等待 60 分钟升一级时，三种业务配比下，保留同级先到先试的联合策略使平均 JCT 下降 18.26%–18.77%，允许同级短作业优先后下降 23.90%–24.48%。后者三组各 8 个窗口均超过 20%。改为 30 分钟晋级时均衡组下降 25.61%，95% 区间下界为 24.61%。本轮复用 4.3 的 2,560 个半合成作业，业务等级由固定规则生成。

- [报告](docs/task4_5_report.md) · [实验设计](docs/task4_5_protocol.md) · [复现](docs/task4_5_reproduce.md) · [三级队列](tools/task4_5_queue.py)
- [主结果图](results/task4_5/mq_main.png) · [晋级周期图](results/task4_5/mq_promotion.png) · [对照汇总](results/task4_5/summary.csv) · [逐窗结果](results/task4_5/pairs.csv) · [回填示例](results/task4_5/example.json) · [统计核验](results/task4_5/verification.json)
