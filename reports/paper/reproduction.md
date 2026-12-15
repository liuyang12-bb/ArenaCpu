# 复算说明与证据索引

本说明对应《考虑主机数据供给的异构 GPU 集群调度》。报告正文的对照为 Task 4.5。主文附录给出算法和运行记录。这里补充输入、估算、代码位置与核对方法。路径默认相对于研究仓库 `ArenaCpu-publish`，上游路径相对于 `../hetero-arena/repos/arena`。

## 1　版本和文件范围

- Arena 制品为 [ae-eurosys，87b09e9](https://github.com/sjtu-epcc/arena/tree/87b09e9109158e351803a940ef089b75d581485a)。核对时该工作树无改动。术语和模型参考 [Arena 论文 v2 的第 3 节](https://arxiv.org/html/2403.16125v2)。公式沿用文中的符号约定重新编号。式（3）的时间项来自流水线示例，式（4）补全容量约束，二者均不表示实验执行器重新编译或剖析了模型。
- 研究仓库所在分支为 `task2.8-mixed-load-feasibility`，HEAD 为 `bfecb8e9a19bf4f4eb1f78de6014b92791940a16`。README 有本地修改，后续阶段的代码、数据和报告有未跟踪或忽略项。单独检出 HEAD 无法恢复这轮实验。
- 以 `results/task4_5/freeze.json` 及逐次 `run.json` 确定实际运行版本。冻结清单 SHA-256 为 `9ccff1256c4dfaad9a7ea3ca0b926cf4e6fe5c15c7b68da8800b436774fb001a`，核对 38 个实验模块、协议和窗口输入。运行约束见 `docs/task4_5_protocol.md`。完整归档依赖见 `docs/task4_5_reproduce.md`。
- 汇报包提供正文、图、复算脚本、派生表和换卡记录摘录。逐轮压缩日志、性能库、训练图片等大文件保留在原目录。未改写原始日志或算法，未新增模拟或训练实验。

## 2　机制、证据与代码对应

| 正文位置 | 基线与观测 | 本项目的决策和证据 |
|---|---|---|
| §1.1–1.3，图 1 | 论文按 Grid 筛选代理计划，估计 GPU 侧性能 | 回放沿用上游 `database/prof_database.pkl` 的优选记录与回退估计。查找入口为 `db_querier.py` 中的 `QueryConfigs` 和 `DatabaseQuerier.query_db`。优选标量不标识完整的 DP、TP、PP 组合，实验没有比较同一 GPU 配置内部的多个 AP 计划 |
| §1.4，图 2 | 上游 `scheduler.py` 中的 `Scheduler.schedule`、`_get_iter_time`、`_get_delta_thr`、`_fit_one_job`、`_is_alloc_feasible`、`_place_job`、`_job_upgrade_search`、`_running_jobs_upgrade_trial` | 保留资源表、放置和迁移搜索，按实验分组替换部分评分及启动规则。Task 4.5 采用共同三级队列，不能把该对照标为未经修改的官方实验结果 |
| §2.1–2.3 | 单看 GPU 速率无法表达共址导致的供给差异。双加载器实验显示 CPU 竞争。模拟中 77,333 个卡轮的实际速率低于同卡配置的主机峰值上限 | `tools/task2_9_simulate.py` 的 `HostModel.limit/fraction` 和 `Execution.snapshot/update`。两侧均用相同供给函数执行，模拟配额不对应 OS 绑核，也不等于加载进程数 |
| §2.4 | 按输入卡型及宽度启动可能使有限 GPU 被占用更久 | `tools/task3_8_plan.py` 的 `Planner.choices/relax/pack`，`task3_9_policy.py` 的 `Bridge.start`，`task4_0_policy.py` 的 `Completion.first`。卡型层面约束为卡数、其 6 倍核数与每卡一份缓存，因标称配额成比例，式（10）合并冗余约束。求解使用 SciPy 的 HiGHS 双单纯形法，随后按节点余量贪心装箱。无适用建议则按原请求尝试 |
| §2.5–2.6 | 按卡共享对数据敏感作业和已有充足供给的作业分配相同的每卡份额 | `tools/task3_2_allocate.py` 的 `Planner.options/solve` 和 `ActiveHosts.allocate`，`task4_0_score.py` 的 `progress/preview`，`task4_0_policy.py` 的 `Completion.utility/fit_rank`。对候选布局预分配节点资源，最终布局重新求解相同背包。内存仅表示主机数据缓存 |
| §2.7 | 有些设备资源可由更能利用它们的作业接手 | `tools/task4_2_exchange.py` 的 `Matching.shortlist/propose`，`task4_1_exchange.py` 的 `Exchange.install`，`task4_2_score.py` 的 `layout/difference/eta`。接收方与供方共享剩余迁移预算，整对提交。式（15）检查全布局的进度与预计完成时间，允许个别作业损失 |
| §3、附录 | 区分排序变化与资源决策 | `tools/task4_5_run.py` 连接 `task4_3_order_only.Native` 与 `task4_2_policy.Adaptive` 的 balance 配置。共同队列入口为 `task4_5_queue.py` 的 `Launch.launch/scan`。启动搜索全局预算 4096、局部预算 256，至多重启 100 个旧等待作业，同时运行作业上限 128，升级阶段上限 10 步 |

## 3　输入与运行记录

**作业生成。** 上游 `traces/simulate_trace_row.csv` 有 13,047 行，其中 13,037 条小卡请求提供时长经验分布。生成器 `tools/task4_3_holdout.py` 用随机种子 430000 加窗口号，按相邻分位点线性插值抽取时长。以秒表示抽样时长，以毫秒表示单卡参考迭代时间，两者换算后按半入取整得到迭代量。CSV 依 Arena 读取约定写入 5 倍迭代量。全窗请求的参考 GPU 毫秒数除以 3 × 128 × 300000 再向上取整得到提交轮数。提交时刻按作业序号均匀铺开。详见 `docs/task4_3_sources.md`。输入目录为 `results/task4_3/holdout/inputs/m30_l3_s{seed}/`，含 `simulate_trace_philly.csv`、`labels.json`、`sim_cluster_spec.json`。文件名中的 Philly 沿用接口命名，到达序列由实验生成。

**性能表。** 上游 GPU 库导出为 `data/arena/optimal_records.csv`，回放使用冻结的 `results/task3_3/oracle/gpu_rates.json`。初始请求统计以作业为单位，实际运行中原生估计的占比按分配的 GPU 张数乘轮数加权。主机模板见 `data/arena/task2_8/synergy_profiles.json` 和 `data/arena/task2_9/host_profiles.json`，源自 [Synergy 版本 1bb2bed](https://github.com/msr-fiddle/synergy/tree/1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c)。主机曲线和训练模型分开分配。本轮未验证语言模型的实际序列长度、同一输入及同一并行计划对应的端到端主机曲线。主机数据按作业和节点计算，没有独立模拟每个训练进程、并行分组或流水段。

**CPU 管线。** 原始单路扫点为 `data/cpu_benchmark/224x224/raw/warm_trials.jsonl`。正文双路对照来自 `results/task2_8/cpu/trials.jsonl` 的 `solo_2c_pf2`、`pair_2c_pf2`、`pair_4c_pf2`，预取因子 2。比较首路时两侧均取 first_loader，比较双路总速度均取 aggregate。两者按各自记录的计时区间计算。采用预热后测量，没有用冷缓存条件估计集群速度。

**实验矩阵。** 下表中的主实验共用 42 个节点、128 张 GPU、768 核、8,000 GB 主机缓存，训练作业与预算和正文表 1 一致。每次回放都执行到最后一项作业完成。

| 目的 | 组别、规模和运行条件 | 结果位置与评价 |
|---|---|---|
| 同级排序控制及资源收益 | balanced、ordinary、high 三组，各 8 窗 × 6 策略 × 320 项，60 分钟晋级 | `results/task4_5/runs/` 下同名前缀。平均、中位和 P95 JCT，排队及动作开销 |
| 晋级周期敏感性 | fast、slow 复用均衡配比及 8 窗，30 或 120 分钟晋级，各 6 策略 | 同一目录下 fast、slow 前缀。配对降幅与区间 |
| CPU 和缓存独立贡献 | 单独引用 Task 4.4 的旧启动路径，同一批 8 窗，无 CPU 或无缓存调整与完整策略对照 | `results/task4_4/runs/`、`results/task4_3/runs/` 和 `results/task4_3/holdout/runs/`。旧总降幅 26.44%，CPU 增量 3.77% [3.38%, 4.19%]，缓存增量 0.07% [−0.41%, 0.56%] |
| 换型与节点配额 | balanced、4601、joint_short，17 和 18 轮 | `bridge.json` 的 swap 记录和 `rounds.jsonl.gz` 中作业 025、112、046。见 [evidence.json](evidence.json) 的 case 和 move。6 核速率由同一模板重算，仅作条件比较 |

主实验目录命名为 `{scenario}_s{seed}_{policy}`。seed 取 4601 至 4608。share 和 joint 代表两种资源策略，fifo、backfill 和 short 代表三种同级顺序。每次运行的 `run.json` 记录配置，`jobs.json` 记录作业，`metrics.json` 记录完成情况，`slots.jsonl.gz`、`rounds.jsonl.gz` 记录物理槽位和每轮执行，`queues.json`、`schedule.json` 记录队列和调度计时，联合策略另有 `bridge.json`。初始等级见 `results/task4_5/levels/`。共享预算、共同的三级队列和相同计费使该对照能够区分资源决策与同级顺序的影响。

## 4　统计与图表

- [汇总表](arena_resource_aware_results.csv) 的 experiment、config、metric 为查找字段，value、unit、n、lo95、hi95、source 给出值、单位、统计单元数、区间和来源。Task 4.5 共 240 次回放、63,289 轮、76,800 条完成记录，复用了 2,560 项作业。原 `audit.json` 中超预算、队列违规、速率不匹配均为零。复算校验了冻结清单和对应原始记录，没有重新运行全部调度。
- 表 2、图 3 取 `task4_5_{scenario}`。每次比较以对照组全部作业的 JCT 之和为分母，降幅等于 1 减去处理组总和与对照总和之比。P95 取升序第 ⌈0.95 × 作业数⌉ 项。区间按 8 个窗口有放回地配对抽样 5,000 次，随机种子 3301，取排序第 125、4,875 项。场景之间共享窗口。表中各列独立四舍五入，差值从未取整的记录计算。
- 表 3 的动作计数来自 `task4_5_balanced` 下 `joint_short` 的 first_accepted、fit_multiple、fit_changed、pair_trials、pair_commits。检查次数和接受次数不能直接解释为 JCT 收益。
- 第 2.2 节用 `task4_5_balanced_exposure` 的 quota_bound 和 total。判定标准为实际速率小于 GPU 速率与主机模板峰值速率的较小者，容差为每秒 0.0000001 个样本。显存和操作系统内存压力无实测数据。均衡组共享 FIFO 与联合短作业优先的 GPU 容量时间分配率分别为 70.12% 和 62.56%，CPU 为 70.24% 和 62.12%，主机缓存为 70.24% 和 63.18%。每组以本身运行全程为分母。这些比例只表示已分配份额。
- 图 4 的 [分段表](phase.csv) 和 [曲线数据](unfinished.csv) 来自逐作业记录。提交时刻与完成时刻统一到调度轮界，先按窗口内的提交截止时刻分割，再对齐聚合。脚本验证未完成作业曲线的总面积和提交段面积都等于对应驻留时间之和。

## 5　复核命令

从研究仓库根目录运行。前两行只核验冻结状态。后续命令在报告目录重建派生表和图文，依赖保留的本地归档。模拟器 Python 为 3.10.10。制图环境为 Windows、Python 3.13.9、ReportLab 4.5.1、Matplotlib 3.10.7、PyMuPDF 1.27.2.3，字体路径见 `scripts/figures.py`。

```powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
& $py -B tools/task4_5_run.py verify
python -B -X utf8 reports/paper/scripts/recompute.py
python -B -X utf8 reports/paper/scripts/evidence.py
python -B -X utf8 reports/paper/scripts/phase.py
python -B -X utf8 reports/paper/scripts/figures.py
python -B -X utf8 reports/paper/scripts/render.py
```

需要重新生成模拟日志时，可按 `docs/task4_5_reproduce.md` 在全新目录运行。启动入口为 `& $py -B tools/task4_5_run.py start --base results/task4_5_repeat --workers 12`，原运行使用 12 个进程。本次汇报没有执行该命令。仅阅读本包或从所附 CSV 重绘图表无需运行模拟器。

## 6　证据边界

优先补做同模型和并行计划的主机供给测量，独立验证调度预测。其次在本轮三级队列下分别关闭主动 CPU、缓存、放置试算和配对机制。最后增加持续到达的长窗口，检查结束提交后的集中收益能否延续到稳定运行阶段。
