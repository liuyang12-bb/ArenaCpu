# Task 2.5 Arena Wide-ResNet CPU 需求审计

**当前实测代理管线能供给所有对照 GPU 吞吐。** 这项比较的证据级别是 `illustrative`。原 Arena 224×224 训练入口用合成批，Task 2/2.5 测了 96×96 真 JPEG，未测集群真实 CPU 数据需求。数据差异和缺失计划映射见[数据语义审计](task2_5_arena_workload_alignment.md)。

## 输入、单位和覆盖

[逐 GPU 记录 CPU 需求 CSV](../data/arena/cpu_demand_estimates.csv) 包含 1,189 个 GPU 记录，共 4,756 行（每 GPU 记录 × 两个 CPU 配置 × 两种窗口）。有 1,045 条不同的有限正值 GPU timing，按主库、estimate、ground truth 分开。非正、Inf 的条目保留状态，CPU 需求和吞吐留空。辅助结构不在表内填数。对于正且超过 300 s 的条目保留算术，并显示它未通过当前 Arena 时间筛选。附库的 300 s 标志只表示同一数值规则。Estimate 附库和独立 GPU profiling 记录不在原模拟器的主库命中集合内。主库 `native_exact_optimal_hit` 筛选精确键与时间阈值。该标志未覆盖缺失键回退和其他策略约束。

- **derived。** 每个 GPU timing 来自原文件，统一使用 `Thr_GPU = B_global / t_iter`，单位 samples/s，不用模拟器三位小数值作二次换算。Estimate timing 的来源为 `upstream_estimated`。Optimal/ground truth 的官方 timing 来源分别记录，未在本机重测。
- **measured。** CPU 时间成本 `s_CPU` 取同一管线和配置下 `cpu_seconds_per_sample` 的重复均值，来自整棵 loader 进程树，不包含模型训练。保留每组区间。表同时保存 Task 2 短窗值与 Task 2.5 长窗值。
- **illustrative。** `C_required = Thr_GPU × s_CPU` 是整个作业每秒需消耗的 CPU 秒数，即连续核心当量。按 `C_allocated = C_required / ρ` 分别计算 0.7、0.8、0.9 三种目标利用率的配额。没有取整，也不保证少于一核的份额在目标系统上能达到相同速率。如果 loader 仅能独占整核，仍需另外检查最小放置粒度和供给。
- **节点占比。** 以 `f_h` 表示节点的唯一输入供给份额。在无额外重复读取假设下，`C_allocated,h = f_h × C_allocated`。分别给等分于 N 节点（`f_h = 1/N`）和全部由一个输入节点供给（`f_h = 1`）的例算。每节点占可用预算的比例为 `100 × C_allocated,h / K_h`。8、24、60 只是参数例值。[`resources/sim_cluster_spec.json`](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/resources/sim_cluster_spec.json) 仅有 GPU 类别和节点数，真实试验采用的 CPU 型号见 [论文 §5.1](https://arxiv.org/html/2403.16125#S5.SS1)。README 的 Ray `--num-cpus 60` 是注册的资源量。实际节点占比和实际瓶颈列保留为空。

| 物理核 | Worker | 窗口 | 重复数 | 实测图像/s | CPU ms/图像 |
| --- | --- | --- | --- | --- | --- |
| 4 | 2 | long | 3 | 697.01 | 2.3620 |
| 4 | 2 | short | 5 | 1046.50 | 1.8541 |
| 8 | 4 | long | 3 | 1663.01 | 2.3097 |
| 8 | 4 | short | 5 | 1851.07 | 2.0158 |

## 实际量级

下表用两组长窗中单位样本 CPU 成本较高的一组。每种来源列出所见的最高 GPU throughput，完整 CSV 保留所有规模、batch、卡型、卡数、节点数和每节点卡数。来源之间没有等价计划 Join。

| GPU 来源 | 行数 | 有限正值 | ≤300 s | 最大行模型 | 布局 | PP/DP/MP | 样本/s | CPU 核当量 | ρ70% 核 | ρ80% 核 | ρ90% 核 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Optimal 标量 | 83 | 82 | 81 | wide_resnet_500M_1024 | 8_a10_8_n_2_d | — | 51.1291 | 0.1208 | 0.1725 | 0.1510 | 0.1342 |
| Arena estimate 三元组 | 1097 | 954 | 942 | wide_resnet_500M_1024 | 8_a10_8_n_2_d | [4, 2, 2] | 104.5040 | 0.2468 | 0.3526 | 0.3085 | 0.2743 |
| 独立 ground truth 三元组 | 9 | 9 | 8 | wide_resnet_1B_256 | 1_a40_1_n_2_d | [1, 1, 2] | 19.0038 | 0.0449 | 0.0641 | 0.0561 | 0.0499 |

- 主库可直接命中的最大值为 **51.13 samples/s**，理论 CPU 需求约 **0.121 核当量**。三来源中的最大值为 **104.50 samples/s**，来自 `wide_resnet_500M_1024 / 8_a10_8_n_2_d` 的 Arena estimate 三元组。即使在 70% 目标利用率下，该行也只给约 **0.353 核**的示意配额。
- 在全部数值有效行中，与两组 60 s CPU 管线均值对照的吞吐不足记录数为 **0**。最低均值供给裕量为 **6.67 倍**。按最慢实测重复计，最低裕量为 **3.63 倍**。这些裕量只代表已测 loader、指定 affinity 与暖缓存情景。
- 更高的 GPU 吞吐在同一 `s_CPU` 假设下线性提高 CPU 需求。卡型最高样本行同时受 batch、规模、并行度和拓扑覆盖影响。例如全表最高值落在 A10 的 16 卡 estimate，不能据此断言 A10 单卡或相同拓扑更快。
- 加卡可能提高吞吐，但有放置和计划效应。一个可查主库例子为 `wide_resnet_1B_512` 的 A40，4 卡 `2_a40_2_n_2_d` 的最高可用条目是 20.31 样本/s，8 卡 `4_a40_4_n_2_d` 是 12.74 样本/s。这里没有控制节点数或 AP，因此只描述已观察到的组合。
- 实际瓶颈需要测量可用 loader CPU、真实输入速率、节点读份额、磁盘/网络和并发。单节点剩余配额低于上述阈值、I/O 或重预处理会改变结果，本审计没有数据证明它们发生。若所有 GPU 配置共享同一个 CPU 吞吐上限，取最小值只会保序或产生并列。必须有可验证的配置相关 CPU 上限，才可能发生排序翻转。

## 节点比例例算

最大 GPU throughput 行的节点占比，仍以成本较高的长窗 CPU profile 计算。例算只用于核查量级，实际客户机或模拟节点没有因此获得一条 CPU 配置。

| 假定节点预算/核当量 | 目标利用率 | 按 GPU 节点均摊 | 单输入节点承担全部 |
| --- | --- | --- | --- |
| 8 | 70% | 0.551% | 4.408% |
| 8 | 80% | 0.482% | 3.857% |
| 8 | 90% | 0.429% | 3.428% |
| 24 | 70% | 0.184% | 1.469% |
| 24 | 80% | 0.161% | 1.286% |
| 24 | 90% | 0.143% | 1.143% |
| 60 | 70% | 0.073% | 0.588% |
| 60 | 80% | 0.064% | 0.514% |
| 60 | 90% | 0.057% | 0.457% |

## 按来源、GPU 型号和卡数的上沿

以下每组保留一个最高吞吐的模型键（含规模和 batch），并列记录、其他 batch 和全部实验行见 CSV。`num_hosts × gpus_per_host` 是总卡数，布局字符串中的历史前缀原样保留。

| 来源 | GPU | 卡数 | 有效行数 | 组内峰值模型 | 组内最高样本/s | 对应 ρ80% 核 |
| --- | --- | --- | --- | --- | --- | --- |
| Optimal 标量 | A10 | 2 | 1 | wide_resnet_500M_256 | 20.81 | 0.0614 |
| Optimal 标量 | A10 | 4 | 2 | wide_resnet_500M_256 | 26.58 | 0.0785 |
| Optimal 标量 | A10 | 8 | 4 | wide_resnet_500M_512 | 47.57 | 0.1404 |
| Optimal 标量 | A10 | 16 | 8 | wide_resnet_500M_1024 | 51.13 | 0.1510 |
| Optimal 标量 | A100 | 1 | 1 | wide_resnet_500M_256 | 18.71 | 0.0552 |
| Optimal 标量 | A100 | 2 | 2 | wide_resnet_500M_256 | 32.94 | 0.0973 |
| Optimal 标量 | A100 | 4 | 8 | wide_resnet_1B_512 | 28.69 | 0.0847 |
| Optimal 标量 | A100 | 8 | 6 | wide_resnet_2B_512 | 24.30 | 0.0717 |
| Optimal 标量 | A40 | 1 | 1 | wide_resnet_500M_256 | 16.19 | 0.0478 |
| Optimal 标量 | A40 | 2 | 7 | wide_resnet_500M_512 | 29.49 | 0.0871 |
| Optimal 标量 | A40 | 4 | 6 | wide_resnet_500M_512 | 36.22 | 0.1069 |
| Optimal 标量 | A40 | 8 | 7 | wide_resnet_1B_256 | 16.03 | 0.0473 |
| Optimal 标量 | A40 | 16 | 8 | wide_resnet_2B_1024 | 19.63 | 0.0580 |
| Optimal 标量 | V100 | 1 | 1 | wide_resnet_500M_256 | 13.60 | 0.0402 |
| Optimal 标量 | V100 | 2 | 2 | wide_resnet_500M_256 | 23.88 | 0.0705 |
| Optimal 标量 | V100 | 4 | 4 | wide_resnet_500M_512 | 38.24 | 0.1129 |
| Optimal 标量 | V100 | 8 | 5 | wide_resnet_1B_512 | 26.00 | 0.0768 |
| Optimal 标量 | V100 | 16 | 9 | wide_resnet_2B_1024 | 40.65 | 0.1200 |
| Arena estimate 三元组 | A10 | 1 | 3 | wide_resnet_500M_1024 | 12.64 | 0.0373 |
| Arena estimate 三元组 | A10 | 2 | 34 | wide_resnet_500M_1024 | 23.96 | 0.0707 |
| Arena estimate 三元组 | A10 | 4 | 90 | wide_resnet_500M_1024 | 42.32 | 0.1250 |
| Arena estimate 三元组 | A10 | 8 | 81 | wide_resnet_500M_1024 | 69.02 | 0.2038 |
| Arena estimate 三元组 | A10 | 16 | 166 | wide_resnet_500M_1024 | 104.50 | 0.3085 |
| Arena estimate 三元组 | A100 | 1 | 3 | wide_resnet_500M_1024 | 19.79 | 0.0584 |
| Arena estimate 三元组 | A100 | 2 | 23 | wide_resnet_500M_1024 | 38.18 | 0.1127 |
| Arena estimate 三元组 | A100 | 4 | 126 | wide_resnet_1B_1024 | 35.30 | 0.1042 |
| Arena estimate 三元组 | A100 | 8 | 51 | wide_resnet_2B_1024 | 34.13 | 0.1008 |
| Arena estimate 三元组 | A40 | 1 | 6 | wide_resnet_500M_1024 | 17.43 | 0.0515 |
| Arena estimate 三元组 | A40 | 2 | 54 | wide_resnet_500M_1024 | 33.43 | 0.0987 |
| Arena estimate 三元组 | A40 | 4 | 156 | wide_resnet_500M_1024 | 54.81 | 0.1618 |
| Arena estimate 三元组 | A40 | 8 | 81 | wide_resnet_1B_1024 | 44.29 | 0.1308 |
| Arena estimate 三元组 | A40 | 16 | 80 | wide_resnet_2B_1024 | 36.42 | 0.1075 |
| 独立 ground truth 三元组 | A40 | 2 | 3 | wide_resnet_1B_256 | 19.00 | 0.0561 |
| 独立 ground truth 三元组 | A40 | 4 | 6 | wide_resnet_1B_256 | 10.01 | 0.0296 |
