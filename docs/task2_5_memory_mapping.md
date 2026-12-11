# Task 2.5 主机内存映射

## 已测量对象（measured）

[内存数据表](../data/arena/memory_demand_estimates.csv) 保留 Task 2 全部 329 个控制配置及 Task 2.5 六个长窗配置。每行是一棵 loader 进程树，保存时间窗口、affinity、Worker 数、batch、sequence length、prefetch、重复 ID，以及各项均值、实测最大值和 95% t 区间。单位 MB 为 10⁶ B。长窗的逐次采样和窗口内变化见[长窗口验证报告](task2_5_long_window_validation.md)。

| 字段 | 可用于 | 限制 |
| --- | --- | --- |
| `process_tree_rss_mb`, `peak_memory_mb` | 对同一采样中的父进程与 Worker RSS 相加，分别提供时间均值和采样峰值 | 共享页可能跨进程重复计数。不同进程或任务峰值非必然同时到达 |
| `peak_private_commit_mb` | 预算该进程树私有虚拟内存提交量 | 可含非驻留页。不能从它直接推断物理常驻内存 |
| `end_tree_uss_mb` | 从结束时各进程私有常驻页之和比较不同 loader 配置 | 仅末点，无峰值。共享页不在此项 |
| `prefetch_shared_buffer_mb` | 槽位数 × 每批张量大小。每独立进程树一个共享环 | 名义容量，不反映所有页是否驻留。不要加到已经包含这些页的 RSS 和上 |

下表示例为 Task 2 的 4 个物理核、64 张图每批。均值来自每配置五次有效测量。图像张量为 NCHW float32。原始文件保存全矩阵及 GPT 的对应数据。

| Worker | Prefetch | RSS sampled peak MB | 峰值私有提交 MB | 名义共享缓冲 MB |
| --- | --- | ---: | ---: | ---: |
| 0 | 空 | 55.9 | 43.7 | 0 |
| 2 | 2 | 162.7 | 96.2 | 28.31 |
| 2 | 4 | 191.1 | 96.7 | 56.62 |
| 8 | 2 | 518.6 | 291.6 | 113.25 |
| 8 | 4 | 634.7 | 295.4 | 226.49 |

在 2 Worker、PF2 条件下，图像 batch 由 32 增至 128 时，峰值 RSS 和的均值约由 142 MB 增至 202 MB。Worker 和预取槽位能抬升 loader 占用。64 每批时从 PF2 到 PF4，8 Worker 的 RSS 和增加约 116 MB，私有提交量仅增加约 4 MB。在本 loader 共享环的实现中，这两项获取的是不同资源口径。不会把 RSS 差额证明为独占 RAM 的增量。

## 节点账目需要的参数（illustrative）

用 `I_h` 表示节点 h 上经验证的读取 Rank 集合，并把共享同一 loader 的 Rank 合并为独立 loader 集合 `L_h`。需要每个 loader 的局部 batch `B_l`、Worker 数 `W_l`、prefetch `P_l`、图像形状或序列长度，以及 dtype。独立共享环集合为 `Q_h`，可由独立 loader 分配，也可跨 loader 共享。对于与 Task 2 相同的缓冲算法，第 q 个环的名义字节数如下。

`S_q = W_q × P_q × B_q × d_q`

其中 `d_q` 为输出样本的字节数。在 Task 2 的单进程（无 Worker）情形没有共享环。其他框架的队列所有权、延迟分配或复制可能不同。下列预算按账目分开计算。

- **私有提交量候选。** `Σ(loader 私有提交量) + runtime 私有提交量`。先通过局部配置查或测每个独立 loader。独立 loader 的和是记账估计，不能证明同时峰值。共享环若计入系统提交，应按环唯一计量并保留区域的提交状态。
- **物理内存候选。** 测量任务和系统的同时采样 PSS（支持的平台）或去重后的私有与共享驻留页。预算分别计入 `Σ(loader 私有驻留) + Σ(逐共享环驻留) + 其他唯一驻留`。其他项覆盖 trainer、Ray、host-to-device staging、运行库共享页及内核文件缓存中应计入预算的部分，须按定义防止重复。将 loader 的末端 USS 求和只能得到末端私有驻留量。
- **资源可行性。** 先指定每节点可用 RAM（扣预留、同机负载）或私有/系统提交预算，再按同一种口径比较。只使用 RSS 和可快速筛查异常增长。它不足以作物理内存硬阈值。
- **映射条件。** 需确认由 driver 或局部 Rank 读取、每个输入 DP replica 的节点与 batch、每个独立 loader 的 Worker 数及队列、是否有跨 Rank 共享，以及容器/节点可用 RAM。缺失时，表中的 `arena_*` 字段故意为空。Arena Ray 示例的对象存储容量和论文的 GPU 显存也不能代入这些 RAM 字段。

**结论。** 单树内存开销可实测、可复算。主机内存可能在高 Worker、多个独立 loader 共置或紧张节点上制约可行性。当前证据没有识别出任何一个实际 Arena GPU/AP 布局发生了主机内存瓶颈。详见[输入语义审计](task2_5_arena_workload_alignment.md)。
