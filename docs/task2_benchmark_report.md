# Task 2 CPU-only 数据管线实测报告

[实验设计与复现](task2_experiment_design.md) · [数据字典](task2_data_dictionary.md)

**完整矩阵已测完。** 已验证 **1,645/1,645** 次正式试验，**329/329** 个配置达到每组至少五次重复。执行日志记录 0 次失败尝试。第一条与最后一条试验起始时间为 2026-12-11 00:09:07 UTC−05 和 2026-12-11 02:38:20 UTC−05。实施提交 `f41e3b2920ee11e46ef8259fc840da62efcc8812`。以下切片展示均值 ± 95% Student-t 置信区间半宽，图中保留控制变量相同的各组。缺测格保留为空。

| 场景 | 计划配置 | 合格配置 | 有效试验 / 计划 |
| --- | --- | --- | --- |
| Wide-ResNet | 189 | 189 | 945 / 945 |
| GPT Online | 70 | 70 | 350 / 350 |
| GPT Preprocessed | 70 | 70 | 350 / 350 |

## 1. CPU 核数与吞吐

固定 2 Worker、prefetch 2。图像 batch 64，GPT 每批 8×512 token。相同的配置下，固定 2 Worker 也限制了可以同时执行预处理的 Worker 数。12/16 是 SMT 额外测量。

| affinity | JPEG 图像/s | Online 千 token/s | Preprocessed 千 token/s |
| --- | --- | --- | --- |
| 1 物理核 | 487 ± 40 | 631.8 ± 176.8 | 5,015.2 ± 119.3 |
| 2 物理核 | 1,020 ± 75 | 1,613.4 ± 52.0 | 10,473.5 ± 739.9 |
| 4 物理核 | 1,047 ± 47 | 1,634.4 ± 94.9 | 12,673.7 ± 1,212.1 |
| 6 物理核 | 1,071 ± 23 | 1,612.0 ± 63.6 | 12,932.5 ± 807.7 |
| 8 物理核 | 1,082 ± 42 | 1,670.3 ± 80.0 | 12,466.0 ± 1,131.0 |
| 12 逻辑线程（SMT） | 1,056 ± 75 | 1,452.8 ± 225.9 | 11,989.5 ± 305.5 |
| 16 逻辑线程（SMT） | 1,048 ± 56 | 1,467.7 ± 159.2 | 11,963.2 ± 504.4 |

- **Wide-ResNet。** 1→8 核为 2.22 倍。1→2、2→4、4→6、6→8 核的吞吐变化依次为 +109.2%、+2.6%、+2.4%、+1.0%。每新增一核的最大增量出现在 1→2 核（+532.3 图像/s），最小增量出现在 6→8 核（+5.5 图像/s）。
- **GPT Online。** 1→8 核为 2.64 倍。1→2、2→4、4→6、6→8 核的吞吐变化依次为 +155.3%、+1.3%、-1.4%、+3.6%。每新增一核的最大增量出现在 1→2 核（+981.5 千 token/s），最小增量出现在 4→6 核（-11.2 千 token/s）。
- **GPT Preprocessed。** 1→8 核为 2.49 倍。1→2、2→4、4→6、6→8 核的吞吐变化依次为 +108.8%、+21.0%、+2.0%、-3.6%。每新增一核的最大增量出现在 1→2 核（+5,458.3 千 token/s），最小增量出现在 6→8 核（-233.3 千 token/s）。

这些增量是控制切片上的观测均值，区间交叠时小差异不宜解读成确定优劣。固定 8 Worker 时，12 和 16 逻辑线程相对 8 物理核的均值变化为 Wide-ResNet +9.7% / +5.6%、GPT Online +10.4% / +2.5%、GPT Preprocessed +25.6% / +27.2%。SMT 收益取决于负载和之前使用的并行度。完整 Worker 曲线见 [图像](../results/cpu_benchmark/figures/jpeg_augment_cpu_scaling.png)、[GPT Online](../results/cpu_benchmark/figures/gpt_online_cpu_scaling.png)、[GPT Preprocessed](../results/cpu_benchmark/figures/gpt_preprocessed_cpu_scaling.png) 和 [CPU×Worker 热力图](../results/cpu_benchmark/figures/cpu_worker_heatmaps.png)。

## 2. Worker 数与 batch size

下表固定图像 batch 64 或 GPT 8×512。Worker 大于 0 时 prefetch 2。零 Worker 由主进程完成批构建并消费。

| 场景 | 物理核 | 0 Worker | 1 Worker | 2 Worker | 4 Worker | 8 Worker |
| --- | --- | --- | --- | --- | --- | --- |
| Wide-ResNet（图像/s） | 1 | 528 ± 37 | 513 ± 33 | 487 ± 40 | 398 ± 77 | 366 ± 48 |
| Wide-ResNet（图像/s） | 4 | 545 ± 22 | 531 ± 30 | 1,047 ± 47 | 1,721 ± 536 | 1,533 ± 507 |
| Wide-ResNet（图像/s） | 8 | 566 ± 33 | 536 ± 52 | 1,082 ± 42 | 1,851 ± 133 | 2,912 ± 341 |
| GPT Online（千 token/s） | 1 | 858 ± 97 | 801 ± 111 | 632 ± 177 | 491 ± 87 | 530 ± 95 |
| GPT Online（千 token/s） | 4 | 825 ± 68 | 822 ± 111 | 1,634 ± 95 | 3,065 ± 262 | 2,648 ± 626 |
| GPT Online（千 token/s） | 8 | 829 ± 150 | 813 ± 105 | 1,670 ± 80 | 3,120 ± 258 | 4,093 ± 583 |
| GPT Preprocessed（千 token/s） | 1 | 6,602 ± 793 | 5,223 ± 388 | 5,015 ± 119 | 4,152 ± 854 | 3,786 ± 615 |
| GPT Preprocessed（千 token/s） | 4 | 7,381 ± 479 | 6,760 ± 573 | 12,674 ± 1,212 | 20,533 ± 963 | 19,183 ± 1,691 |
| GPT Preprocessed（千 token/s） | 8 | 6,954 ± 1,869 | 7,339 ± 1,195 | 12,466 ± 1,131 | 20,215 ± 2,180 | 26,040 ± 4,106 |

- **Wide-ResNet。** 1 核时 0 Worker 均值最高，8 Worker 低 30.8%。4 核时 4 Worker 均值最高，比 0 Worker 高 215.9%，继续增加到 8 Worker 后下降 10.9%。8 核时 8 Worker 均值最高，比 4 Worker 高 57.3%。
- **GPT Online。** 1 核时 0 Worker 均值最高，8 Worker 低 38.2%。4 核时 4 Worker 均值最高，比 0 Worker 高 271.4%，继续增加到 8 Worker 后下降 13.6%。8 核时 8 Worker 均值最高，比 4 Worker 高 31.2%。
- **GPT Preprocessed。** 1 核时 0 Worker 均值最高，8 Worker 低 42.7%。4 核时 4 Worker 均值最高，比 0 Worker 高 178.2%，继续增加到 8 Worker 后下降 6.6%。8 核时 8 Worker 均值最高，比 4 Worker 高 28.8%。

这些均值最高的位置只描述表中设置，包含 IPC、预取与共享内存成本。单核和高 Worker 的组合共享同一 affinity，不能按 Worker 数解释为新增了 CPU 容量。所有均值和区间见 [Worker 吞吐图](../results/cpu_benchmark/figures/throughput_by_workers.png)。

固定 4 物理核和 2 Worker，比较 Wide-ResNet 图像 batch 和 prefetch。96×96×3 float32 输出尺寸固定。这个切片既显示吞吐变化，也显示批容量对内存的影响。

| 图像 batch | PF2 图像/s | PF4 图像/s | PF2 峰值 RSS 和 MB | PF4 峰值 RSS 和 MB |
| --- | --- | --- | --- | --- |
| 32 | 1,074 ± 36 | 1,044 ± 56 | 142.1 ± 1.3 | 156.3 ± 1.4 |
| 64 | 1,047 ± 47 | 995 ± 101 | 162.7 ± 1.3 | 191.1 ± 2.9 |
| 128 | 1,032 ± 60 | 819 ± 168 | 201.7 ± 5.3 | 259.8 ± 4.5 |

[不同 batch size 的完整曲线](../results/cpu_benchmark/figures/wide_resnet_batch_size.png) 包含 4 核和 8 核的 0–8 Worker。

## 3. CPU 成本与 GPT 两种路径

这是固定 4 物理核、2 Worker、prefetch 2 的实测。CPU µs 是各参与进程的累计 CPU 时间，换算为 CPU-seconds/sample 或 CPU-seconds/token 需乘 10⁻⁶。图像的样本是一张图，GPT 的样本是一条满长序列，应在各自单位下使用。

| 场景 | 序列长度 | 吞吐 | 序列/s | CPU µs / 样本 | CPU µs / token | 亲和性 CPU 利用率 % |
| --- | --- | --- | --- | --- | --- | --- |
| Wide-ResNet | — | 1,046.5 ± 47.1 图像/s | — | 1,854.09 ± 62.99 | — | 48.5 ± 0.6 |
| GPT Online | 512 | 1,634.4 ± 94.9 千 token/s | 3,192 ± 185 | 619.03 ± 31.09 | 1.209 ± 0.061 | 49.3 ± 1.0 |
| GPT Preprocessed | 512 | 12,673.7 ± 1,212.1 千 token/s | 24,753 ± 2,367 | 91.09 ± 7.72 | 0.178 ± 0.015 | 56.1 ± 1.6 |
| GPT Online | 1024 | 1,679.2 ± 172.0 千 token/s | 1,640 ± 168 | 1,212.56 ± 146.29 | 1.184 ± 0.143 | 49.4 ± 1.4 |
| GPT Preprocessed | 1024 | 13,948.4 ± 1,180.0 千 token/s | 13,622 ± 1,152 | 157.95 ± 8.74 | 0.154 ± 0.009 | 53.7 ± 2.1 |

512 token 序列下，Preprocessed 的均值吞吐为 Online 的 7.75 倍，Online 每 token 的 CPU 成本为 Preprocessed 的 6.80 倍。1,024 token 序列下，Preprocessed 的均值吞吐为 Online 的 8.31 倍，Online 每 token 的 CPU 成本为 Preprocessed 的 7.68 倍。Preprocessed 的测量从读取已分词 ID 开始，离线准备时间未计入。Online 会对实际读到的文本执行 GPT-2 BPE，并输出与 Preprocessed 相同的 token 序列。图像和 GPT 的一个样本分别代表一张图像和一条序列，两者在同一台主机测量，比较时应保留各自的样本含义。完整 [每样本 CPU 成本](../results/cpu_benchmark/figures/cpu_cost_per_sample.png) 和 [每 token CPU 成本](../results/cpu_benchmark/figures/gpt_cpu_cost_per_token.png) 包含多个 Worker、CPU 与序列长度。

各阶段的墙时也独立记录。相同 4 核、2 Worker 配置下的图像 batch 64 和 GPT 8×512 的前三个记录段如下。多 Worker 可以重叠执行，阶段总和不能代替端到端墙时，IPC 和批交付另体现在正式窗口。

| 场景 | 记录到的前三段 µs / 样本 |
| --- | --- |
| Wide-ResNet | `jpeg_decode` 517.2 ± 23.6, `resize` 474.7 ± 15.2, `file_read` 460.5 ± 19.0 |
| GPT Online | `tokenization` 456.7 ± 19.5, `file_read` 60.7 ± 3.3, `sequence_construct` 58.0 ± 4.7 |
| GPT Preprocessed | `file_read` 42.5 ± 3.5, `sequence_construct` 13.5 ± 1.3, `sequence_packing` 2.6 ± 0.3 |

## 4. 主机内存

固定 4 核，图像 batch 64，GPT 8×512。单位 MB（10⁶ B）。零 Worker 的 prefetch 为空并放在 PF2 两列供比较。

| 场景 | Workers | PF2 峰值 RSS 和 | PF2 峰值私有提交 | PF4 峰值 RSS 和 | PF4 峰值私有提交 |
| --- | --- | --- | --- | --- | --- |
| Wide-ResNet | 0 | 55.9 ± 2.0 | 43.7 ± 2.2 | — | — |
| Wide-ResNet | 1 | 101.8 ± 0.4 | 62.0 ± 0.4 | 116.2 ± 0.6 | 62.4 ± 0.6 |
| Wide-ResNet | 2 | 162.7 ± 1.3 | 96.2 ± 1.8 | 191.1 ± 2.9 | 96.7 ± 2.8 |
| Wide-ResNet | 4 | 281.9 ± 4.9 | 161.6 ± 5.0 | 338.9 ± 4.3 | 163.6 ± 3.7 |
| Wide-ResNet | 8 | 518.6 ± 3.9 | 291.6 ± 4.5 | 634.7 ± 9.8 | 295.4 ± 9.0 |
| GPT Online | 0 | 66.8 ± 0.2 | 52.3 ± 0.2 | — | — |
| GPT Online | 1 | 102.6 ± 0.2 | 75.3 ± 0.2 | — | — |
| GPT Online | 2 | 167.3 ± 0.3 | 125.4 ± 0.4 | — | — |
| GPT Online | 4 | 296.8 ± 0.4 | 225.9 ± 0.4 | — | — |
| GPT Online | 8 | 555.0 ± 0.5 | 426.1 ± 0.5 | — | — |
| GPT Preprocessed | 0 | 38.9 ± 0.3 | 25.8 ± 0.3 | — | — |
| GPT Preprocessed | 1 | 74.9 ± 0.2 | 49.8 ± 0.3 | — | — |
| GPT Preprocessed | 2 | 111.9 ± 0.1 | 74.5 ± 0.2 | — | — |
| GPT Preprocessed | 4 | 185.7 ± 0.2 | 123.7 ± 0.2 | — | — |
| GPT Preprocessed | 8 | 333.5 ± 0.2 | 222.5 ± 0.3 | — | — |

从 0 到 8 Worker、其余保持不变时，Wide-ResNet 的RSS 和由 55.9 增至 518.6 MB。Wide-ResNet 的私有提交量由 43.7 增至 291.6 MB。GPT Online 的RSS 和由 66.8 增至 555.0 MB。GPT Online 的私有提交量由 52.3 增至 426.1 MB。GPT Preprocessed 的RSS 和由 38.9 增至 333.5 MB。GPT Preprocessed 的私有提交量由 25.8 增至 222.5 MB。

对图像批次，PF4 使名义共享缓冲容量较 PF2 翻倍。固定 8 Worker 时，这两档的峰值 RSS 和为 518.6→634.7 MB，峰值私有提交量为 291.6→295.4 MB。进程树 RSS 对共享映射可能重复计数。Windows private commit 也包含可能未驻留的私有页。两者在 [内存图](../results/cpu_benchmark/figures/worker_memory.png) 分开报告，结束点 USS 和共享缓冲容量保留在数据中。0.25 s 采样可能漏掉短尖峰。

## 5. 实验质量和可迁移范围

| 场景 | 有效次数 | 输出数 最小/中位/最大 | 正式墙时 s 最小/中位/最大 | 后台核当量 中位/最大 | 主机可用内存最低 MB |
| --- | --- | --- | --- | --- | --- |
| Wide-ResNet | 945 | 512 / 1,792 / 9,216 | 1.50 / 1.87 / 11.94 | 2.37 / 11.50 | 298 |
| GPT Online | 350 | 577,536 / 1,861,632 / 8,290,304 | 1.50 / 1.51 / 1.67 | 2.03 / 5.94 | 402 |
| GPT Preprocessed | 350 | 3,776,512 / 12,771,328 / 59,187,200 | 1.50 / 1.50 / 1.52 | 2.11 / 8.88 | 490 |

输出计数分别是图像与有效 GPT token。两种 GPT 场景还保存每秒序列数、每序列 CPU 秒和每 token CPU 秒。单机串行运行，Windows Balanced 电源模式，使用真实的文件读取和重复预热的 OS 文件缓存。短时窗口、语料循环、后台宿主 CPU 占用和内存压力是可能干扰。后台核当量按全机 CPU 计数估计，无法确定后台与目标的 affinity 是否重叠。温度和动态频率没有测量，可用内存下限也无法证明是否发生分页。误差条反映这五次的离散性，不能推断长时间热稳态。CPU 核扩展、Worker 最优点、私有提交和预取开销需要在目标 CPU、OS、数据规模、读取介质和训练消费方式上重测。结果覆盖这条 96×96 JPEG 流水线及这个 GPT-2 BPE、语料与打包规则。

## 6. 后续可用数据和边界

- **对齐单位。** Wide-ResNet 给 images/s，可以与每个 GPU/AP 配置所用的同定义样本/秒对齐。Task 1 的 Arena Wide-ResNet 全局 batch 是 256/512/1,024，CPU 试验的局部 batch 是 32/64/128。后续须显式匹配真实加载配置、图像变换和局部/全局批语义。
- **GPT 独立 Benchmark。** Task 1 审计确认主库没有 GPT profile，未使用 BERT 作为替代。查询接口用 `tokens/s` 并提供 CPU 成本，原始数据和汇总同时保留 `sequences/s`。未来能够用同一有效 token 定义对齐 GPT GPU 的 token 吞吐时才可合用。
- **CPU 与内存。** `cpu_seconds_per_sample`、`cpu_seconds_per_token`、CPU 利用率和 sampled host memory 可以作为同平台的离线输入量。没有测训练进程、GPU runtime 或应用同时运行时的主机内存。内存值只覆盖数据 loader 进程树。
- **查询。** [实现](../benchmark/query.py) 只使用合格重复。精确命中有实测均值和区间。完整邻点可在相同控制配置中插值。超出 CPU/Worker 范围显式标注 `extrapolation`，数值为空。尚无某个 batch、prefetch 或序列长度的合格邻点时保留缺测。接口不触及 Arena。

## 7. 证据与版本

- [随机计划和主机环境](../results/cpu_benchmark/plan.json) · [执行日志](../results/cpu_benchmark/events.jsonl) · [JPEG JSONL](../results/cpu_benchmark/wide_resnet/trials.jsonl) · [GPT JSONL](../results/cpu_benchmark/gpt/trials.jsonl)
- [配置 CSV](../data/cpu_benchmark/processed/configuration_summary.csv) · [逐次指标 CSV](../data/cpu_benchmark/processed/trial_metrics.csv) · [配置和来源 JSON](../data/cpu_benchmark/processed/summary.json)
- [图表](../results/cpu_benchmark/figures) · [正式分析脚本](../benchmark/analysis) · [依赖锁](../benchmark/requirements.lock.txt)

本阶段没有修改 Arena、Task 1 文件、GPU 性能数据或调度代码，也没有训练或开发混合性能模型。
