# Task 2 数据字典

[设计与运行命令](task2_experiment_design.md) · [实测报告](task2_benchmark_report.md)

## 文件索引

| 文件 | 内容 |
| --- | --- |
| [正式计划](../results/cpu_benchmark/plan.json) | 所有配置、顺序、源码哈希、实施 Git commit、输入文件摘要、软件与主机。 |
| [Wide-ResNet 原始试验](../results/cpu_benchmark/wide_resnet/trials.jsonl) · [GPT 原始试验](../results/cpu_benchmark/gpt/trials.jsonl) | 一行一个成功实测。GPT Online 和 Preprocessed 由 `scenario` 区分。 |
| [事件日志](../results/cpu_benchmark/events.jsonl) | 每次尝试的 run ID、顺序、UTC 完成时间、退出码、stderr。失败时保存额外诊断。 |
| [先导原始数据](../results/cpu_benchmark/smoke) | 单次预检，不进入统计或查询。 |
| [逐次平表](../data/cpu_benchmark/processed/trial_metrics.csv) | 正式原始指标的分析子集，按计划顺序排序。 |
| [配置汇总 CSV](../data/cpu_benchmark/processed/configuration_summary.csv) · [汇总 JSON](../data/cpu_benchmark/processed/summary.json) | 按配置分组的统计、覆盖率和来源。JSON 另有时间范围、每阶段每样本耗时、关联 run ID 与缺测 ID。 |
| [图表目录](../results/cpu_benchmark/figures) | 同一汇总 JSON 生成的 PNG，均值为重复试验的算术均值。 |

## 原始 JSONL 字段

| 字段 | 含义与单位 |
| --- | --- |
| `run_id`, `config_id`, `replicate`, `order_index`, `cohort`, `profile` | 试验与配置标识、重复序号、随机计划里的 1 起始顺序、计划分组和预检/正式标记。 |
| `workload`, `scenario` | `wide_resnet/jpeg_augment` 或 `gpt/gpt_online`、`gpt/gpt_preprocessed`。 |
| `dataset`, `dataset_version`, `dataset_sha256`, `tokenizer` | 源数据集、版本、源归档 SHA-256、GPT tokenizer。图像无 tokenizer。 |
| `cpu_model`, `physical_cores`, `logical_threads`, `os`, `software_versions`, `host_memory_total_bytes` | 整台主机可见规格，以及解释器和库版本。未安装的库记空值。 |
| `affinity_kind`, `cpu_cores`, `cpu_affinity`, `actual_cpu_affinity`, `worker_cpu_affinities` | 亲和性类型、允许的逻辑处理器个数、目标逻辑编号、进程实际编号。物理核型仅选每个核的一个逻辑编号。 |
| `num_workers`, `batch_size`, `sequence_length`, `prefetch_factor` | Worker 数、每批样本数、GPT 每条序列的 token 数、每 Worker 可预取批数。无 Worker 时 prefetch 为空。 |
| `random_seed`, `timestamp`, `implementation_commit` | 用于输入和变换的种子、UTC 测量进程准备开始时间、实验实现提交。执行顺序种子在计划。 |
| `warmup_seconds`, `measurement_seconds`, `min_wrn_images`, `min_gpt_tokens` | 两个时间下限（秒）和正式产出数量下限。取整到完整批。 |
| `warmup_actual_seconds`, `warmup_batches`, `wall_time_seconds`, `startup_seconds`, `total_trial_seconds` | 实际预热墙时和批次、实际正式墙时、loader 初始化、进程内部整个试验的墙时。单位秒的字段均是 elapsed time。 |
| `batches`, `processed_samples`, `processed_tokens` | 完整消费的批次、图像数或 GPT 序列数、最终 GPT token 数。图像 token 数为零。 |
| `samples_per_second`, `sequences_per_second`, `tokens_per_second` | 图像/序列数或有效 token 数除以正式墙时。图像的 sequence/token 速率留空。 |
| `cpu_seconds`, `parent_cpu_seconds`, `worker_cpu_seconds` | 正式窗口边界内任务进程树的 CPU 秒、父进程 CPU 秒、各 Worker 的 CPU 秒数组。均为 user+system 的差额。 |
| `cpu_seconds_per_sample`, `cpu_seconds_per_token` | 进程树 CPU 秒除以输出数。GPT 的 sample 是每条序列，端到端时钟耗时在 `wall_time_seconds`。图像的 per-token 字段留空。 |
| `cpu_utilization_pct` | 100 × CPU 秒 ÷ 正式墙时 ÷ affinity 宽度。Windows CPU 计数粒度或采样边界可使值小幅偏离 0–100%。 |
| `host_other_cpu_cores_avg`, `min_host_available_mb` | 全系统 busy CPU 秒扣除本试验进程树，再除墙时得到的粗略后台占用逻辑核当量，以及正式采样期间主机可用内存最小值。前者无法判断后台在哪些核执行。 |
| `parent_rss_mb`, `worker_rss_mb`, `worker_peak_rss_by_worker_mb` | 父进程 sampled peak RSS、每次采样将所有 Worker 的 RSS 相加后取最大值、各 Worker 单独的 peak RSS。单独的峰值可能发生在不同时刻。 |
| `process_tree_rss_mb`, `peak_memory_mb` | 每次先同一采样相加父进程和 Worker RSS，前者取算术均值，后者取观测最大值。RSS 和可能重复计共享页。 |
| `peak_private_commit_mb`, `end_tree_uss_mb`, `prefetch_shared_buffer_mb` | Windows 各进程私有提交量之和的采样峰值、结束时 USS 之和、预取共享环形缓冲的名义容量。Private commit 可含未驻留部分。USS 只有末端点。缓冲容量不能直接加到 RSS。 |
| `memory_poll_interval_s`, `memory_sample_count`, `memory_samples` | RSS/私有提交量采样周期（0.25 s）、采样数、带秒偏移和主机可用量的采样序列。峰值可能漏掉采样间的短尖峰。所有 MB 均为 10⁶ B。 |
| `stage_wall_seconds`, `online_source_tokens_encoded`, `output_checksum`, `measurement_batch_start` | 各处理阶段在各进程的墙时累计、在线编码的源 token 工作量、消费时批首尾标量的诊断和、正式窗口首批序号。非加密 checksum。 |

## 汇总和查询约定

汇总脚本拒绝不符合计划的试验、重复的 run ID、错配的 affinity、数据哈希、软件版本、计数或时间窗。仅至少五次有效重复的配置标记 `eligible=true`。配置表每项均值有样本标准差和两侧 95% Student-t 置信区间。样本标准差来自不同试验，误差条不包含跨机器、不同缓存、输入或系统负载带来的系统误差。热力格标注均值与区间半宽。空值表示字段不适用或数据不可得。

[查询模块](../benchmark/query.py) 只查询已合格数据。接口精确值返回 `measured_throughput` 与 `predicted_throughput`。CPU 或 Worker 轴中间配置可对实测邻居插值，但需要同一数据、场景、batch、序列长度、prefetch 和亲和性种类，且邻接角点都存在。插值仅填写 `predicted_throughput`。它的 `confidence_interval` 记录拟合邻点的区间包络。内存给相关实测重复中的最大 sampled peak RSS 和最大 sampled peak private commit。超出适用范围返回 `extrapolation`，数值为空。缺少控制组合或邻点返回 `not_found`。不在 SMT 与物理核类型之间插值。

调用参数 workload 取 `wide_resnet`、`gpt_online` 或 `gpt_preprocessed`，GPT 省略 `sequence_length` 时按 512 查询，`prefetch_factor=None` 用于零 Worker。返回适用 CPU/Worker 范围、每个邻点权重、实际 run ID 和数据来源。吞吐量单位随场景返回。

```powershell
& $py -B -m benchmark.query wide_resnet 4 2 64 2
& $py -B -m benchmark.query gpt_online 4 2 8 2 --sequence-length 1024
& $py -B -m benchmark.query gpt_preprocessed 3 2 8 2
& $py -B -m benchmark.query wide_resnet 20 2 64 2
```
