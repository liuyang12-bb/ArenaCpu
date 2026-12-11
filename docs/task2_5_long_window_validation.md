# Task 2.5 CPU Benchmark 长窗口验证

**实测覆盖 6/6 组、18/18 次，失败尝试 0 次。** 2026-12-11 03:19:50 UTC−05 至 2026-12-11 03:47:31 UTC−05。每次预热至少 30 s，正式测量至少 60 s，最长正式墙时 60.27 s。每个配置按块打乱顺序测三轮。两种 CPU affinity 分别为 `[0,2,4,6]` 和 `[0,2,4,6,8,10,12,14]`。主进程和每个 Worker 都回读验证。GPU 未参与测量。

## 与 Task 2 短窗对照

保留 Task 2 相同数据、版本、管线路径、短窗对应配置和固定增强种子。JPEG 为 batch 64，GPT 为每批 8×512 token，prefetch 均为 2。以下均值和 95% Student-t 置信区间半宽来自短窗五次和长窗三次，CV 是三次长窗的样本标准差除以均值。长短窗在不同时间执行，差异同时包含运行条件和窗口效应。将均值相差不超过 10% 作为描述性接近标准。本批有 **0/6** 组达到该标准。该标准不构成等效检验。

| 场景 | 物理核/Worker | 单位 | 短窗均值 ± CI 半宽 | 长窗均值 ± CI 半宽 | 长窗变化 | 长窗 CV |
| --- | --- | --- | --- | --- | --- | --- |
| Wide-ResNet JPEG | 4 / 2 | 图像/s | 1,046.50 ± 47.09 | 697.01 ± 683.17 | -33.40% | 39.45% |
| Wide-ResNet JPEG | 8 / 4 | 图像/s | 1,851.07 ± 133.05 | 1,663.01 ± 38.85 | -10.16% | 0.94% |
| GPT Online | 4 / 2 | 百万 token/s | 1.63 ± 0.09 | 1.30 ± 0.09 | -20.29% | 2.74% |
| GPT Online | 8 / 4 | 百万 token/s | 3.12 ± 0.26 | 2.70 ± 0.11 | -13.37% | 1.69% |
| GPT Preprocessed | 4 / 2 | 百万 token/s | 12.67 ± 1.21 | 8.37 ± 2.58 | -33.96% | 12.42% |
| GPT Preprocessed | 8 / 4 | 百万 token/s | 20.21 ± 2.18 | 16.73 ± 0.72 | -17.26% | 1.73% |

| 场景 | 核/Worker | 短窗 CPU µs/样本 | 长窗 CPU µs/样本 | 成本变化 | 长窗成本 CV | 长窗 CPU µs/token | CPU 利用率 % 短→长 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Wide-ResNet JPEG | 4 / 2 | 1,854.09 ± 62.99 | 2,362.01 ± 404.37 | +27.39% | 6.89% | — | 48.5 → 40.4 |
| Wide-ResNet JPEG | 8 / 4 | 2,015.81 ± 171.88 | 2,309.73 ± 62.83 | +14.58% | 1.09% | — | 46.5 → 48.0 |
| GPT Online | 4 / 2 | 619.03 ± 31.09 | 771.47 ± 54.43 | +24.62% | 2.84% | 1.507 ± 0.106 | 49.3 → 49.0 |
| GPT Online | 8 / 4 | 611.47 ± 64.64 | 725.43 ± 24.49 | +18.64% | 1.36% | 1.417 ± 0.048 | 46.4 → 47.9 |
| GPT Preprocessed | 4 / 2 | 91.09 ± 7.72 | 128.77 ± 32.67 | +41.37% | 10.21% | 0.252 ± 0.064 | 56.1 → 52.2 |
| GPT Preprocessed | 8 / 4 | 100.15 ± 16.42 | 119.00 ± 5.19 | +18.82% | 1.75% | 0.232 ± 0.010 | 49.0 → 48.6 |

六组长窗每样本 CPU 成本的 CV 为 1.09–10.21%，成本均值相对短窗变化为 +14.58% 到 +41.37%。GPT 的 sample 是 512-token 序列。CPU 时间为主进程与全体 Worker 的 user+system 边界差值之和。利用率按已绑定逻辑处理器计，两个配置的各物理核均只用一个逻辑处理器。此表未统计单次测量内按时间分段的吞吐率，无法判断某次重复中间瞬时降速。CPU 成本、输出量、事件和内存采样见原始 JSONL。

## 内存、循环和后台负载

下表在每次完成 30 s 预热之后计算，给出三次重复所见的最小到最大值。RSS 和私有提交量的差为最后 10 s 采样均值减去最初 10 s 均值。斜率用全正式窗口样本作描述性线性拟合，单位 MB/min。后台核当量为 Short→Long 均值。这是全机扣除测量进程树后的忙时估计，无法知道后台任务是否争用同一批核心。

| 场景 | 核/Worker | RSS 和末–初 MB | 私有提交末–初 MB | RSS 斜率 MB/min | 私有提交斜率 MB/min | 语料等效遍数 | 后台核当量 短→长 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Wide-ResNet JPEG | 4 / 2 | 0.03–1.26 | -0.12–1.42 | -0.19–0.93 | -0.29–0.91 | 2.4–5.5 | 2.53 → 2.18 |
| Wide-ResNet JPEG | 8 / 4 | -0.80–-0.04 | -0.96–0.14 | -0.62–0.19 | -0.54–-0.27 | 10.5–10.7 | 4.10 → 2.18 |
| GPT Online | 4 / 2 | 0.04–0.15 | -0.22–-0.12 | -0.03–0.11 | -0.39–-0.26 | 270.2–285.3 | 2.32 → 2.06 |
| GPT Online | 8 / 4 | 0.02–0.19 | -0.34–-0.21 | -0.04–0.07 | -0.55–-0.49 | 568.7–588.1 | 2.10 → 1.71 |
| GPT Preprocessed | 4 / 2 | -0.07–-0.02 | -0.35–-0.31 | -0.15–-0.07 | -0.51–-0.45 | 1,557.9–2,000.7 | 2.83 → 3.49 |
| GPT Preprocessed | 8 / 4 | -0.19–-0.15 | -0.58–-0.55 | -0.32–-0.27 | -0.87–-0.82 | 3,504.8–3,622.4 | 3.07 → 2.34 |

![三次重复的 RSS 和与私有提交量相对首个样本的变化](../data/cpu_benchmark/long_window/memory_trace.png)

用一个描述性筛查判断各重复是否一致增长。要求三次重复的末–初差都大于 1 MB，且拟合斜率都大于 1 MB/min。达到该条件的 RSS 和配置为 **无**，私有提交配置为 **无**。短时正斜率可能来自工作集、分配器或 OS 页驻留变化，不能把 60 s 内的结果外推为内存泄漏或长期稳定。

正式测量期间全机可用内存采样最低约 1,657 MB，无法用它检验硬缺页。图像循环按 9,469 JPEG，GPT 循环按 280,744 个有效 ID（含 EOT），等效遍数由产出计数除以语料大小。反复访问相同语料、预热和 OS 文件缓存共同影响文件路径。本试验没有清缓存或强制发生物理磁盘读取。

4 核、2 Worker JPEG 的最慢重复为 379.6 图像/s，另外两次为 846.9–864.5 图像/s。最慢一次的进程树 CPU 利用率为 24.2%，另两次为 48.4–48.6%。同期全机后台分别为 2.90 和 1.57–2.06 核当量。观测与后台干扰相容，但没有可将差异归因到背景进程、文件缓存或温度的对照。

## 电源、频率和温控

- 主机 `AMD Ryzen 7 6800H with Radeon Graphics`，Windows `Windows-11-10.0.26300-SP0`，8 个物理核、16 个逻辑处理器。电源方案为 Balanced，正式窗口电源接入采样为 `ac`。
- 正式窗口内按约 5 s 采集 [Windows CurrentMhz 和 MhzLimit](https://learn.microsoft.com/en-us/windows/win32/power/processor-power-information-str)。各 affinity 处理器的报告频率范围为 1,989–2,508 MHz，频率上限报告值为 3201 MHz。它们是系统报告的功耗/时钟状态，不能替代每核有效频率或连续硬件计数。
- CIM 只读旁路每约 30 s 采样，覆盖 17/18 个正式窗口，共记录 50 个系统快照（含预热或进程边界）。Windows ACPI 热区温度约 40.9–45.9 ℃，不是已识别的 CPU 封装传感器。热区 passive limit 观测为 100–100%，热区 ThrottleReasons 原码 [0]。处理器 PerformanceLimit 观测为 100–100%，flags 原码 [1]。探测启动较晚，未覆盖早期所有试验。没有据此断定发生或排除短暂的 CPU 热降频。CIM 采样开销留在后台观测中。

## 复现和文件

原 Runner 的 `one` 入口仍执行数据处理、计时和统计。新脚本只创建六组对照计划、串行运行并保存旁路遥测。它验证 Task 2 原代码和原始数据哈希。沿用 [Task 2 数据准备、依赖和环境](task2_experiment_design.md)。

```powershell
$py = ".\.venv-cpu-benchmark\Scripts\python.exe"
$newPlan = "data/cpu_benchmark/replay/task2_5_new/plan.json"
& $py -B tools/task2_5_long_window.py plan --plan $newPlan
& $py -B tools/task2_5_long_window.py run --plan $newPlan
# 可选，在另一个 PowerShell 会话、测量运行时读取 CIM 旁路
& .\tools\task2_5_thermal_probe.ps1 -RunLock "data/cpu_benchmark/replay/task2_5_new/.running" -OutputFile "data/cpu_benchmark/replay/task2_5_new/system_telemetry.jsonl"
```

从提交的固定计划和原始记录重建本次表和图，可在仓库根目录运行下列命令。`--arena` 指向固定的官方 Arena `87b09e9` 检出目录，`--artifact-zip` 可指定 [Zenodo 原包](https://zenodo.org/records/18870526) 以一并核对发布文件。

```powershell
& $py -B tools/task2_5_audit.py --arena "../hetero-arena/repos/arena"
& $py -B tools/task2_5_reports.py
```

[固定计划](../data/cpu_benchmark/long_window/plan.json) · [实测原始 trial](../data/cpu_benchmark/long_window/trials.jsonl) · [事件日志](../data/cpu_benchmark/long_window/events.jsonl) · [亲和性 CPU 遥测](../data/cpu_benchmark/long_window/telemetry.jsonl) · [系统热区遥测](../data/cpu_benchmark/long_window/system_telemetry.jsonl) · [衍生比较与逐试验诊断](../data/cpu_benchmark/long_window/comparison.json)

Task 2 原始数据保持不变。此处的 `measured` 是数据管线观测，`derived` 是用观测做的描述统计。CPU/GPU 跨工作负载推算另外标为 `illustrative`。
