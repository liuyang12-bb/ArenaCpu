"""Render Task 2.5 findings from the verified long-window and CPU demand data."""
from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.task2_5_audit import ARENA_DATA, LONG, ROOT, jsonl, read  # noqa: E402

DOCS = ROOT / "docs"
LABEL = {"jpeg_augment": "Wide-ResNet JPEG", "gpt_online": "GPT Online", "gpt_preprocessed": "GPT Preprocessed"}
SOURCES = {"optimal": "Optimal 标量", "arena_estimate": "Arena estimate 三元组", "ground_truth": "独立 ground truth 三元组"}


def table(headers, rows):
    return ("| " + " | ".join(headers) + " |\n| " + " | ".join("---" for _ in headers) + " |\n" +
            "\n".join("| " + " | ".join(str(x) for x in row) + " |" for row in rows))


def ci(stat, unit=1, digits=2):
    return f"{stat['mean']*unit:,.{digits}f} ± {(stat['ci95_high']-stat['mean'])*unit:,.{digits}f}"


def pct(value, digits=2):
    return f"{value:+.{digits}f}%"


def edt(text):
    return datetime.fromisoformat(text).astimezone(timezone(-timedelta(hours=5))).strftime("%Y-%m-%d %H:%M:%S UTC−05")


def ranged(values, digits=2):
    v = [x for x in values if x is not None]
    return f"{min(v):,.{digits}f}–{max(v):,.{digits}f}" if v else "—"


def plot_memory(raw, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6), sharex=True, sharey=True, layout="constrained")
    colors = ("#166675", "#995118", "#73559a")
    fig.suptitle("Loader memory change over the 60 s measurement window", fontsize=16, fontweight="bold")
    for vp, cores in enumerate((4, 8)):
        for hp, (name, title) in enumerate(LABEL.items()):
            ax = axes[vp, hp]
            wanted = [r for r in raw if r["scenario"] == name and r["cpu_cores"] == cores]
            ax.set_title(f"{title}  |  {cores} cores, {wanted[0]['num_workers']} workers", fontsize=10)
            ax.grid(axis="y", color="#dae0e5", linewidth=.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.axhline(0, alpha=.55, color="#42454a", linewidth=.7)
            for row in sorted(wanted, key=lambda r: r["replicate"]):
                for field, style in (("process_tree_rss_mb", "-"), ("private_commit_mb", "--")):
                    pairs = [(s["seconds_since_start"], s[field]) for s in row["memory_samples"] if s[field] is not None]
                    if pairs:
                        t, y = zip(*pairs)
                        ax.plot(t, [value - y[0] for value in y], color=colors[row["replicate"] - 1],
                                linestyle=style, linewidth=1.2, alpha=.9)
    fig.supylabel("Change from first measurement sample (MB)", fontsize=10)
    axes[1, 1].set_xlabel("Time since measurement start (s)", fontsize=10)
    handles = [Line2D([], [], color=col, linewidth=2, label=f"Replicate {i}") for i, col in enumerate(colors, 1)]
    handles += [Line2D([], [], color="#333333", label="RSS sum"),
                Line2D([], [], color="#333333", linestyle="--", label="Private commit")]
    fig.legend(handles=handles, ncols=5, loc="outside lower center", frameon=False, fontsize=9)
    fig.savefig(output, dpi=165, facecolor="white")
    plt.close(fig)


def measure_summary(comp, raw):
    config_rows, costs, host_rows = [], [], []
    n_close = 0
    cost_cv_values, cost_changes, memory_growth, private_growth = [], [], [], []
    details = {r["run_id"]: r for r in comp["trial_diagnostics"]}
    all_t = comp["trial_diagnostics"]
    for c in sorted(comp["configurations"], key=lambda r: (list(LABEL).index(r["scenario"]), r["cpu_cores"])):
        short_pair = " / ".join(str(i) for i in (c["cpu_cores"], c["num_workers"]))
        image = c["scenario"] == "jpeg_augment"
        key = "samples_per_second" if image else "tokens_per_second"
        unit = 1 if image else 1e-6
        metrics = c["comparison"]
        speed = metrics[key]
        n_close += abs(speed["change_pct"]) <= 10
        config_rows.append((LABEL[c["scenario"]], short_pair, "图像/s" if image else "百万 token/s",
                            ci(speed["short"], unit), ci(speed["long"], unit), pct(speed["change_pct"]),
                            f"{speed['long_cv_pct']:.2f}%"))
        cost = metrics["cpu_seconds_per_sample"]
        cost_cv_values.append(cost["long_cv_pct"])
        cost_changes.append(cost["change_pct"])
        token = metrics["cpu_seconds_per_token"]
        utilization = metrics["cpu_utilization_pct"]
        costs.append((LABEL[c["scenario"]], short_pair, ci(cost["short"], 1e6, 2), ci(cost["long"], 1e6, 2),
                      pct(cost["change_pct"]), f"{cost['long_cv_pct']:.2f}%",
                      ci(token["long"], 1e6, 3) if not image else "—",
                      f"{utilization['short']['mean']:.1f} → {utilization['long']['mean']:.1f}"))
        diag = [details[rid] for rid in c["long_run_ids"]]
        rss = [d["memory"]["process_tree_rss_mb"]["last_minus_first_mb"] for d in diag]
        commit = [d["memory"].get("private_commit_mb", {}).get("last_minus_first_mb") for d in diag]
        slopes = [d["memory"]["process_tree_rss_mb"]["slope_mb_per_min"] for d in diag]
        commit_slopes = [d["memory"].get("private_commit_mb", {}).get("slope_mb_per_min") for d in diag]
        name = f"{LABEL[c['scenario']]}（{short_pair}）"
        if min(rss) > 1 and min(slopes) > 1:
            memory_growth.append(name)
        if all(v is not None and v > 1 for v in commit + commit_slopes):
            private_growth.append(name)
        host_rows.append((LABEL[c["scenario"]], short_pair, ranged(rss, 2), ranged(commit, 2), ranged(slopes, 2),
                          ranged(commit_slopes, 2), ranged([d["corpus_equivalent_passes"] for d in diag], 1),
                          f"{metrics['host_other_cpu_cores_avg']['short']['mean']:.2f} → {metrics['host_other_cpu_cores_avg']['long']['mean']:.2f}"))
    host = comp["host"]
    low = [d["frequency_mhz"]["min"] for d in all_t if d["frequency_mhz"]]
    high = [d["frequency_mhz"]["max"] for d in all_t if d["frequency_mhz"]]
    ac = sorted({q for d in all_t for q in d["ac_line"]})
    limits = sorted({q for d in all_t for q in d["reported_mhz_limits"]})
    thermal_n = sum(d["system_telemetry_samples"] > 0 for d in all_t)
    temp = [d[f"thermal_zone_kelvin_{side}"] - 273.15 for d in all_t for side in ("min", "max")
            if d[f"thermal_zone_kelvin_{side}"] is not None]
    pass_min = ranged([d["thermal_zone_passive_limit_min"] for d in all_t], 0)
    perf_min = ranged([d["processor_limit_percent_min"] for d in all_t], 0)
    throttle = sorted({q for d in all_t for q in d["thermal_zone_throttle_reason_codes"]})
    flags = sorted({q for d in all_t for q in d["processor_limit_flag_codes"]})
    long_max = max(max(c["comparison"]["wall_time_seconds"]["long"]["max"] for c in comp["configurations"]), 60)
    available_min = min(c["comparison"]["min_host_available_mb"]["long"]["min"] for c in comp["configurations"])
    rss_finding = "、".join(memory_growth) if memory_growth else "无"
    private_finding = "、".join(private_growth) if private_growth else "无"
    jpeg4 = sorted((r for r in raw if r["scenario"] == "jpeg_augment" and r["cpu_cores"] == 4),
                   key=lambda r: r["samples_per_second"])
    slow = jpeg4[0]
    return f"""# Task 2.5 CPU Benchmark 长窗口验证

**实测覆盖 6/6 组、{comp['long_runs']}/18 次，失败尝试 {comp['failed_attempts']} 次。** {edt(comp['first_utc'])} 至 {edt(comp['last_utc'])}。每次预热至少 30 s，正式测量至少 60 s，最长正式墙时 {long_max:.2f} s。每个配置按块打乱顺序测三轮。两种 CPU affinity 分别为 `[0,2,4,6]` 和 `[0,2,4,6,8,10,12,14]`。主进程和每个 Worker 都回读验证。GPU 未参与测量。

## 与 Task 2 短窗对照

保留 Task 2 相同数据、版本、管线路径、短窗对应配置和固定增强种子。JPEG 为 batch 64，GPT 为每批 8×512 token，prefetch 均为 2。以下均值和 95% Student-t 置信区间半宽来自短窗五次和长窗三次，CV 是三次长窗的样本标准差除以均值。长短窗在不同时间执行，差异同时包含运行条件和窗口效应。将均值相差不超过 10% 作为描述性接近标准。本批有 **{n_close}/6** 组达到该标准。该标准不构成等效检验。

{table(("场景", "物理核/Worker", "单位", "短窗均值 ± CI 半宽", "长窗均值 ± CI 半宽", "长窗变化", "长窗 CV"), config_rows)}

{table(("场景", "核/Worker", "短窗 CPU µs/样本", "长窗 CPU µs/样本", "成本变化", "长窗成本 CV", "长窗 CPU µs/token", "CPU 利用率 % 短→长"), costs)}

六组长窗每样本 CPU 成本的 CV 为 {ranged(cost_cv_values)}%，成本均值相对短窗变化为 {pct(min(cost_changes))} 到 {pct(max(cost_changes))}。GPT 的 sample 是 512-token 序列。CPU 时间为主进程与全体 Worker 的 user+system 边界差值之和。利用率按已绑定逻辑处理器计，两个配置的各物理核均只用一个逻辑处理器。此表未统计单次测量内按时间分段的吞吐率，无法判断某次重复中间瞬时降速。CPU 成本、输出量、事件和内存采样见原始 JSONL。

## 内存、循环和后台负载

下表在每次完成 30 s 预热之后计算，给出三次重复所见的最小到最大值。RSS 和私有提交量的差为最后 10 s 采样均值减去最初 10 s 均值。斜率用全正式窗口样本作描述性线性拟合，单位 MB/min。后台核当量为 Short→Long 均值。这是全机扣除测量进程树后的忙时估计，无法知道后台任务是否争用同一批核心。

{table(("场景", "核/Worker", "RSS 和末–初 MB", "私有提交末–初 MB", "RSS 斜率 MB/min",
         "私有提交斜率 MB/min", "语料等效遍数", "后台核当量 短→长"), host_rows)}

![三次重复的 RSS 和与私有提交量相对首个样本的变化](../data/cpu_benchmark/long_window/memory_trace.png)

用一个描述性筛查判断各重复是否一致增长。要求三次重复的末–初差都大于 1 MB，且拟合斜率都大于 1 MB/min。达到该条件的 RSS 和配置为 **{rss_finding}**，私有提交配置为 **{private_finding}**。短时正斜率可能来自工作集、分配器或 OS 页驻留变化，不能把 60 s 内的结果外推为内存泄漏或长期稳定。

正式测量期间全机可用内存采样最低约 {available_min:,.0f} MB，无法用它检验硬缺页。图像循环按 9,469 JPEG，GPT 循环按 280,744 个有效 ID（含 EOT），等效遍数由产出计数除以语料大小。反复访问相同语料、预热和 OS 文件缓存共同影响文件路径。本试验没有清缓存或强制发生物理磁盘读取。

4 核、2 Worker JPEG 的最慢重复为 {slow['samples_per_second']:.1f} 图像/s，另外两次为 {ranged([r['samples_per_second'] for r in jpeg4[1:]], 1)} 图像/s。最慢一次的进程树 CPU 利用率为 {slow['cpu_utilization_pct']:.1f}%，另两次为 {ranged([r['cpu_utilization_pct'] for r in jpeg4[1:]], 1)}%。同期全机后台分别为 {slow['host_other_cpu_cores_avg']:.2f} 和 {ranged([r['host_other_cpu_cores_avg'] for r in jpeg4[1:]])} 核当量。观测与后台干扰相容，但没有可将差异归因到背景进程、文件缓存或温度的对照。

## 电源、频率和温控

- 主机 `{host['cpu_model']}`，Windows `{host['os']}`，{host['physical_cores']} 个物理核、{host['logical_threads']} 个逻辑处理器。电源方案为 Balanced，正式窗口电源接入采样为 `{', '.join(ac)}`。
- 正式窗口内按约 5 s 采集 [Windows CurrentMhz 和 MhzLimit](https://learn.microsoft.com/en-us/windows/win32/power/processor-power-information-str)。各 affinity 处理器的报告频率范围为 {ranged(low + high, 0)} MHz，频率上限报告值为 {', '.join(map(str, limits))} MHz。它们是系统报告的功耗/时钟状态，不能替代每核有效频率或连续硬件计数。
- CIM 只读旁路每约 30 s 采样，覆盖 {thermal_n}/18 个正式窗口，共记录 {comp['system_probe_samples']} 个系统快照（含预热或进程边界）。Windows ACPI 热区温度约 {ranged(temp, 1)} ℃，不是已识别的 CPU 封装传感器。热区 passive limit 观测为 {pass_min}%，热区 ThrottleReasons 原码 {throttle}。处理器 PerformanceLimit 观测为 {perf_min}%，flags 原码 {flags}。探测启动较晚，未覆盖早期所有试验。没有据此断定发生或排除短暂的 CPU 热降频。CIM 采样开销留在后台观测中。

## 复现和文件

原 Runner 的 `one` 入口仍执行数据处理、计时和统计。新脚本只创建六组对照计划、串行运行并保存旁路遥测。它验证 Task 2 原代码和原始数据哈希。沿用 [Task 2 数据准备、依赖和环境](task2_experiment_design.md)。

```powershell
$py = ".\\.venv-cpu-benchmark\\Scripts\\python.exe"
$newPlan = "data/cpu_benchmark/replay/task2_5_new/plan.json"
& $py -B tools/task2_5_long_window.py plan --plan $newPlan
& $py -B tools/task2_5_long_window.py run --plan $newPlan
# 可选，在另一个 PowerShell 会话、测量运行时读取 CIM 旁路
& .\\tools\\task2_5_thermal_probe.ps1 -RunLock "data/cpu_benchmark/replay/task2_5_new/.running" -OutputFile "data/cpu_benchmark/replay/task2_5_new/system_telemetry.jsonl"
```

从提交的固定计划和原始记录重建本次表和图，可在仓库根目录运行下列命令。`--arena` 指向固定的官方 Arena `87b09e9` 检出目录，`--artifact-zip` 可指定 [Zenodo 原包](https://zenodo.org/records/18870526) 以一并核对发布文件。

```powershell
& $py -B tools/task2_5_audit.py --arena "../hetero-arena/repos/arena"
& $py -B tools/task2_5_reports.py
```

[固定计划](../data/cpu_benchmark/long_window/plan.json) · [实测原始 trial](../data/cpu_benchmark/long_window/trials.jsonl) · [事件日志](../data/cpu_benchmark/long_window/events.jsonl) · [亲和性 CPU 遥测](../data/cpu_benchmark/long_window/telemetry.jsonl) · [系统热区遥测](../data/cpu_benchmark/long_window/system_telemetry.jsonl) · [衍生比较与逐试验诊断](../data/cpu_benchmark/long_window/comparison.json)

Task 2 原始数据保持不变。此处的 `measured` 是数据管线观测，`derived` 是用观测做的描述统计。CPU/GPU 跨工作负载推算另外标为 `illustrative`。
"""


def demand_summary(rows, inv):
    def numeric(r, k):
        return float(r[k])

    long = [r for r in rows if r["cpu_profile_window"] == "long" and r["valid_numeric"] == "True"]
    # One row per GPU record for counts. Select more expensive of two measured CPU profiles for stress illustration.
    larger = max({r["cpu_profile_id"] for r in long},
                 key=lambda p: max(numeric(r, "cpu_seconds_per_sample") for r in long if r["cpu_profile_id"] == p))
    long_unique = [r for r in long if r["cpu_profile_id"] == larger]
    strongest = max(long_unique, key=lambda r: numeric(r, "required_core_equivalents"))
    strongest_optimal = max((r for r in long_unique if r["native_exact_optimal_hit"] == "True"),
                             key=lambda r: numeric(r, "required_core_equivalents"))
    highest_rows, GPU_max_rows, CPU_basis = [], [], []
    for source in SOURCES:
        records = [r for r in long_unique if r["source"] == source]
        top = max(records, key=lambda r: numeric(r, "throughput_gpu_samples_s"))
        stats = inv["record_counts"][source]
        highest_rows.append((SOURCES[source], stats["rows"], stats["finite_positive"], stats["within_300s"],
                             top["model_key"], top["device_key"], top["parallel_degrees"] or "—",
                             *(f"{numeric(top, k):.4f}" for k in ("throughput_gpu_samples_s", "required_core_equivalents",
                                                                  "job_cores_rho70", "job_cores_rho80", "job_cores_rho90"))))
        for gpu in sorted({r["gpu_type"] for r in records}):
            for count in sorted({int(r["num_gpus"]) for r in records if r["gpu_type"] == gpu}):
                items = [r for r in records if r["gpu_type"] == gpu and int(r["num_gpus"]) == count]
                top = max(items, key=lambda r: numeric(r, "throughput_gpu_samples_s"))
                GPU_max_rows.append((SOURCES[source], gpu.upper(), count, len(items), top["model_key"],
                                     f'{numeric(top, "throughput_gpu_samples_s"):.2f}', f'{numeric(top, "job_cores_rho80"):.4f}'))
    for cpu in sorted({(r["cpu_profile_id"], r["cpu_profile_window"]) for r in rows}):
        r = next(r for r in rows if (r["cpu_profile_id"], r["cpu_profile_window"]) == cpu)
        CPU_basis.append((r["cpu_profile_affinity_cores"], r["cpu_profile_num_workers"], r["cpu_profile_window"],
                          r["cpu_profile_repeats"], f'{numeric(r, "cpu_profile_samples_s"):.2f}',
                          f'{numeric(r, "cpu_seconds_per_sample")*1e3:.4f}'))
    hints = defaultdict(dict)
    for r in long_unique:
        if r["native_exact_optimal_hit"] == "True":
            key = (r["model_key"], r["gpu_type"], int(r["num_gpus"]))
            best = hints[key[:2]].get(key[2])
            if not best or numeric(r, "throughput_gpu_samples_s") > numeric(best, "throughput_gpu_samples_s"):
                hints[key[:2]][key[2]] = r
    slowdown = []
    for entries in hints.values():
        ordered = [entries[c] for c in sorted(entries)]
        for a, b in zip(ordered, ordered[1:]):
            gg_a, gg_b = (numeric(r, "throughput_gpu_samples_s") for r in (a, b))
            if gg_b < gg_a:
                slowdown.append((gg_a - gg_b, a, b))
    _, a, b = max(slowdown, key=lambda pair: pair[0]) if slowdown else (0, strongest_optimal, strongest_optimal)
    sensitivity = []
    for budget in (8, 24, 60):
        for rho in (70, 80, 90):
            row = strongest
            sensitivity.append((budget, f"{rho}%",
                                *(f'{float(row[f"node_pct_{kind}_rho{rho}_budget{budget}"]):.3f}%'
                                  for kind in ("uniform", "single_ingest"))))
    shortfalls = {r["record_id"] for r in long if r["illustrative_loader_throughput_shortfall"] == "True"}
    min_margin = min(float(r["feed_margin_vs_measured_loader"]) for r in long)
    min_trial_margin = min(float(r["feed_margin_vs_slowest_trial"]) for r in long)
    total_gpu = sum(v["rows"] for v in inv["record_counts"].values())
    total_valid = sum(v["finite_positive"] for v in inv["record_counts"].values())
    return f"""# Task 2.5 Arena Wide-ResNet CPU 需求审计

**当前实测代理管线能供给所有对照 GPU 吞吐。** 这项比较的证据级别是 `illustrative`。原 Arena 224×224 训练入口用合成批，Task 2/2.5 测了 96×96 真 JPEG，未测集群真实 CPU 数据需求。数据差异和缺失计划映射见[数据语义审计](task2_5_arena_workload_alignment.md)。

## 输入、单位和覆盖

[逐 GPU 记录 CPU 需求 CSV](../data/arena/cpu_demand_estimates.csv) 包含 {total_gpu:,} 个 GPU 记录，共 {len(rows):,} 行（每 GPU 记录 × 两个 CPU 配置 × 两种窗口）。有 {total_valid:,} 条不同的有限正值 GPU timing，按主库、estimate、ground truth 分开。非正、Inf 的条目保留状态，CPU 需求和吞吐留空。辅助结构不在表内填数。对于正且超过 300 s 的条目保留算术，并显示它未通过当前 Arena 时间筛选。附库的 300 s 标志只表示同一数值规则。Estimate 附库和独立 GPU profiling 记录不在原模拟器的主库命中集合内。主库 `native_exact_optimal_hit` 筛选精确键与时间阈值。该标志未覆盖缺失键回退和其他策略约束。

- **derived。** 每个 GPU timing 来自原文件，统一使用 `Thr_GPU = B_global / t_iter`，单位 samples/s，不用模拟器三位小数值作二次换算。Estimate timing 的来源为 `upstream_estimated`。Optimal/ground truth 的官方 timing 来源分别记录，未在本机重测。
- **measured。** CPU 时间成本 `s_CPU` 取同一管线和配置下 `cpu_seconds_per_sample` 的重复均值，来自整棵 loader 进程树，不包含模型训练。保留每组区间。表同时保存 Task 2 短窗值与 Task 2.5 长窗值。
- **illustrative。** `C_required = Thr_GPU × s_CPU` 是整个作业每秒需消耗的 CPU 秒数，即连续核心当量。按 `C_allocated = C_required / ρ` 分别计算 0.7、0.8、0.9 三种目标利用率的配额。没有取整，也不保证少于一核的份额在目标系统上能达到相同速率。如果 loader 仅能独占整核，仍需另外检查最小放置粒度和供给。
- **节点占比。** 以 `f_h` 表示节点的唯一输入供给份额。在无额外重复读取假设下，`C_allocated,h = f_h × C_allocated`。分别给等分于 N 节点（`f_h = 1/N`）和全部由一个输入节点供给（`f_h = 1`）的例算。每节点占可用预算的比例为 `100 × C_allocated,h / K_h`。8、24、60 只是参数例值。[`resources/sim_cluster_spec.json`](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/resources/sim_cluster_spec.json) 仅有 GPU 类别和节点数，真实试验采用的 CPU 型号见 [论文 §5.1](https://arxiv.org/html/2403.16125#S5.SS1)。README 的 Ray `--num-cpus 60` 是注册的资源量。实际节点占比和实际瓶颈列保留为空。

{table(("物理核", "Worker", "窗口", "重复数", "实测图像/s", "CPU ms/图像"), CPU_basis)}

## 实际量级

下表用两组长窗中单位样本 CPU 成本较高的一组。每种来源列出所见的最高 GPU throughput，完整 CSV 保留所有规模、batch、卡型、卡数、节点数和每节点卡数。来源之间没有等价计划 Join。

{table(("GPU 来源", "行数", "有限正值", "≤300 s", "最大行模型", "布局", "PP/DP/MP", "样本/s", "CPU 核当量",
         "ρ70% 核", "ρ80% 核", "ρ90% 核"), highest_rows)}

- 主库可直接命中的最大值为 **{numeric(strongest_optimal, 'throughput_gpu_samples_s'):.2f} samples/s**，理论 CPU 需求约 **{numeric(strongest_optimal, 'required_core_equivalents'):.3f} 核当量**。三来源中的最大值为 **{numeric(strongest, 'throughput_gpu_samples_s'):.2f} samples/s**，来自 `{strongest['model_key']} / {strongest['device_key']}` 的 {SOURCES[strongest['source']]}。即使在 70% 目标利用率下，该行也只给约 **{numeric(strongest, 'job_cores_rho70'):.3f} 核**的示意配额。
- 在全部数值有效行中，与两组 60 s CPU 管线均值对照的吞吐不足记录数为 **{len(shortfalls)}**。最低均值供给裕量为 **{min_margin:.2f} 倍**。按最慢实测重复计，最低裕量为 **{min_trial_margin:.2f} 倍**。这些裕量只代表已测 loader、指定 affinity 与暖缓存情景。
- 更高的 GPU 吞吐在同一 `s_CPU` 假设下线性提高 CPU 需求。卡型最高样本行同时受 batch、规模、并行度和拓扑覆盖影响。例如全表最高值落在 A10 的 16 卡 estimate，不能据此断言 A10 单卡或相同拓扑更快。
- 加卡可能提高吞吐，但有放置和计划效应。一个可查主库例子为 `{a['model_key']}` 的 {a['gpu_type'].upper()}，{a['num_gpus']} 卡 `{a['device_key']}` 的最高可用条目是 {numeric(a, 'throughput_gpu_samples_s'):.2f} 样本/s，{b['num_gpus']} 卡 `{b['device_key']}` 是 {numeric(b, 'throughput_gpu_samples_s'):.2f} 样本/s。这里没有控制节点数或 AP，因此只描述已观察到的组合。
- 实际瓶颈需要测量可用 loader CPU、真实输入速率、节点读份额、磁盘/网络和并发。单节点剩余配额低于上述阈值、I/O 或重预处理会改变结果，本审计没有数据证明它们发生。若所有 GPU 配置共享同一个 CPU 吞吐上限，取最小值只会保序或产生并列。必须有可验证的配置相关 CPU 上限，才可能发生排序翻转。

## 节点比例例算

最大 GPU throughput 行的节点占比，仍以成本较高的长窗 CPU profile 计算。例算只用于核查量级，实际客户机或模拟节点没有因此获得一条 CPU 配置。

{table(("假定节点预算/核当量", "目标利用率", "按 GPU 节点均摊", "单输入节点承担全部"), sensitivity)}

## 按来源、GPU 型号和卡数的上沿

以下每组保留一个最高吞吐的模型键（含规模和 batch），并列记录、其他 batch 和全部实验行见 CSV。`num_hosts × gpus_per_host` 是总卡数，布局字符串中的历史前缀原样保留。

{table(("来源", "GPU", "卡数", "有效行数", "组内峰值模型", "组内最高样本/s", "对应 ρ80% 核"), GPU_max_rows)}
"""


def main():
    c = read(LONG / "comparison.json")
    i = read(ARENA_DATA / "task2_5_gpu_inventory.json")
    with (ARENA_DATA / "cpu_demand_estimates.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    raw = list(jsonl(LONG / "trials.jsonl"))
    plot_memory(raw, LONG / "memory_trace.png")
    (DOCS / "task2_5_long_window_validation.md").write_text(measure_summary(c, raw), encoding="utf-8")
    (DOCS / "task2_5_cpu_demand_analysis.md").write_text(demand_summary(rows, i), encoding="utf-8")


if __name__ == "__main__":
    main()
