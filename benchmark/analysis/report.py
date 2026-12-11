"""Build the Chinese Task 2 results report from the validated measurements."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
CPUS = (1, 2, 4, 6, 8, 12, 16)
WORKERS = (0, 1, 2, 4, 8)
JPEG, ONLINE, PREPROC = "jpeg_augment", "gpt_online", "gpt_preprocessed"
LABELS = {JPEG: "Wide-ResNet", ONLINE: "GPT Online", PREPROC: "GPT Preprocessed"}


def interval(stat, factor=1, digits=0):
    if not stat:
        return "—"
    return f"{stat['mean']*factor:,.{digits}f} ± {(stat['ci95_high']-stat['mean'])*factor:,.{digits}f}"


def local_time(timestamp):
    if timestamp is None:
        return "—"
    dt = datetime.fromisoformat(timestamp).astimezone(timezone(timedelta(hours=-5)))
    return dt.strftime("%Y-%m-%d %H:%M:%S UTC−05")


def table(header, rows):
    return ("| " + " | ".join(header) + " |\n| " + " | ".join(["---"] * len(header)) + " |\n" +
            "\n".join("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows))


def report(summary, trials):
    cov = summary["coverage"]
    qualified = cov["eligible_configs"]
    complete = qualified == cov["planned_configs"] and cov["successful_runs"] == cov["planned_runs"]
    rows = {(r["scenario"], r["cpu_cores"], r["num_workers"], r["batch_size"], r["sequence_length"], r["prefetch_factor"]): r["stats"]
            for r in summary["configs"] if r["eligible"]}

    def get(scenario, cpu, workers, metric=None, *, seq=512, batch=None, pf=2):
        image = scenario == JPEG
        key = (scenario, cpu, workers, (64 if image else 8) if batch is None else batch,
               None if image else seq, pf if workers else None)
        if metric is None:
            metric = "samples_per_second" if image else "tokens_per_second"
        return rows.get(key, {}).get(metric)

    def means(scenario, cpu, workers, metric=None, **kw):
        row = get(scenario, cpu, workers, metric, **kw)
        return None if row is None else row["mean"]

    def describe(scenario, cpu, worker, metric=None, factor=1, digits=0, **kw):
        return interval(get(scenario, cpu, worker, metric, **kw), factor, digits)

    def scale_notes(scenario):
        vals = [means(scenario, c, 2) for c in CPUS[:5]]
        if any(v is None for v in vals):
            return "物理核数切片的合格实测不足。"
        gains = [100 * (vals[i + 1] / vals[i] - 1) for i in range(len(vals) - 1)]
        marginal = [(vals[i + 1] - vals[i]) / (CPUS[i + 1] - CPUS[i]) for i in range(len(vals) - 1)]
        best = max(range(4), key=marginal.__getitem__)
        low = min(range(4), key=marginal.__getitem__)
        p = 1 if scenario == JPEG else 1000
        unit = "图像/s" if scenario == JPEG else "千 token/s"
        return (f"1→8 核为 {vals[-1] / vals[0]:.2f} 倍。1→2、2→4、4→6、6→8 核的吞吐变化依次为 "
                f"{'、'.join(f'{g:+.1f}%' for g in gains)}。每新增一核的最大增量出现在 "
                f"{CPUS[best]}→{CPUS[best+1]} 核（{marginal[best]/p:+,.1f} {unit}），最小增量出现在 "
                f"{CPUS[low]}→{CPUS[low+1]} 核（{marginal[low]/p:+,.1f} {unit}）。")

    def worker_notes(scenario):
        descriptions = []
        for cpu in (1, 4, 8):
            candidates = [(w, means(scenario, cpu, w)) for w in WORKERS]
            viable = [(w, val) for w, val in candidates if val is not None]
            if len(viable) == len(WORKERS):
                w, val = max(viable, key=lambda item: item[1])
                delta = (val / viable[0][1] - 1) * 100
                endpoint = (viable[-1][1] / val - 1) * 100
                if cpu == 1 and w == 0:
                    descriptions.append(f"1 核时 0 Worker 均值最高，8 Worker 低 {abs(endpoint):.1f}%")
                elif w < 8:
                    descriptions.append(f"{cpu} 核时 {w} Worker 均值最高，比 0 Worker 高 {delta:.1f}%，"
                                        f"继续增加到 8 Worker 后下降 {abs(endpoint):.1f}%")
                else:
                    previous = viable[-2][1]
                    descriptions.append(f"{cpu} 核时 8 Worker 均值最高，比 4 Worker 高 {(val/previous-1)*100:.1f}%")
        return "。".join(descriptions) + "。" if descriptions else "当前尚无完整 Worker 切片。"

    coverage = table(("场景", "计划配置", "合格配置", "有效试验 / 计划"), [
        (LABELS[scn], cov["planned_runs_by_scenario"][scn] // cov["repeats_per_config"],
         cov["eligible_configs_by_scenario"].get(scn, 0),
         f"{cov['successful_runs_by_scenario'].get(scn, 0)} / {cov['planned_runs_by_scenario'][scn]}")
        for scn in (JPEG, ONLINE, PREPROC)])
    cpu = table(("affinity", "JPEG 图像/s", "Online 千 token/s", "Preprocessed 千 token/s"), [
        (f"{c} 物理核" if c < 12 else f"{c} 逻辑线程（SMT）", describe(JPEG, c, 2),
         describe(ONLINE, c, 2, factor=1e-3, digits=1), describe(PREPROC, c, 2, factor=1e-3, digits=1))
        for c in CPUS])
    worker = table(("场景", "物理核", "0 Worker", "1 Worker", "2 Worker", "4 Worker", "8 Worker"), [
        (LABELS[scn] + ("（图像/s）" if scn == JPEG else "（千 token/s）"), c,
         *(describe(scn, c, w, factor=1 if scn == JPEG else 1e-3) for w in WORKERS))
        for scn in (JPEG, ONLINE, PREPROC) for c in (1, 4, 8)])
    cost = table(("场景", "序列长度", "吞吐", "序列/s", "CPU µs / 样本", "CPU µs / token", "亲和性 CPU 利用率 %"), [
        (LABELS[scn], seq if scn != JPEG else "—",
         describe(scn, 4, 2, factor=1 if scn == JPEG else 1e-3, digits=1, seq=seq) +
         (" 图像/s" if scn == JPEG else " 千 token/s"),
         describe(scn, 4, 2, "sequences_per_second", seq=seq),
         describe(scn, 4, 2, "cpu_seconds_per_sample", 1e6, 2, seq=seq),
         describe(scn, 4, 2, "cpu_seconds_per_token", 1e6, 3, seq=seq),
         describe(scn, 4, 2, "cpu_utilization_pct", 1, 1, seq=seq))
        for scn, seq in ((JPEG, 512), (ONLINE, 512), (PREPROC, 512), (ONLINE, 1024), (PREPROC, 1024))])
    memory = table(("场景", "Workers", "PF2 峰值 RSS 和", "PF2 峰值私有提交", "PF4 峰值 RSS 和", "PF4 峰值私有提交"), [
        (LABELS[scn], w, describe(scn, 4, w, "peak_memory_mb", 1, 1),
         describe(scn, 4, w, "peak_private_commit_mb", 1, 1),
         describe(scn, 4, w, "peak_memory_mb", 1, 1, pf=4) if scn == JPEG and w else "—",
         describe(scn, 4, w, "peak_private_commit_mb", 1, 1, pf=4) if scn == JPEG and w else "—")
        for scn in (JPEG, ONLINE, PREPROC) for w in WORKERS])
    batches = table(("图像 batch", "PF2 图像/s", "PF4 图像/s", "PF2 峰值 RSS 和 MB", "PF4 峰值 RSS 和 MB"), [
        (b, describe(JPEG, 4, 2, batch=b), describe(JPEG, 4, 2, batch=b, pf=4),
         describe(JPEG, 4, 2, "peak_memory_mb", 1, 1, batch=b),
         describe(JPEG, 4, 2, "peak_memory_mb", 1, 1, batch=b, pf=4)) for b in (32, 64, 128)])
    memory_notes = []
    for scn in (JPEG, ONLINE, PREPROC):
        for metric, label in (("peak_memory_mb", "RSS 和"), ("peak_private_commit_mb", "私有提交量")):
            a, b = (means(scn, 4, w, metric) for w in (0, 8))
            if a is not None and b is not None:
                memory_notes.append(f"{LABELS[scn]} 的{label}由 {a:,.1f} 增至 {b:,.1f} MB")
    mem_change = "。".join(memory_notes) + "。" if memory_notes else "当前没有完整的零到八 Worker 配对。"
    def compare_memory(metric):
        a, b = (means(JPEG, 4, 8, metric, pf=p) for p in (2, 4))
        return f"{a:,.1f}→{b:,.1f} MB" if a is not None and b is not None else "缺测"

    smt = []
    for scn in (JPEG, ONLINE, PREPROC):
        a, b, c = (means(scn, slots, 8) for slots in (8, 12, 16))
        if a and b and c:
            smt.append(f"{LABELS[scn]} {100*(b/a-1):+.1f}% / {100*(c/a-1):+.1f}%")
    ratio = []
    for seq in (512, 1024):
        a, b = (means(s, 4, 2, seq=seq) for s in (ONLINE, PREPROC))
        x, y = (means(s, 4, 2, "cpu_seconds_per_token", seq=seq) for s in (ONLINE, PREPROC))
        if a and b and x and y:
            ratio.append(f"{seq:,} token 序列下，Preprocessed 的均值吞吐为 Online 的 {b/a:.2f} 倍，"
                         f"Online 每 token 的 CPU 成本为 Preprocessed 的 {x/y:.2f} 倍。")
    quality = []
    for scn in (JPEG, ONLINE, PREPROC):
        sub = [r for r in trials if r["scenario"] == scn]
        if not sub:
            continue
        out_field = "processed_samples" if scn == JPEG else "processed_tokens"
        counts = [int(r[out_field]) for r in sub]
        wall = [float(r["wall_time_seconds"]) for r in sub]
        other = [float(r["host_other_cpu_cores_avg"]) for r in sub]
        available = [float(r["min_host_available_mb"]) for r in sub]
        quality.append((LABELS[scn], len(sub), f"{min(counts):,} / {median(counts):,.0f} / {max(counts):,}",
                        f"{min(wall):.2f} / {median(wall):.2f} / {max(wall):.2f}",
                        f"{median(other):.2f} / {max(other):.2f}", f"{min(available):,.0f}"))
    quality_table = table(("场景", "有效次数", "输出数 最小/中位/最大", "正式墙时 s 最小/中位/最大",
                           "后台核当量 中位/最大", "主机可用内存最低 MB"), quality)

    representative_stages = []
    for scn in (JPEG, ONLINE, PREPROC):
        cfg = next((r for r in summary["configs"] if r["eligible"] and r["scenario"] == scn and
                    r["cpu_cores"] == 4 and r["num_workers"] == 2 and r["prefetch_factor"] == 2 and
                    r["batch_size"] == (64 if scn == JPEG else 8) and r["sequence_length"] == (None if scn == JPEG else 512)), None)
        if cfg:
            st = cfg["stage_wall_s_per_sample"]
            main = sorted(st.items(), key=lambda pair: pair[1]["mean"], reverse=True)[:3]
            representative_stages.append((LABELS[scn], ", ".join(f"`{key}` {interval(value, 1e6, 1)}" for key, value in main)))
    stage = table(("场景", "记录到的前三段 µs / 样本"), representative_stages)

    return f"""# Task 2 CPU-only 数据管线实测报告

[实验设计与复现](task2_experiment_design.md) · [数据字典](task2_data_dictionary.md)

**{'完整矩阵已测完' if complete else '完整矩阵尚未测完'}。** 已验证 **{cov['successful_runs']:,}/{cov['planned_runs']:,}** 次正式试验，**{qualified}/{cov['planned_configs']}** 个配置达到每组至少五次重复。执行日志记录 {cov['failed_attempts']} 次失败尝试。第一条与最后一条试验起始时间为 {local_time(cov['first_trial_utc'])} 和 {local_time(cov['last_trial_utc'])}。实施提交 `{summary['implementation_commit']}`。以下切片展示均值 ± 95% Student-t 置信区间半宽，图中保留控制变量相同的各组。缺测格保留为空。

{coverage}

## 1. CPU 核数与吞吐

固定 2 Worker、prefetch 2。图像 batch 64，GPT 每批 8×512 token。相同的配置下，固定 2 Worker 也限制了可以同时执行预处理的 Worker 数。12/16 是 SMT 额外测量。

{cpu}

- **Wide-ResNet。** {scale_notes(JPEG)}
- **GPT Online。** {scale_notes(ONLINE)}
- **GPT Preprocessed。** {scale_notes(PREPROC)}

这些增量是控制切片上的观测均值，区间交叠时小差异不宜解读成确定优劣。固定 8 Worker 时，12 和 16 逻辑线程相对 8 物理核的均值变化为 {'、'.join(smt) if smt else '当前缺测'}。SMT 收益取决于负载和之前使用的并行度。完整 Worker 曲线见 [图像](../results/cpu_benchmark/figures/jpeg_augment_cpu_scaling.png)、[GPT Online](../results/cpu_benchmark/figures/gpt_online_cpu_scaling.png)、[GPT Preprocessed](../results/cpu_benchmark/figures/gpt_preprocessed_cpu_scaling.png) 和 [CPU×Worker 热力图](../results/cpu_benchmark/figures/cpu_worker_heatmaps.png)。

## 2. Worker 数与 batch size

下表固定图像 batch 64 或 GPT 8×512。Worker 大于 0 时 prefetch 2。零 Worker 由主进程完成批构建并消费。

{worker}

- **Wide-ResNet。** {worker_notes(JPEG)}
- **GPT Online。** {worker_notes(ONLINE)}
- **GPT Preprocessed。** {worker_notes(PREPROC)}

这些均值最高的位置只描述表中设置，包含 IPC、预取与共享内存成本。单核和高 Worker 的组合共享同一 affinity，不能按 Worker 数解释为新增了 CPU 容量。所有均值和区间见 [Worker 吞吐图](../results/cpu_benchmark/figures/throughput_by_workers.png)。

固定 4 物理核和 2 Worker，比较 Wide-ResNet 图像 batch 和 prefetch。96×96×3 float32 输出尺寸固定。这个切片既显示吞吐变化，也显示批容量对内存的影响。

{batches}

[不同 batch size 的完整曲线](../results/cpu_benchmark/figures/wide_resnet_batch_size.png) 包含 4 核和 8 核的 0–8 Worker。

## 3. CPU 成本与 GPT 两种路径

这是固定 4 物理核、2 Worker、prefetch 2 的实测。CPU µs 是各参与进程的累计 CPU 时间，换算为 CPU-seconds/sample 或 CPU-seconds/token 需乘 10⁻⁶。图像的样本是一张图，GPT 的样本是一条满长序列，应在各自单位下使用。

{cost}

{''.join(ratio) if ratio else '当前还没有完整的 Online / Preprocessed 配对。'}Preprocessed 的测量从读取已分词 ID 开始，离线准备时间未计入。Online 会对实际读到的文本执行 GPT-2 BPE，并输出与 Preprocessed 相同的 token 序列。图像和 GPT 的一个样本分别代表一张图像和一条序列，两者在同一台主机测量，比较时应保留各自的样本含义。完整 [每样本 CPU 成本](../results/cpu_benchmark/figures/cpu_cost_per_sample.png) 和 [每 token CPU 成本](../results/cpu_benchmark/figures/gpt_cpu_cost_per_token.png) 包含多个 Worker、CPU 与序列长度。

各阶段的墙时也独立记录。相同 4 核、2 Worker 配置下的图像 batch 64 和 GPT 8×512 的前三个记录段如下。多 Worker 可以重叠执行，阶段总和不能代替端到端墙时，IPC 和批交付另体现在正式窗口。

{stage}

## 4. 主机内存

固定 4 核，图像 batch 64，GPT 8×512。单位 MB（10⁶ B）。零 Worker 的 prefetch 为空并放在 PF2 两列供比较。

{memory}

从 0 到 8 Worker、其余保持不变时，{mem_change}

对图像批次，PF4 使名义共享缓冲容量较 PF2 翻倍。固定 8 Worker 时，这两档的峰值 RSS 和为 {compare_memory('peak_memory_mb')}，峰值私有提交量为 {compare_memory('peak_private_commit_mb')}。进程树 RSS 对共享映射可能重复计数。Windows private commit 也包含可能未驻留的私有页。两者在 [内存图](../results/cpu_benchmark/figures/worker_memory.png) 分开报告，结束点 USS 和共享缓冲容量保留在数据中。0.25 s 采样可能漏掉短尖峰。

## 5. 实验质量和可迁移范围

{quality_table}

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
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed", type=Path, default=ROOT / "data/cpu_benchmark/processed")
    p.add_argument("--output", type=Path, default=ROOT / "docs/task2_benchmark_report.md")
    args = p.parse_args()
    summary = json.loads((args.processed / "summary.json").read_text(encoding="utf-8"))
    with (args.processed / "trial_metrics.csv").open(encoding="utf-8", newline="") as file:
        trials = list(csv.DictReader(file))
    args.output.write_text(report(summary, trials), encoding="utf-8")


if __name__ == "__main__":
    main()
