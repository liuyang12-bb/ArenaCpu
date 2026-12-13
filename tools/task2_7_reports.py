"""Render audit reports from completed Task 2.7 measurements and validation files."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.task2_7_validate import OUT, BASE, read

DOC = ROOT/"docs"
JPEG = ROOT/"data/cpu_benchmark/224x224"


def md(names, rows):
    return "\n".join(("| " + " | ".join(names) + " |", "| " + " | ".join("---" for _ in names) + " |",
                      *("| " + " | ".join(str(x) for x in row) + " |" for row in rows)))


def pct(x):
    return "缺失" if x is None else f"{100*x:.4f}%"


def num(x, d=3):
    return "缺失" if x is None else f"{x:,.{d}f}"


def average(config, key):
    stat = config["stats"][key]
    return None if stat is None else stat["mean"]


def save(name, content):
    (DOC/f"task2_7_{name}.md").write_text(content.strip()+"\n",encoding="utf-8")


def jpeg():
    data = read(JPEG/"raw/dataset.json")
    plan = read(JPEG/"raw/plan.json")
    summary = read(JPEG/"processed/warm_summary.json")
    cold = read(JPEG/"raw/cold_cache_probe.json")
    cs = {r["config_id"]:r for r in summary["configs"]}
    points = sorted(cs.values(),key=lambda r:(r["batch"],r["prefetch"],r["cores"],r["workers"]))
    records,stages = [],[]
    for r in points:
        s = r["stats"]
        t = s["images_per_second"]
        records.append((*[r[k] for k in ("cores","workers","batch","prefetch")],
                        f"{num(t['mean'],1)} ± {num(t['ci95_high']-t['mean'],1)}",
                        num(s["cpu_seconds_per_image"]["mean"],6), num(s["cpu_utilization_pct"]["mean"],1),
                        num(average(r,"peak_memory_mb"),1), num(average(r,"peak_private_commit_mb"),1),
                        num(average(r,"end_tree_uss_mb"),1)))
        st = r["stage_seconds_per_image"]
        stages.append((r["config_id"],*(num(1000*st[k]["mean"]) for k in
                       ("file_read","jpeg_decode","resize","random_crop","normalize_and_to_float32","batch_assembly_write"))))
    old = read(ROOT/"data/cpu_benchmark/long_window/comparison.json")["configurations"]
    compared = []
    for c,w in ((4,2),(8,4)):
        selected = next(r for r in old if r["scenario"]=="jpeg_augment" and r["cpu_cores"]==c and r["num_workers"]==w)
        p = selected["comparison"]["cpu_seconds_per_sample"]["long"]["mean"]
        q = cs[f"c{c}-w{w}-b256-pf2"]["stats"]["cpu_seconds_per_image"]["mean"]
        compared.append((c,w,num(p*1000),num(q*1000),num(q/p,2)))
    tp = lambda r: cs[r]["stats"]["images_per_second"]["mean"]
    main = "c8-w8-b256-pf2"
    scaled = tp(main)/tp("c1-w1-b256-pf2")
    worker_change = tp(main)/tp("c8-w4-b256-pf2")
    core_change = tp("c4-w2-b256-pf2")/tp("c2-w2-b256-pf2")
    queue_change = tp("c8-w8-b256-pf4")/tp(main)-1
    batch_change = tp("c8-w8-b512-pf2")/tp(main)-1
    load_range = [average(r,"host_other_cpu_cores_avg") for r in points]
    memory_range = [average(r,"min_host_available_mb") for r in points]
    headroom = average(cs[main],"cpu_utilization_pct")
    costs = [average(r,"cpu_seconds_per_image") for r in points]
    save("224x224_benchmark",f"""
# Task 2.7 独立 224×224 JPEG 实测

**完成 {summary['trials']} 次正式测量。** 七组各五次，每次预热 30 秒、测量 60 秒并排空已投递的批次。五个重复块各自随机排序。CPU 时间覆盖主进程和所有 Worker，逐进程回读 affinity。主机为 {plan['host']['cpu_model']}，{plan['host']['os']}。正式测量与原版 Crius 后台运行可能重叠，另存全机其余 CPU 忙时作比较。

## 数据、尺寸和处理

使用 [fast.ai 原尺寸 Imagenette v2](https://github.com/fastai/imagenette) 的真实 JPEG。归档 {data['archive_bytes']:,} 字节，SHA-256 为 **{data['sha256']}**，与[独立发布元数据](https://huggingface.co/datasets/frgfm/imagenette/raw/main/dataset_infos.json)一致。训练集 {data['count']['train']:,} 张，验证集 {data['count']['val']:,} 张，测量只读训练集。训练 JPEG 共 {data['train_total_bytes']:,} 字节，解压前 D 盘可用约 {data['disk_free_before_extract']/1e9:.1f} GB。与 160 版训练文件名集合一致为 {data['same_train_filenames_as_160']}。

{md(("训练文件统计","最小","P10","P50","P90","P99","最大"),[(k,*[num(v,0) for v in vs]) for k,vs in data['train_percentiles'].items()])}

每张图像从磁盘路径读取，Pillow RGB 解码，双线性缩放短边到 256，随机裁剪 224×224，随机水平翻转，归一化和转换为 NHWC float32。{data['train_min_edge_under_256']} 张原图短边低于 256，采用同一 resize 规则。每批为 256 或 512 张，PF 是全局共享队列中正在处理的批数，Worker 写不重叠的 32 图块。标记为 **224×224 representative JPEG pipeline**。Arena 官方批为同形状的合成 NHWC 输入，未公开实际 JPEG 变换定义。

## Warm-cache · measured

先预读训练集，每次用固定随机次序和 30 秒预热访问同一批图像。Windows 管理文件缓存，过程保留真实文件读取；未验证每张图全程驻留。吞吐为均值 ± 95% Student-t 区间半宽。RSS 为进程树和，可能重复计入共享页。

{md(("物理核","Worker","Batch","PF","图像/s","CPU 秒/图像","CPU 利用率 %","RSS 和峰值 MB","私有提交峰值 MB","结束 USS MB"),records)}

各配置平均每张耗费 **{1000*min(costs):.2f}–{1000*max(costs):.2f} CPU 毫秒**。1 核 1 Worker 到 8 核 8 Worker 的吞吐变化为 **{scaled:.2f} 倍**，同时改变了两个因素。固定 2 Worker，2 到 4 核的变化为 **{core_change:.2f} 倍**，可用于识别 Worker 数对扩展的限制。固定 8 核，从 4 到 8 Worker 的变化为 **{worker_change:.2f} 倍**，对应的进程树 CPU 利用率和内存见表。主配置 8 核 8 Worker 平均利用 {headroom:.1f}% 的设定物理核。PF2 到 PF4 的吞吐变化为 **{100*queue_change:+.1f}%**，batch 256 到 512 为 **{100*batch_change:+.1f}%**。这些是样本均值的变化，是否有稳定收益还要看各组区间与系统负载。

各配置测量期间，其他进程的全机 CPU 忙时均值为 {min(load_range):.1f}–{max(load_range):.1f} 逻辑核当量，平均最低可用内存为 {min(memory_range):.0f}–{max(memory_range):.0f} MB。结果代表该 Windows 主机和该并发条件。RSS 为进程树求和，PF 增大时共享页重复计入可能显著。内存变化优先同时读取私有提交与 USS。

节点模型使用 batch 256、PF2、4 核/2 Worker 的单位成本。吞吐曲线保留同批和预取设置下覆盖 1、2、4、8 核的实测配置。曲线中 Worker 数随可用核数变化，描述一组数据管线设置的吞吐，不能作为固定 Worker 数的核数因果效应。

{md(("配置","读取 ms/图像","解码","Resize","Crop","Normalize/转换","组批写入"),stages)}

阶段时间是 Worker 的每样本累计墙时，允许多进程重叠。CPU 秒数使用所有参与进程的边界差值。

## 同核同 Worker 与历史 96×96 成本比较

{md(("物理核","Worker","96 像素 CPU ms/图像","224 像素 CPU ms/图像","比值"),compared)}

源 JPEG、尺寸、输出布局、局部批量和预取队列组织同时改变。比值描述两条完整管线的差异。

## Cold-cache · 无可验证实测

Windows 备用缓存清理请求返回 **{cold['ntstatus']}**，当前进程无管理员令牌。清理前后系统 cache 指标为 {cold['before']['system_cache_bytes']/1e6:.1f} 和 {cold['after']['system_cache_bytes']/1e6:.1f} MB，未取得逐文件驱逐证据。冷缓存吞吐、CPU 成本和冷热差异保留缺失。未进行替代 cache-pressure 实验。[Microsoft RAMMap](https://learn.microsoft.com/en-us/sysinternals/downloads/rammap) 可用于后续授权环境的文件页检查。

[数据集文件清单](../data/cpu_benchmark/224x224/raw/jpeg_inventory.csv) · [计划](../data/cpu_benchmark/224x224/raw/plan.json) · [原始测量](../data/cpu_benchmark/224x224/raw/warm_trials.jsonl) · [汇总](../data/cpu_benchmark/224x224/processed/warm_summary.csv) · [热测量图](../results/task2_7/figures/jpeg_warm.png) · [缓存探测](../data/cpu_benchmark/224x224/raw/cold_cache_probe.json)
""")


def baseline():
    d = read(OUT/"original_validation.json")
    r = read(BASE/"crius_2000_cpu/run.json")
    save("crius_2000_report",f"""
# Task 2.7 Arena/Crius 官方 Philly 2,000 轮

**完成 {d['rounds']:,}/2,000 轮。** 使用官方 Arena {r['commit']}、Philly trace、1,280 张虚拟 GPU、300 秒模拟周期。由 Windows PowerShell 在后台启动 Task 1 的启动器。沿用 CVXPY 预加载、原 Crius、--sched_with_opt 与 --enable_alpa，无 GPU 训练或 profiling。启动器仅增加了指定独立目录、PID 记录和观察模式入参，原版运行未启用观察器。

{md(("原版模拟器指标","数值"),[("已完成作业",d["completed_jobs"]),
        ("平均和峰值集群吞吐，原模拟口径混合样本/s",
         f"{num(d['mean_cluster_throughput_samples_per_s'])} / {num(d['peak_cluster_throughput_samples_per_s'])}"),
        ("已完成作业平均 JCT，模拟秒",num(d["mean_completed_job_jct_s"])),
        ("平均队列时间，模拟秒",num(d["mean_queue_time_s"])),
        ("墙钟耗时，秒",num(d["wall_seconds"],1))])}

复用了 Task 1 验证函数，确认连续轮次、退出码、五类原生指标文件与 GPU 模块未加载。与历史 100 轮共有前缀的吞吐、完成事件、已完成作业 JCT 及排队逐元素一致。排除 100 轮模拟收尾时为未完成作业追加的队列计时。

[命令和输入哈希](../results/arena_baseline/crius_2000_cpu/run.json) · [原始输出](../results/arena_baseline/crius_2000_cpu) · [后台启动与监测](../results/task2_7/original_process) · [验证](../results/task2_7/original_validation.json)
""")


def comparisons():
    v = read(OUT/"instrumentation_validation.json")
    d = read(OUT/"ratio_sweep.json")
    rows = [r for r in d["data"] if r["rho"]==0.7]
    peak = max(rows,key=lambda q:q["max_demand_supply"])
    costs = [(m,c["pipeline"],c["input_unit"],num(c["cost"],9),c["units_per_gpu_sample"],c["level"])
             for m,c in d["cpu_profiles"].items()]
    types = sorted(d["node_catalog_counts"].items())
    job_models = sorted((m,n.get("valid_job_rounds",0),n.get("unmapped_job_rounds",0))
                        for m,n in d["job_models"].items())
    sources = sorted(d["gpu_query_job_round_sources"].items())
    evidence = "CPU 基准为 measured，节点需求与容量比较为 derived，BERT/MoE 成本为 proxy，输入份额及容量为 assumption。"
    save("instrumentation_validation", f"""
# Task 2.7 仪表化一致性验证

**{v['rounds']:,} 轮通过。** 无挂钩原版提供 NPY 和原生日志。只读参考观察器从 Job.resource_alloc 取得 GPU 放置独立摘要，详细观察器从 Node.gpu_to_job_table 取已提交的卡级所有者。稳定 node、gpu、job alias 用于比较。两种观察器均在原调度和指标保存后读取状态，详细观察器旁观原数据库查询返回值，不重复查询。

逐轮卡位、运行作业集合、完成事件、JCT 和 makespan 一致。无挂钩原版与两次观察运行的原生吞吐、JCT、排队时间、决策日志和每轮空闲 GPU 状态一致。原生落盘没有逐卡所有者历史，因此逐卡校验来自两个独立观察口径。

最后一次已完成作业跨度为 {num(v['completed_trace_makespan_s'])} 模拟秒，最长已完成作业 JCT 为 {num(v['max_completed_job_jct_s'])} 模拟秒。窗口结束时仍未完成的作业按截尾处理。原版与详细模式的调度累计平均墙时分别为 {num(v['original_final_mean_scheduling_overhead_s'],5)} 和 {num(v['observed_final_mean_scheduling_overhead_s'],5)} 秒。平均后置观察耗时 {num(v['mean_post_scheduler_observation_s'],5)} 秒/轮。原版与 JPEG 实测有时间重叠，两次观察运行互相并行。调度墙时差包含主机负载和执行时间变化，无法由这三次运行单独归因。

[逐轮校验](../results/task2_7/round_validation.csv) · [完整验证](../results/task2_7/instrumentation_validation.json) · [对齐曲线](../results/task2_7/figures/baseline_and_checks.png)
""")
    save("node_cpu_demand",f"""
# Task 2.7 节点级 CPU 需求

{evidence} 覆盖 2,000 轮全部 420 节点，即 840,000 节点·轮。核对卡数并保证每作业·节点·轮只出现一次。真实节点 CPU 容量和无法关联的 AP Plan 字段保留空值。

{md(("型号 / 节点卡数","节点数"),types)}

{md(("模型","数据路径","单位","CPU 秒/单位","每个 GPU 样本的有效单位","来源"),costs)}

Wide-ResNet 的单个样本为一张图。所有 Wide-ResNet 作业共用 224×224 JPEG warm-cache 成本，采用 batch 256、PF2 的实测配置。Arena 全局 batch 到真实局部输入批次的映射未知。BERT 和 MoE 的合成批有 1,024 个位置，attention mask 全 1，因此用合成有效位置换算 token/s 后，使用 Task 2 GPT Preprocessed 成本代理。选择短窗测量的 1,024 长度采样点，与官方负载保持序列长度一致。Task 2.5 的长窗只有 512 长度，且观测到时窗和共置负载会影响吞吐。真实语料填充率和在线预处理成本缺失。[官方模型配置](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/jax/configs.py#L68-L201) · [合成批代码](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/preprocess.py#L123-L144)

**A 各节点独立读取**和 **B 节点内共享**均设参与节点等份供给，每个场景只计唯一的输入工作。同等读份额与单位成本意味着核心当量相同，本次没有为未知 Worker 或 Rank 复制引入额外 CPU 工作。**C 集中输入**将全部输入交给每作业所有参与节点中排序首位的节点，其他节点的输入份额为零。没有证据能把 GPU 数量转换为读取 Rank。网络传输及 Trainer CPU 不在模型内。

节点相加的是输入率乘以单位 CPU 成本。CPU 需求的单位为核当量，再除以 0.7、0.8 或 0.9，得到对应配额。GPU 侧使用 Arena 对已放置作业的原始 optimal 查询结果，即换卡开销折减前的训练稳态速率。它包括官方精确命中和原查询回退，表中分别标记。

{md(("作业模型","有需求映射的作业·轮","缺失映射的作业·轮"),job_models)}

{md(("官方 GPU 查询类别","作业·轮"),sources)}

[节点 CSV（gzip）](../data/arena/node_round_cpu_demand.csv.gz) · [作业节点 CSV（gzip）](../data/arena/job_node_cpu_demand.csv.gz) · [作业成本映射](../data/arena/job_cpu_cost_mapping.csv) · [需求与拓扑图](../results/task2_7/figures/demand_distributions.png)
""")
    table = [(r["scenario"],r["cpu_per_gpu"],r["active_node_rounds"],r["overloaded"],pct(r["ratio_active"]),
              pct(r["ratio_all"]),pct(r["affected_job_ratio"]),pct(r["affected_job_round_ratio"]),num(r["max_demand_supply"],5),
              pct(r["linear_mean_slowdown"]),r.get("curve_valid",0),r.get("curve_extrapolation_missing",0),
              pct(r["curve_mean_slowdown_valid_only"])) for r in rows]
    at_one = [(r["scenario"],r["hot_rounds"],r["unique_hot_nodes"],r["affected_jobs"],r["unique_valid_jobs"],
               r["incomplete_active_node_rounds"],num(r["mean_severity_when_overloaded"],5),
               r.get("extrapolation_below",0),r.get("extrapolation_above",0),
               r.get("extrapolation_above_and_below",0)) for r in rows if r["cpu_per_gpu"]==1]
    overlap = [(r["scenario"],r["cpu_per_gpu"],r["affected_job_rounds"],r.get("affected_curve_valid",0),
                r.get("affected_curve_nonzero",0),pct(r["affected_curve_mean_slowdown_valid_only"]))
               for r in rows if r["affected_job_rounds"]]
    save("cpu_ratio_sweep",f"""
# Task 2.7 每 GPU CPU 核数扫描

{evidence} 取本节点 GPU 总数乘以 K 得到节点容量。下表用主要判据 ρ=0.7，JSON 中另有 ρ=0.8、0.9 以及 GPU 型号、节点卡数和模型族分组。

{md(("场景","核/GPU","活动节点·轮","超载数","活动分母","全节点分母","受影响作业","受影响作业·轮","最大需求/供给","线性均值损失","曲线有效","外推留空","曲线有效均值损失"),table)}

全表最大需求/供给为 **{num(peak['max_demand_supply'],5)}**，对应 {peak['scenario']}，K={peak['cpu_per_gpu']}。某作业只要有一轮落在超载节点就计入唯一受影响作业。线性模型按节点作业配额的比例公平分享供给。实测曲线模型只在 1 到 8 核的区间内插值；当某个非零输入份额的分配落在区间外时，整条作业·轮的曲线损失留空。多节点作业由最慢节点的等效供给率限制。两个模型分别报告。

{md(("K=1 场景","出现超载的轮","超载节点数","受影响作业","有效作业","需求有缺失的活动节点·轮","超载时平均严重度","低于 1 核","超过 8 核","同时存在两端"),at_one)}

活动节点根据 GPU 作业占用识别。只要节点还有缺失的作业成本或输入率，其已知 CPU 需求就是下界。缺失映射的作业·轮没有用于 slowdown 曲线统计。

区间内的曲线损失同时取决于实测 Worker 配置，可以在节点没有超载时出现。下表单独保留节点超载与有区间内曲线证据的交集，供决策时核对。

{md(("场景","核/GPU","受影响作业·轮","曲线有效","曲线有损失","有效样本平均曲线损失"),overlap) if overlap else "本扫描没有受超载影响的作业·轮。"}

[完整扫表](../results/task2_7/ratio_sweep.json) · [扫描图](../results/task2_7/figures/ratio_sweep.png) · [严重程度热力图](../results/task2_7/figures/severity_heatmap.png) · [损失分布与覆盖](../results/task2_7/figures/slowdown.png)
""")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("jpeg","baseline","all"))
    a=p.parse_args()
    if a.stage in ("jpeg","all"):
        jpeg()
    if a.stage in ("baseline","all"):
        baseline()
    if a.stage=="all":
        comparisons()
