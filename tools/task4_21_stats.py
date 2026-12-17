"""Paired Task 4.21A/B comparisons, coverage and queue decomposition.

Default: validate original ledgers and export the tables. --check: read only
the portable jobs, source signatures and derived tables. --check-raw: also
verify every source replay and independently reconstruct each job's GPU use.
All intervals resample the same eight source windows across paired arms.
"""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean, median

from task4_4_verify import ci, digest, draws, require, series
from task4_5_verify import gain, metrics, paired_counts
from task4_14_stats import render
from task4_21_stats_ledger import ARMS, DIRECT, FAMILIES, OUT, SEEDS, extract, ledger


METRICS = ("mean_jct","p95_jct","mean_queue","p95_queue","mean_initial_wait","mean_resume_wait","mean_run")
PARTS = ("mean_initial_wait","mean_resume_wait","mean_run")
SAMPLES = draws(len(SEEDS))


def bootstrap(parts):
    """Exact pooled nearest-rank P95 for every repeated-window sample."""
    dist = series([list(p.values()) for p in parts],SAMPLES)
    first = [sum(t[2] for t in w.values()) for w in parts]
    count = sum(map(len,parts))
    dist["mean_initial_wait"] = [sum(first[i] for i in sample)/count for sample in SAMPLES]
    dist["mean_resume_wait"] = [q-w for q,w in zip(dist["mean_queue"],dist["mean_initial_wait"],strict=True)]
    dist["mean_run"] = [t-q for t,q in zip(dist["mean_jct"],dist["mean_queue"],strict=True)]
    return dist


def compare(x,y):
    """x = Joint, y = control. Positive savings mean shorter times under Joint."""
    a,b = metrics(x),metrics(y)
    out = paired_counts(x,y)
    for k in METRICS:
        out["joint_"+k+"_s"],out["control_"+k+"_s"] = a[k],b[k]
        out[k+"_saved_s"] = b[k]-a[k]
        out[k+"_drop_pct"] = gain(a[k],b[k])
    require(abs(sum(out[k+"_saved_s"] for k in PARTS)-out["mean_jct_saved_s"])<1e-8,
            "Initial queue + resume queue + running time must equal JCT")
    return out


def summarize(key,parts,all_jobs,boot):
    arm = key["control"]
    pairs = [dict(**key,seed=s,**compare(a,b)) for s,a,b in
             zip(SEEDS,parts["Joint"],parts[arm],strict=True)]
    result = dict(**key,windows=len(SEEDS),**compare(all_jobs["Joint"],all_jobs[arm]))
    values = [r["mean_jct_drop_pct"] for r in pairs]
    result.update(wins=sum(x>0 for x in values),above20=sum(x>20 for x in values),
                  min_pct=min(values),max_pct=max(values),median_pct=median(values),
                  mean_window_pct=fmean(values),p95_worse=sum(r["p95_jct_saved_s"]<0 for r in pairs),
                  queue_worse_windows=sum(r["mean_queue_saved_s"]<0 for r in pairs))
    for who in ("joint","control"):
        result["avg_window_"+who+"_p95_jct_s"] = fmean(r[who+"_p95_jct_s"] for r in pairs)
    intervals = []
    for k in METRICS:
        x,y = boot["Joint"][k],boot[arm][k]
        savings = [b-a for a,b in zip(x,y,strict=True)]
        reductions = [gain(a,b) for a,b in zip(x,y,strict=True)]
        lo,hi = ci(reductions)
        low_s,high_s = ci(savings)
        values = [r[k+"_drop_pct"] for r in pairs if r[k+"_drop_pct"] is not None]
        result[k+"_ci025"],result[k+"_ci975"] = lo,hi
        intervals.append(dict(**key,metric=k,control_s=result["control_"+k+"_s"],joint_s=result["joint_"+k+"_s"],
                              saved_s=result[k+"_saved_s"],saved_ci025_s=low_s,saved_ci975_s=high_s,
                              drop_pct=result[k+"_drop_pct"],ci025=lo,ci975=hi,valid_windows=len(values),
                              min_window_pct=min(values,default=None),max_window_pct=max(values,default=None),
                              win_windows=sum(r[k+"_saved_s"]>0 for r in pairs),
                              zero_control_draws=reductions.count(None)))
    return result,pairs,intervals


def decomposition(key,result):
    total = result["mean_jct_saved_s"]
    row = dict(**key,mean_saved_s=total,queue_saved_s=result["mean_queue_saved_s"],
               execution_saved_s=result["mean_run_saved_s"])
    for part,k in zip(("initial","resume","running"),PARTS,strict=True):
        saved = result[k+"_saved_s"]
        row[part+"_saved_s"] = saved
        row[part+"_contribution_pp"] = 100*saved/result["control_mean_jct_s"]
    return row


def strata(key,reference,records,joint,other):
    """Decompose mean JCT savings by source duration, GPU count and mapped model."""
    bins = defaultdict(list)
    for s in SEEDS:
        for j in records[key["family"],key["group"],s,"S0"]:
            d = j["duration_s"]
            for axis,level in (("duration","0-300" if d<=300 else "301-3600" if d<=3600 else ">3600"),
                               ("gpu",str(j["requested_gpus"])),("model",j["model_key"])):
                bins[axis,level].append((s,j["job"]))
    totals = Counter()
    for (axis,level),items in sorted(bins.items()):
        x,y = ({k:b[k] for k in items} for b in (joint,other))
        data = compare(x,y)
        pp = 100*data["mean_jct_saved_s"]*len(items)/(len(joint)*reference["control_mean_jct_s"])
        totals[axis] += pp
        yield dict(**key,axis=axis,level=level,jobs=len(items),contribution_pp=pp,
                   **{k:data[k] for k in ("control_mean_jct_s","joint_mean_jct_s","mean_jct_drop_pct",
                                           "mean_queue_saved_s","mean_run_saved_s","mean_jct_saved_s")})
    require(all(abs(x-reference["mean_jct_drop_pct"])<1e-8 for x in totals.values()),"Stratum mismatch")


def group_effects(family,results,distributions):
    """Same control and same windows in B and D. Estimate D minus B in percentage points."""
    for arm in DIRECT:
        if arm=="Joint":
            continue
        for k in METRICS[:3]:
            b,d = (results[g,arm][k+"_drop_pct"] for g in ("B","D"))
            gains = []
            for g in ("B","D"):
                x,y = distributions[g]["Joint"][k],distributions[g][arm][k]
                gains.append([gain(a,c) for a,c in zip(x,y,strict=True)])
            delta = [None if x is None or y is None else y-x for x,y in zip(*gains,strict=True)]
            lo,hi = ci(delta)
            yield dict(family=family,control=arm,metric=k,B_drop_pct=b,D_drop_pct=d,
                       D_minus_B_pp=None if None in (b,d) else d-b,ci025_pp=lo,ci975_pp=hi)


def tables(source_bytes,job_bytes):
    blocks,waits,records,basic = ledger(source_bytes,job_bytes)
    out = defaultdict(list,basic)
    for f in FAMILIES:
        results,distributions = {},{}
        for g,arms in ARMS.items():
            panel = dict(family=f,group=g)
            for dispatch in (False,True):
                parts,pooled,boot = {},{},{}
                for arm in arms:
                    parts[arm] = [blocks[f,g,s,arm] for s in SEEDS]
                    if dispatch:
                        # Add the same front-end wait to JCT, total queue and
                        # first wait. The running and resume portions do not change.
                        parts[arm] = [{(s,j):tuple(v+waits[f,s][j] for v in t) for (s,j),t in w.items()}
                                      for w in parts[arm]]
                    pooled[arm] = {k:v for w in parts[arm] for k,v in w.items()}
                    boot[arm] = bootstrap(parts[arm])
                    if not dispatch:
                        group = [r for r in basic["runs.csv"] if (r["family"],r["group"],r["arm"])==(f,g,arm)]
                        gpu = sum(r["slot_gpu_rounds"] for r in group)
                        miss = sum(r["fallback_gpu_rounds"] for r in group)
                        out["coverage.csv"].append(dict(**panel,arm=arm,slot_gpu_rounds=gpu,
                            direct_gpu_rounds=gpu-miss,fallback_gpu_rounds=miss,fallback_gpu_pct=100*miss/gpu,
                            jobs_with_fallback=sum(j["fallback_gpu_rounds"]>0 for s in SEEDS for j in records[f,g,s,arm])))
                        out["arms.csv"].append(dict(**panel,arm=arm,jobs=len(pooled[arm]),windows=len(group),
                            resumed_jobs=sum(r["resumed_jobs"] for r in group),
                            **{k+"_s":v for k,v in metrics(pooled[arm]).items()}))
                if not dispatch:
                    distributions[g] = boot
                for arm in arms:
                    if arm=="Joint":
                        continue
                    key = dict(**panel,arm="Joint",control=arm)
                    result,pairs,intervals = summarize(key,parts,pooled,boot)
                    out["intervals.csv"].extend(dict(timing="submission" if dispatch else "bucket",**z)
                                                for z in intervals)
                    if dispatch:
                        old = results[g,arm]
                        require(all(abs(result[k+"_saved_s"]-old[k+"_saved_s"])<1e-8 for k in METRICS
                                    if k.startswith("mean_")), "Mean savings changed with common admission wait")
                        result["mean_admission_s"] = fmean(x for s in SEEDS for x in waits[f,s].values())
                        for k in METRICS[:3]:
                            result["original_"+k+"_drop_pct"] = old[k+"_drop_pct"]
                        out["dispatch.csv"].append(result)
                        out["dispatch_pairs.csv"].extend(pairs)
                        out["summary.csv"].append(dict(**key,
                            **{k:old[k] for k in ("control_mean_jct_s","joint_mean_jct_s","mean_jct_drop_pct",
                                                  "mean_jct_ci025","mean_jct_ci975","wins","above20","min_pct","max_pct",
                                                  "p95_jct_drop_pct","mean_queue_drop_pct")},
                            dispatch_mean_jct_drop_pct=result["mean_jct_drop_pct"]))
                    else:
                        results[g,arm] = result
                        out["comparisons.csv"].append(result)
                        out["pairs.csv"].extend(pairs)
                        out["decomposition.csv"].append(decomposition(key,result))
                        out["strata.csv"].extend(strata(key,result,records,pooled["Joint"],pooled[arm]))
        out["group_effects.csv"].extend(group_effects(f,results,distributions))
    data = {k:render(v) for k,v in out.items()}
    data["summary.md"] = brief(out["summary.csv"]).encode("utf8")
    return data


def brief(comparisons):
    lines = [
        "# Task 4.21  混合负载下的策略对照",
        "",
        "每组包含相同的 8 个 Philly 窗口，每窗 320 个作业。原始时钟保留提交间隔，"
        "归一化时钟调整间隔以接近 3 倍负载。两种时钟共用一批作业。"
        "模型、GPU 型号和主机响应由实验映射得到，以下数值均为模拟结果。",
        "",
        "降幅按（对照值 − Joint 值）÷ 对照值计算，正值表示 Joint 耗时更短。"
        "平均值与 P95 均合并 2,560 个作业计算。区间为 5,000 次配对窗口重采样的 95% 分位数区间。"
        "胜窗数按平均 JCT 严格下降统计。",
        "",
    ]
    for f,title in (("raw","原始提交间隔"),("norm","归一化提交间隔")):
        for g,policy in (("B","允许 Arena 回退查询"),("D","仅直接命中 GPU 性能表的布局")):
            lines.extend([
                f"## {title} · {g} 组（{policy}）", "",
                "| 对照策略 | 对照平均 JCT（秒） | Joint 平均 JCT（秒） | 平均 JCT 降幅 | 95% 区间 | 胜窗 | P95 JCT 降幅 | 平均排队降幅 | 含分箱等待的平均 JCT 降幅 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for r in comparisons:
                if (r["family"],r["group"]) != (f,g):
                    continue
                q = r["mean_queue_drop_pct"]
                queue = f"{q:.2f}%" if q is not None else "未定义"
                lines.append(f'| {r["control"]} | {r["control_mean_jct_s"]:.1f} | {r["joint_mean_jct_s"]:.1f} '
                             f'| {r["mean_jct_drop_pct"]:.2f}% | [{r["mean_jct_ci025"]:.2f}%, '
                             f'{r["mean_jct_ci975"]:.2f}%] | {r["wins"]}/8 | {r["p95_jct_drop_pct"]:.2f}% '
                             f'| {queue} | {r["dispatch_mean_jct_drop_pct"]:.2f}% |')
            lines.append("")
    lines.extend([
        "D 组限制 GPU 布局的基准速率来源，候选 AP 之间的性能比仍来自 Arena 估计。"
        "外部策略沿用 Task 4.14 的模拟适配版本。", "",
        "主口径从作业进入调度窗口开始计时。最后一列把提交至窗口闭合的等待加回每个作业，"
        "不改变调度轨迹。每次窗口长 300 秒。排队包括首次启动前等待和启动后再次等待。", "",
        "逐窗原值见 [runs.csv](runs.csv)，配对结果见 [pairs.csv](pairs.csv)，"
        "三项耗时分解见 [decomposition.csv](decomposition.csv)，"
        "GPU 回退率见 [coverage.csv](coverage.csv)。分母为零时降幅留空。"
        "如某次重采样对照值为零，百分比区间也留空。", "",
    ])
    return "\n".join(lines)


def payload(path):
    raw = path.read_bytes()
    return gzip.decompress(raw) if path.suffix==".gz" else raw


def run(check=False,check_raw=False):
    verify = check or check_raw
    if check:
        source,jobs = (payload(OUT/name) for name in ("sources.csv","jobs.csv.gz"))
    else:
        source,jobs = extract()
    artifacts = {"sources.csv":source,"jobs.csv.gz":jobs,**tables(source,jobs)}
    manifest = dict(stage="task4_21_stats",runs=160,jobs=51200,windows=list(SEEDS),paired_jobs=2560,
                    protocols={"B":"Arena scalar fallback permitted","D":"direct GPU scalars only"},
                    unit="seconds",savings="control minus Joint",reduction="100*savings/control",
                    bootstrap=dict(seed=3301,draws=len(SAMPLES),unit="paired window",interval="95% percentile",
                                   zero_control="blank percentage interval if any draw has a zero denominator"),
                    tail="pooled nearest rank, including repeated windows",
                    dispatch="add delay to end of submission bin to JCT, total queue and first wait",
                    code={k:digest(Path(__file__).with_name(k+".py")) for k in
                          ("task4_21_stats","task4_21_stats_ledger","task4_21_stats_check",
                           "task4_14_stats","task4_4_verify","task4_5_verify")},
                    uncompressed_sha256={k:sha256(v).hexdigest() for k,v in artifacts.items()})
    artifacts["audit.json"] = (json.dumps(manifest,indent=2)+"\n").encode()
    if not verify:
        OUT.mkdir(parents=True,exist_ok=True)
    for name,data in artifacts.items():
        path = OUT/name
        if verify:
            require(payload(path)==data,"Changed artifact "+name)
        else:
            path.write_bytes(gzip.compress(data,mtime=0) if path.suffix==".gz" else data)
    print("Verified" if verify else "Exported",manifest["runs"],"runs,",manifest["jobs"],"job outcomes")
    print(artifacts["summary.csv"].decode(),end="")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--check-raw",action="store_true")
    args = parser.parse_args()
    run(args.check,args.check_raw)
