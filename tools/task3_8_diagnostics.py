"""Recount service, waiting/idle overlap, type changes and resource exposure from committed logs."""
from collections import Counter, defaultdict
import csv
import gzip
from math import ceil, isclose
from pathlib import Path
from statistics import fmean

from task2_8_prepare import read_json, digest, write_json
from task2_9_analyze import topology
from task3_1_audit import require
from task3_3_load import write_csv
from task3_4_audit import loads
import task3_8_matrix as m
import task3_8_holdout as h


def tally(path, nodes, counts, jcts, waits):
    jobs = {r["job"]:r for r in read_json(path/"jobs.json")}
    jcts.extend(r["jct_s"] for r in jobs.values())
    waits.extend(r["queue_s"] for r in jobs.values())
    counts["changes"] += sum(r["changes"] for r in jobs.values())
    counts["jobs"] += len(jobs)
    metrics = read_json(path/"metrics.json")
    counts["schedule_s"] += metrics["schedule_total_wall_s"]
    counts["rounds"] += metrics["rounds"]
    with gzip.open(path/"rounds.jsonl.gz","rb") as stream:
        for row in map(loads,stream):
            pending = len(row["pending"])
            counts["queued"] += pending
            used, cores, ram = Counter(),Counter(),Counter()
            for j in row["running"]:
                rec = jobs[j["job"]]
                counts["active"] += 1
                counts["other_type"] += j["gpu"] != rec["reference_device_key"].split("_")[1]
                w = sum(a[1] for a in j["nodes"])
                counts["other_width"] += w != rec["requested_gpus"]
                counts["larger"] += w > rec["requested_gpus"]
                counts["cards"] += w
                counts["fallback"] += w * (j["evidence"]=="native_fallback")
                for node, n, c, b in j["nodes"]:
                    used[node] += n
                    cores[node] += c
                    ram[node] += b
            if pending:
                free = 128-sum(used.values())
                counts["wait_with_idle"] += pending * (free>0)
                counts["idle_overlap"] += min(pending,free)
                # Unallocated slots that have at least one core and a cache unit, ignoring GPU compatibility.
                slots = sum(min(cap-used[node],int(cap*counts["cpu"]-cores[node]+1e-8),
                            int(cap-ram[node]/62.5+1e-8)) for node,(_,cap) in nodes.items())
                counts["unreserved_overlap"] += min(pending,slots)


def describe(root, sample, archive, policies, seeds):
    frozen = read_json(root/"analysis.json")
    require(frozen["freeze_sha256"] == digest(root/"freeze.json"), "Changed results")
    with (root/"summary.csv").open(encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["scope"]=="all" and r["control"]=="share"]
    groups = sorted({tuple(int(row[k]) for k in ("mix","load","cpu")) for row in rows})
    for setting in groups:
        mix,load,cpu = setting
        for p in (*m.CONTROLS,*policies):
            counts = Counter(cpu=cpu, jobs=0, changes=0, schedule_s=0., rounds=0, queued=0, active=0,
                other_type=0, other_width=0, larger=0, cards=0, fallback=0, wait_with_idle=0,
                idle_overlap=0, unreserved_overlap=0)
            times, waits = [], []
            for seed in seeds:
                cell = m.Cell(*setting,seed,p)
                path = (m.prior.folder(archive,m.legacy(cell)) if p in m.CONTROLS else m.folder(root,cell))
                nodes = topology(m.prior.inputs(archive,m.legacy(cell))/m.prior.SPEC)
                tally(path,nodes,counts,times,waits)
            r = next(r for r in rows if r["policy"]==(p if p!="share" else "joint")
                     and tuple(int(r[k]) for k in ("mix","load","cpu"))==setting)
            prefix = "control_" if p=="share" else ""
            for k,v in dict(mean_jct_s=fmean(times),p95_jct_s=sorted(times)[ceil(.95*len(times))-1],
                            mean_queue_s=fmean(waits),gpu_hours=counts["cards"]/12).items():
                require(isclose(v,float(r[prefix+k]),abs_tol=1e-8), "Mismatched "+k)
            require(sum(waits)==300*counts["queued"],"Unbalanced queue time")
            yield dict(sample=sample,mix=mix,load=load,policy=p,**counts,
                fallback_pct=100*counts["fallback"]/counts["cards"],
                changes_per_job=counts["changes"]/counts["jobs"],
                schedule_ms=1000*counts["schedule_s"]/counts["rounds"],
                other_type_pct=100*counts["other_type"]/counts["active"],
                other_width_pct=100*counts["other_width"]/counts["active"],
                larger_pct=100*counts["larger"]/counts["active"],
                queued_with_idle_pct=100*counts["wait_with_idle"]/counts["queued"] if counts["queued"] else None)


def cohorts(base, archive, seeds, sample):
    """Post-hoc subgroup effects. A job contributes once per partition."""
    with (base/"summary.csv").open(encoding="utf8") as f:
        summary=[r for r in csv.DictReader(f) if r["policy"]=="staged" and r["scope"]=="all"
                 and r["control"]=="share"]
    files={v["run"]:v["files"] for v in read_json(base/"analysis.json")["checks"]}
    for row in summary:
        s=tuple(int(row[k]) for k in ("mix","load","cpu"))
        groups=defaultdict(list)
        for seed in seeds:
            c=m.Cell(*s,seed,"staged")
            path=m.folder(base,c)
            require(all(digest(path/k)==v for k,v in files[path.name].items()),"Staged ledger drift")
            control=m.prior.folder(archive,m.legacy(c._replace(policy="share")))
            records={j["job"]:j for j in read_json(control/"jobs.json")}
            for a in read_json(path/"jobs.json"):
                b=records[a["job"]]
                for key in ("all",a["family"],a["template"],str(a["requested_gpus"])):
                    groups[key].append((a,b))
        denom=sum(b["jct_s"] for a,b in groups["all"])
        for key,values in groups.items():
            def stats(index):
                clocks=sorted(v[index]["jct_s"] for v in values)
                waits=sum(v[index]["queue_s"] for v in values)
                return sum(clocks),clocks[ceil(.95*len(clocks))-1],waits
            (x,p,w),(y,q,v)=stats(0),stats(1)
            if key=="all":
                require(isclose(100*(1-x/y),float(row["mean_jct_gain_pct"]),abs_tol=1e-9),"JCT mismatch")
            yield dict(sample=sample,mix=s[0],load=s[1],cpu=s[2],scope=key,jobs=len(values),
                 mean_jct_gain_pct=100*(1-x/y),p95_jct_gain_pct=100*(1-p/q),
                 mean_queue_reduction_s=(v-w)/len(values),contribution_pp=100*(y-x)/denom,
                 slower_over_10pct=sum(10*a["jct_s"]>11*b["jct_s"] for a,b in values))


if __name__=="__main__":
    from task3_8_validation import POLICIES
    hold=h.BASE/"probes"
    rows = list(describe(m.BASE,"original",m.SOURCES,m.POLICIES,m.SEEDS))
    rows.extend(describe(hold,"holdout",h.BASE,POLICIES,h.SEEDS))
    write_csv(m.BASE/"diagnostics.csv",rows)
    recheck=m.BASE/"recheck"
    part=list(cohorts(hold,h.BASE,h.SEEDS,"holdout"))
    part.extend(cohorts(recheck,m.SOURCES,m.SEEDS,"recheck"))
    write_csv(m.BASE/"staged_cohorts.csv",part)
    files = [p for path in (m.BASE, h.BASE, hold, recheck) for p in path.iterdir() if p.suffix in (".csv",".json")
             and p.name!="checks.json"]
    write_json(m.BASE/"checks.json",dict(files={p.relative_to(m.BASE).as_posix():digest(p) for p in sorted(files)},
               diagnostic_source=digest(Path(__file__)),groups=len(rows)))
    print(len(rows),"groups checked")
