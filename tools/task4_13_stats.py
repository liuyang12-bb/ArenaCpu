"""Portable paired statistics. Report both denominators and keep discovery separate."""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

from task4_4_verify import digest,draws,series,ci,require
from task4_5_verify import TIMES,clocks,metrics,gain,paired_counts

BASE = Path(__file__).resolve().parents[1]/"results/task4_13"
EVENTS = ("job_rounds","multi_decisions","nondefault_decisions","nondefault_jobs","alt_first_start",
          "to_dp2","to_mp2","to_mixed","alt_wrn","slot_gpu_rounds","fallback_gpu_rounds",
          "opaque_rounds","opaque_binding","input_binding_actual","slot_reconfigs","slot_reconfig_s",
          "grid_empty_calls","grid_empty_commits","native_guard_skips","query_direct","query_blocked",
          "query_fallback","active_contracts","rounds","nondefault_rounds","decision_opportunities")
CONTRASTS = (("Joint","S0"),("Fixed","S0"),("Joint","Fixed"))


def read(root,phase):
    base = root/phase
    spec = json.loads((root/"protocol.json").read_bytes())
    audit = json.loads((base/"audit.json").read_bytes())
    conf = phase=="confirm"
    panels = (json.loads((root/"selection.json").read_bytes())["confirm"] if conf else
              {s:["B"] for s in spec["scenes"]})
    seeds = spec["fresh" if conf else "search"]
    cases = [(s,g) for s,groups in panels.items() for g in groups]
    nr = len(cases)*len(seeds)*3
    require(audit["verified"] and audit["replays"]==nr and audit["executions"]==320*nr and
            audit["protocol"]==digest(root/"protocol.json") and audit["phase"]==phase,"stale results")

    def table(k):
        data = (base/k).read_bytes()
        if k.endswith(".gz"):
            data = gzip.decompress(data)
        require(sha256(data).hexdigest()==audit["uncompressed_sha256"][k],k)
        return csv.DictReader(io.StringIO(data.decode(),newline=""),strict=True)
    runs = {r["run"]:r for r in table("runs.csv")}
    require(len(runs)==nr,"Replay count")
    blocks = defaultdict(dict)
    for r in table("jobs.csv.gz"):
        x = runs[r["run"]]
        key = r["scene"],r["group"],r["arm"]
        idx = int(r["seed"]),r["job"]
        require(r["phase"]==phase and all(r[f]==x[f] for f in ("phase","scene","group","arm","seed"))
                and idx not in blocks[key],"Duplicate job or wrong group")
        blocks[key][idx] = clocks({f:json.loads(r[f]) if f!="job" else r[f] for f in
                                    ("job","arrive_round","start_time_s","completion_time_s",
                                     "remaining_iterations","debt_s","jct_s","queue_s")})
    keys = {(s,f"job_{i:03d}") for s in seeds for i in range(1,321)}
    require(len(blocks)==len(cases)*3 and all(b.keys()==keys for b in blocks.values()),
            "Unpaired or missing jobs")
    return blocks,runs,spec,cases,seeds


def estimates(x,y):
    a,b = metrics(x),metrics(y)
    result = paired_counts(x,y)
    for f in a:
        result[f+"_s"],result["control_"+f+"_s"] = a[f],b[f]
        result[f+"_drop_pct"] = gain(a[f],b[f])
        result[f+"_saved_s"] = b[f]-a[f]
    return result


def compute(root,phase):
    blocks,runs,spec,panels,seeds = read(root,phase)
    conf = phase=="confirm"
    samples = draws(len(seeds)) if conf else None
    arms,comparisons,pairs,summary,differences = [],[],[],[],[]
    draws_by_case,points = {},{}
    for scene,g in panels:
        factor = spec["scenes"][scene]
        tags = dict(phase=phase,scene=scene,group=g)
        sets,boot = {},{}
        for arm in spec["arms"]:
            x = blocks[scene,g,arm]
            obs = [runs[f"{scene}_{g}_{s}_{arm}"] for s in seeds]
            sets[arm] = [{i:o for i,o in x.items() if i[0]==s} for s in seeds]
            if conf:
                boot[arm] = series([list(b.values()) for b in sets[arm]],samples)
            arms.append(dict(**tags,arm=arm,jobs=len(x),**{f+"_s":v for f,v in metrics(x).items()},
                             **{f:sum(int(r[f]) for r in obs) for f in EVENTS}))
        results = {}
        for arm,ref in CONTRASTS:
            x,y = blocks[scene,g,arm],blocks[scene,g,ref]
            keys = dict(**tags,arm=arm,control=ref)
            result = dict(**keys,**estimates(x,y))
            if conf:
                for f in TIMES:
                    dist = [gain(u,v) for u,v in zip(boot[arm][f],boot[ref][f],strict=True)]
                    result[f+"_lo"],result[f+"_hi"] = ci(dist)
                    if f=="mean_jct" and arm=="Joint":
                        draws_by_case[scene,g,ref] = dist
                        points[scene,g,ref] = result[f+"_drop_pct"]
            wins = []
            for s,a,b in zip(seeds,sets[arm],sets[ref],strict=True):
                row = dict(**keys,seed=s,**estimates(a,b))
                pairs.append(row)
                wins.append(row["mean_jct_drop_pct"])
            result.update(min_window=min(wins),max_window=max(wins),win_windows=sum(v>0 for v in wins),
                          over30_windows=sum(v>30 for v in wins))
            results[arm,ref] = result
            comparisons.append(result)
        full,ap,fix = (results[k] for k in (("Joint","S0"),("Joint","Fixed"),("Fixed","S0")))
        summary.append(dict(**tags,**{k:factor[k] for k in ("wrn","width","beta")},n_windows=len(seeds),
            jct_pct=full["mean_jct_drop_pct"],ap_pct=ap["mean_jct_drop_pct"],fixed_pct=fix["mean_jct_drop_pct"],
            ap_pp=full["mean_jct_drop_pct"]-fix["mean_jct_drop_pct"],
            p95_pct=full["p95_jct_drop_pct"],queue_pct=full["mean_queue_drop_pct"],
            min_jct_pct=full["min_window"],over30_windows=full["over30_windows"],ap_wins=ap["win_windows"]))
    if conf:
        controls = [(s,g,(spec["reference"],"B") if g=="B" else (s,"B")) for s,g in panels]
        selected = json.loads((root/"selection.json").read_bytes())
        # Secondary comparison between the two distinct screening winners.
        if len({selected["best"],selected["extra"],spec["reference"]})==3:
            controls.append((selected["extra"],"B",(selected["best"],"B")))
        for scene,g,control in controls:
            if (scene,g)==control:
                continue
            row = dict(scene=scene,group=g,control_scene=control[0],control_group=control[1])
            for ref,k in (("S0","jct"),("Fixed","ap")):
                left,right = (scene,g,ref),control+(ref,)
                row[k+"_pp"] = points[left]-points[right]
                row[k+"_lo"],row[k+"_hi"] = ci([x-y for x,y in zip(
                    draws_by_case[left],draws_by_case[right],strict=True)])
            differences.append(row)
    summary.sort(key=lambda r:(-r["jct_pct"],-r["ap_pct"],r["scene"]))
    out = dict(arms=arms,comparisons=comparisons,pairs=pairs,summary=summary)
    if conf:
        out["differences"] = differences
    return out


def write(root,phase,check=False):
    base = root/phase
    tables = compute(root,phase)
    blobs = {}
    for k,rows in tables.items():
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        blobs[k+".csv"] = stream.getvalue().encode()
    meta = dict(verified=True,phase=phase,audit=digest(base/"audit.json"),protocol=digest(root/"protocol.json"),
                selection=digest(root/"selection.json") if phase=="confirm" else None,
                bootstrap=json.loads((root/"protocol.json").read_bytes())["bootstrap"] if phase=="confirm" else None,
                code={k:digest(Path(__file__).with_name(k+".py")) for k in
                      ("task4_13_stats","task4_5_verify","task4_4_verify")},
                hashes={k:sha256(v).hexdigest() for k,v in blobs.items()})
    blobs["verified.json"] = (json.dumps(meta,indent=2)+"\n").encode()
    for k,data in blobs.items():
        if check:
            require((base/k).read_bytes()==data,k)
        else:
            (base/k).write_bytes(data)
    for r in tables["summary"]:
        print(r["scene"],r["group"],*[round(r[k],2) for k in ("jct_pct","ap_pct","p95_pct","queue_pct")])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=BASE)
    parser.add_argument("--phase",choices=("search","confirm"),default="search")
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    write(args.base,args.phase,args.check)
