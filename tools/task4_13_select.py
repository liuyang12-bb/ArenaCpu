"""Select by the two prespecified pooled reductions, before any fresh simulation."""
from fractions import Fraction
import json
from task2_8_prepare import read_json,write_json,digest
from task3_1_audit import require
from task4_4_verify import INPUTS
from task4_5_verify import clocks
import task4_13_run as run


def ranking(root):
    rows = []
    for scene in run.SCENES:
        base = root/"search"/scene
        path = base/"freeze.json"
        frozen = read_json(path)
        require(frozen==run.freeze(base,scene,("B",),run.SEARCH),"screen design")
        totals = dict.fromkeys(run.ARMS,0)
        matched = {}
        for i,cell in enumerate(frozen["experiments"]):
            target = base/"runs"/run.name(cell)
            require(target.exists(),"Complete search before selection")
            run.run((base,digest(path),i,cell))
            jobs = read_json(target/"jobs.json")
            require(len(jobs)==320 and len({r["job"] for r in jobs})==320,"missing jobs")
            for j in jobs:
                key = cell[2],j["job"]
                job = tuple(j[k] for k in INPUTS)
                require(matched.setdefault(key,job)==job,"unpaired")
                totals[cell[3]] += clocks(j)[0]
        require(len(matched)==640,"unpaired jobs")
        rows.append((scene,1-Fraction(totals["Joint"],totals["S0"]),
                     1-Fraction(totals["Joint"],totals["Fixed"]),totals))
    ordered = sorted(rows,key=lambda x:(-x[1],-x[2],x[0]))
    by_ap = sorted(rows,key=lambda x:(-x[2],-x[1],x[0]))
    best,extra = ordered[0][0],by_ap[0][0]
    which = dict.fromkeys((best,extra,run.REFERENCE),["B"])
    which[best] = ["B","D"]
    return dict(protocol=digest(root/"protocol.json"),best=best,extra=extra,confirm=which,
                ranked=[dict(scene=s,jct_pct=float(j*100),ap_pct=float(a*100),total_jct_s=t)
                        for s,j,a,t in ordered])


def selected(root,create=False):
    doc = ranking(root)
    path = root/"selection.json"
    if not path.exists():
        require(create and not (root/"confirm").exists(),"Missing pre-confirmation selection")
        write_json(path,doc)
    require(read_json(path)==doc,"Stale selection")
    return doc["confirm"]


if __name__=="__main__":
    print(json.dumps(ranking(run.BASE),indent=2))
