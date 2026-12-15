"""Verify both holdout arms and evaluate paired comparisons without importing earlier jobs."""
import argparse
from collections import defaultdict
import gzip
from pathlib import Path

from task2_8_prepare import digest, read_json, write_json
from task2_9_analyze import topology
from task2_9_profiles import CATALOG
from task3_1_audit import require
from task3_3_load import write_csv
from task3_4_audit import loads
import task3_8_analysis as stats
import task3_8_audit as check
import task3_8_validation as v

h, m = v.h, v.m
PAIRS = (("staged", "share"), ("staged", "preview"), ("staged", "joint"), ("staged", "gpu"),
         ("staged", "shared"), ("staged", "staged_cpu"), ("shared", "gpu"),
         ("joint", "share"), ("joint", "preview"), ("joint", "shared"), ("shared", "share"),
         ("shared", "preview"), ("gpu", "share"), ("staged_cpu", "share"), ("preview", "share"))


def verify(archive, fresh):
    h.verify(archive)
    base = archive/"probes"
    freeze = v.verify(archive)
    legacy = read_json(archive/"audit.json")
    require(legacy["complete_matrix"] and legacy["complete_groups"] and legacy["cells"] == len(h.CELLS)
            and legacy["freeze_sha256"] == digest(archive/"freeze.json")
            and not legacy["budget_violations"] and not legacy["rate_mismatches"]
            and legacy["auditor_sha256"] == digest(Path(h.__file__)), "Invalid source audit")
    old = {r["run"]:r["artifact_sha256"] for r in legacy["runs"]}
    require(set(old) == {h.folder(archive,c).name for c in h.CELLS}, "Incomplete archived controls")
    controls = (*m.CONTROLS, *v.POLICIES)
    checks = []
    tables = defaultdict(list)
    rates = read_json(m.prior.prior.ORACLE/"gpu_rates.json")
    catalog = read_json(CATALOG)
    require(set((base/"runs").iterdir()) == {m.folder(base,c) for c in v.CELLS}, "Holdout matrix mismatch")
    for mix in h.MIXES:
        groups = {}
        for seed in h.SEEDS:
            group = groups[seed] = {}
            for policy in controls:
                cell = m.Cell(mix,3,6,seed,policy)
                if policy in m.CONTROLS:
                    path = h.folder(archive,m.legacy(cell))
                    require(all(digest(path/f) == old[path.name][f] for f in stats.FILES), "Stale control")
                else:
                    path = m.folder(base,cell)
                    nodes = topology(h.inputs(archive,m.legacy(cell))/h.SPEC)
                    row = check.validate((cell,path,group["share"],nodes),base/"ledger_cache",
                                         freeze, rates, catalog, fresh)
                    checks.append(row)
                run = group[policy] = stats.load_run(path)
                require(stats.signature(run.manifest,cell._fields) == tuple(cell)
                        and run.origin == group["share"].origin, "Invalid run identity")
                with gzip.open(path/"rounds.jsonl.gz","rb") as stream:
                    run.metrics["placements"] = stats.exposure(run,map(loads,stream),h.CAPACITY)
            require(set(group) == set(controls), "Missing policy")
        results = stats.analyze_group(dict(mix=mix,load=3,cpu=6),groups,controls,PAIRS)
        for name, output in results.items():
            tables[name].extend(output)
    require(len(checks)==len(v.CELLS), "Incomplete verification")
    for name, values in tables.items():
        write_csv(base/(name+".csv"),values)
    primary, = [r for r in tables["summary"] if r["mix"]==90 and r["scope"]=="all"
                and (r["policy"],r["control"])==PAIRS[0]]
    write_json(base/"analysis.json",dict(primary=primary,seeds=list(h.SEEDS),controls=len(h.CELLS),
        probes=len(checks),freeze_sha256=freeze,control_audit_sha256=digest(archive/"audit.json"),
        source_sha256=digest(Path(__file__)), audit_sha256=digest(Path(check.__file__)),
        analysis_sha256=digest(Path(stats.__file__)), output_sha256={k:digest(base/k) for k in
            ("summary.csv","pairs.csv","runs.csv")}, totals={k:sum(r[k] for r in checks)
            for k in ("jobs","rounds","active_job_rounds","changes","queued_job_rounds","charge_s")},
        checks=checks))
    print(len(checks),"probes, validated against",len(old),"controls")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path,default=h.BASE)
    p.add_argument("--fresh",action="store_true")
    args=p.parse_args()
    verify(args.archive.resolve(),args.fresh)
