"""Post-freeze diagnostic. Change only the pending restart order on Arena-Share."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
import gzip
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, read_json, write_json
from task2_9_analyze import topology
from task3_1_analysis import check_pair, load_run
from task3_1_audit import require
from task3_3_load import write_csv
from task3_4_audit import loads
from task3_8_plan import device
from task3_9_slots import RESTART, verify_slots
from task4_0_policy import Completion
from task4_2_priority import adapter
from task4_3_audit import check_orders
import task4_3_holdout as h
import task4_3_matrix as m


BASE = m.BASE/"order_only"
DOC = ROOT/"docs/task4_3_order_only.md"
ARM = "order_only"
CHECKS = ("task4_3_order_only", "task4_3_audit", "task4_2_priority_check", "task3_9_slots",
          "task3_9_trace", "task3_8_holdout", *h.audit37.AUDIT_MODULES)
PAIRS = ((ARM,"share"), ("priority",ARM), ("release",ARM), ("priority","share"),
         ("release","share"), ("release","priority"))


class Scores:
    """Supply exactly the three fields read by Completion.priority without installing its policy."""
    def __init__(self, engine, nodes, rates):
        host = engine.host
        require((host.policy, host.cpu, host.ram) == ("share",6,62.5), "Changed host model")
        catalog = host.catalog
        c = catalog["cpu_per_gpu"].index(host.cpu)
        r = catalog["ram_gb_per_gpu"].index(host.ram)
        self.limits = {}
        self.records = engine.records
        for uid, rec in self.records.items():
            table = rates[rec["model_key"]]
            top = max(table[key][0] for gpu, width in dict(nodes.values()).items()
                      if (key := device(gpu,1,width)) in table)
            fraction = catalog["templates"][rec["template"]]["fractions"][c][r]
            self.limits[uid] = top, rec["k_samples_per_s"]*fraction/rec["requested_gpus"]

    def __getitem__(self, uid):
        top, host = self.limits[uid]
        rec = self.records[uid]
        return top, rec["remaining_iterations"]*rec["batch"], None, host


class Native:
    """Minimal interface expected by the original Priority wrapper. No other hooks."""
    priority = Completion.priority

    def __init__(self, engine, arm, nodes, rates, out):
        # The adapter passes this name to its base constructor. No Balance code is installed.
        require(arm == "balance", "Unexpected adapter contract")
        self.s, self.e = engine.scheduler, engine
        self.values = Scores(engine,nodes,rates)
        self.stats = Counter()

    def install(self):
        pass


def install(engine, nodes, rates):
    obj = adapter(Native)(engine,"priority",nodes,rates,None)
    before = vars(engine.scheduler).copy()
    obj.install()
    after = vars(engine.scheduler)
    require(not (before.keys()-after.keys()) and
            {k for k in after if k not in before or before[k] is not after[k]} == {RESTART},
            "Modified another scheduler hook")
    return obj


def path(base, cell):
    return m.local(base,m.Cell(cell.mix,cell.load,cell.cpu,cell.seed,ARM))


def design(base, arena):
    root = base.parent
    plan = m.verify(root,arena)
    require(plan["stage"]=="test" and plan["seeds"]==list(h.SEEDS) and plan["jobs"]==320
            and {"share","priority","release"} <= set(plan["policies"]), "Expected main test inputs")
    source = root/"holdout"
    audit = m.audit_of(source)
    controls = {row["run"]:row["artifact_sha256"] for row in audit["runs"]}
    require(len(controls)==len(h.CELLS)==audit["verified_slot_controls"]==8, "Incomplete Share controls")
    for cell in h.CELLS:
        original = h.folder(source,cell)
        require(all(digest(original/k)==v for k,v in controls[original.name].items()), "Share file drift")
    fields = ("task37_sha256","matrix37_sha256","oracle","official","versions","seeds","inputs","jobs")
    return dict(**{key:plan[key] for key in fields}, stage="test", variant=ARM, cells=len(h.CELLS),
                base_policy="share", post_hoc=True, pairs=[list(p) for p in PAIRS],
                source_sha256=digest(source/"freeze.json"), share_audit_sha256=digest(source/"audit.json"),
                test_sha256=digest(root/"freeze.json"), protocol_sha256=digest(DOC),
                modules={n:h.audit37.code(n) for n in (*CHECKS,"task4_0_policy","task3_8_plan",
                                                      "task4_2_priority","task4_3_holdout")})


def verify(base, arena):
    plan = read_json(base/"freeze.json")
    require(plan==design(base,arena), "Changed diagnostic code or inputs")
    return plan


def prepare(base, arena):
    require(not any((base/k).exists() for k in ("freeze.json","runs","audit.json")), "Use a fresh folder")
    plan = design(base,arena)
    base.mkdir(exist_ok=True)
    (base/".gitignore").write_bytes(b"/runs/\n/ledger_cache/\n")
    write_json(base/"freeze.json",plan)
    print("Frozen",plan["cells"],"OrderOnly windows",digest(base/"freeze.json"))


def one(base, arena, index, sha):
    import task3_7_run as runner
    import task3_9_trace
    plan = read_json(base/"freeze.json")
    require(sha==digest(base/"freeze.json") and index in range(len(h.CELLS)) and
            all(h.audit37.code(k)==v for k,v in plan["modules"].items()), "Worker pin mismatch")
    cell = h.CELLS[index]
    out, src = path(base,cell), h.inputs(base.parent/"holdout",cell)
    require(not out.exists(), "Existing run")
    nodes = topology(src/h.SPEC)
    rates = read_json(h.audit37.primary.ORACLE/"gpu_rates.json")
    objects = []

    def init(engine):
        objects.append(install(engine,nodes,rates))

    with patch.object(runner.matrix,"inputs",lambda *_:src), patch.object(runner.matrix,"folder",lambda *_:out), \
            task3_9_trace.capture(out,init):
        runner.replay(base,arena,cell,sha)
    obj, = objects
    write_json(out/"orders.json",dict(orders=obj.orders,stats=dict(obj.stats)))
    manifest = read_json(out/"run.json")
    manifest.update(variant=ARM,orders_sha256=digest(out/"orders.json"))
    write_json(out/"run.json",manifest)
    write_json(out/"complete.json",dict(run_sha256=digest(out/"run.json"),freeze_sha256=sha))


def run(base, arena, workers, resume):
    verify(base,arena)
    sha = digest(base/"freeze.json")
    pending = []
    for i,cell in enumerate(h.CELLS):
        out = path(base,cell)
        if out.exists():
            require(resume and (out/"complete.json").is_file() and read_json(out/"complete.json")==
                    dict(run_sha256=digest(out/"run.json"),freeze_sha256=sha), "Existing or partial output")
        else:
            pending.append(i)
    env = dict(os.environ,PYTHONHASHSEED="0",PYTHONNOUSERSITE="1",PYTHONPATH="",OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",BLIS_NUM_THREADS="1")

    def worker(i):
        subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"one","--base",str(base),
                        "--arena",str(arena),"--index",str(i),"--sha",sha],stdout=subprocess.DEVNULL,
                       env=env,check=True)
        print("Completed",path(base,h.CELLS[i]).name,flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(worker,pending))
    verify(base,arena)


def inspect(cell, base, sha, sources, rates, oracle_hash, auditors):
    out = path(base,cell)
    raw, nodes, labels, expected = sources[cell.seed]
    replay = load_run(out)
    mfest = replay.manifest
    require(mfest["variant"]==ARM and mfest["orders_sha256"]==digest(out/"orders.json") and
            read_json(out/"complete.json")==dict(run_sha256=digest(out/"run.json"),freeze_sha256=sha)
            and read_json(out/"policy.json")=={} and not (out/"bridge.json").exists()
            and not (out/"targets.jsonl.gz").exists(), "Unexpected policy or missing orders")
    h.audit37.check_manifest(replay,cell,expected)
    h.audit37.check_jobs(replay,raw,nodes,labels,rates)
    check_pair(replay,load_run(h.folder(base.parent/"holdout",cell)))
    row = h.validate((out,replay,nodes,False),cache=base/"ledger_cache",rates=rates,fresh=True,
                     oracle_hash=oracle_hash,auditors=auditors)
    slots = verify_slots(out,nodes)
    require(slots["slot_startups"]==row["jobs"]==320 and
            slots["slot_job_rounds"]==row["observed_job_rounds"] and
            slots["slot_gpu_rounds"]==row["observed_gpu_rounds"] and
            slots["slot_decisions"]+slots["slot_quiet_rounds"]==row["rounds"], "Slot ledger mismatch")
    with gzip.open(out/h.SLOTS,"rb") as stream:
        decisions = list(map(loads,stream))
    records = read_json(out/"orders.json")
    stats = records["stats"]
    require(stats.keys() <= {"priority_batches","priority_changed"}, "Unexpected extra actions")
    check_orders(out,replay,stats,nodes,decisions,records,"priority")
    pins = row["artifact_sha256"]
    for name in ("orders.json","complete.json",h.SLOTS):
        pins[name] = digest(out/name)
    return dict(run=out.name,seed=cell.seed,policy=ARM,jobs=row["jobs"],rounds=row["rounds"],
                priority_batches=stats.get("priority_batches",0),priority_changed=stats.get("priority_changed",0),
                **{k:slots[k] for k in ("slot_decisions","slot_gpu_rounds","slot_reconfigs","slot_charge_s")}), pins


def audit(base, arena, workers):
    plan = verify(base,arena)
    sha = digest(base/"freeze.json")
    require(set((base/"runs").iterdir())=={path(base,c) for c in h.CELLS}, "Run coverage mismatch")
    meta, rates = h.audit37.primary.load_rates(arena,h.audit37.primary.ORACLE)
    sources = h.check_inputs(base.parent/"holdout",arena,meta,sha,rates,plan)
    validate = partial(inspect,base=base,sha=sha,sources=sources,rates=rates,
                       oracle_hash=meta["gpu_rates_sha256"],auditors=plan["modules"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pairs = list(pool.map(validate,h.CELLS))
    rows = [r for r,_ in pairs]
    files = {r["run"]:pins for r,pins in pairs}
    require(len(rows)==len(files)==8 and verify(base,arena)==plan, "Incomplete audit")
    write_csv(base/"actions.csv",rows)
    totals = {key:sum(r[key] for r in rows) for key in rows[0] if key not in ("run","seed","policy")}
    write_json(base/"audit.json",dict(post_hoc=True,complete_matrix=True,runs=len(rows),**totals,files=files,
               freeze_sha256=sha,actions_sha256=digest(base/"actions.csv"),budget_violations=0,rate_mismatches=0))
    print("Verified Share execution and restart orders for",len(rows),"OrderOnly windows")


def tables(blocks, seeds):
    import task4_3_analysis as test
    w = test.weights(len(seeds))
    samples = {p:test.sample(group,w) for p,group in blocks.items()}
    summary, pairs, attribution = [], [], []
    for p, ref in PAIRS:
        row, windows = test.contrast(dict(stage="test",mix=30,load=3,cpu=6,policy=p,control=ref),
                                     seeds,blocks[p],blocks[ref],samples[p],samples[ref])
        summary.append(row)
        pairs.extend(windows)
    for p in ("priority","release"):
        record = dict(policy=p,windows=len(seeds),control="share")
        # All three differences use the identical denominator on every paired draw.
        share, order, full = (samples[k]["mean_jct"] for k in ("share",ARM,p))
        for label, diff in (("order_only_pp",share-order),("full_pp",share-full),("extra_pp",order-full)):
            values = 100*diff/share
            test.estimate(record,label,values[[0,*range(len(seeds)+1,len(values))]])
        attribution.append(record)
    return dict(summary=summary,pairs=pairs,attribution=attribution)


def compare(base, arena):
    import task4_3_analysis as test
    plan = verify(base,arena)
    root = base.parent
    own, main = m.audit_of(base), m.audit_of(root)
    require(own["actions_sha256"]==digest(base/"actions.csv") and own["runs"]==8 and
            main["runs"]==48 and main["csv_sha256"]==digest(root/"audit.csv"), "Missing audit rows")
    blocks = {name:[] for name in ("share",ARM,"priority","release")}
    for c in h.CELLS:
        for arm, group in blocks.items():
            directory = path(base,c) if arm==ARM else m.folder(root,m.Cell(30,3,6,c.seed,arm))
            pins = (own if arm==ARM else main)["files"][directory.name]
            require(set(m.FILES)<=pins.keys() and all(digest(directory/k)==v for k,v in pins.items()),
                    "Changed replay under "+directory.name)
            run = load_run(directory)
            require(run.manifest.get("variant",run.manifest["policy"])==arm and
                    run.manifest["freeze_sha256"]==digest(directory.parent.parent/"freeze.json") and
                    len(run.jobs)==320 and run.manifest["seed"]==c.seed, "Unexpected policy or workload")
            if arm=="share":
                ref = run
            check_pair(run,ref)
            require(run.manifest["labels_sha256"]==ref.manifest["labels_sha256"], "Changed job labels")
            group.append(test.pack(run))
    result = tables(blocks,plan["seeds"])
    hashes = {}
    for key,rows in result.items():
        file = base/(key+".csv")
        write_csv(file,rows)
        hashes[file.name] = digest(file)
    write_json(base/"analysis.json",dict(post_hoc=True,bootstrap_draws=5000,seeds=plan["seeds"],
               audit_sha256=digest(base/"audit.json"),main_audit_sha256=digest(root/"audit.json"),
               analyzer_sha256=digest(Path(test.__file__)),output_sha256=hashes,summary=result["summary"],
               attribution=result["attribution"]))
    print("Compared",len(result["summary"]),"paired policies on",len(h.CELLS),"test windows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","run","audit","compare","one"))
    parser.add_argument("--base",type=Path,default=BASE)
    parser.add_argument("--arena",type=Path,default=h.ARENA)
    parser.add_argument("--workers",type=int,default=4,choices=range(1,9))
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--index",type=int,help=argparse.SUPPRESS)
    parser.add_argument("--sha",help=argparse.SUPPRESS)
    args = parser.parse_args()
    base, arena = args.base.resolve(),args.arena.resolve()
    if args.action=="one":
        one(base,arena,args.index,args.sha)
    elif args.action=="run":
        run(base,arena,args.workers,args.resume)
    elif args.action=="audit":
        audit(base,arena,args.workers)
    else:
        (prepare if args.action=="prepare" else compare)(base,arena)


if __name__=="__main__":
    main()
