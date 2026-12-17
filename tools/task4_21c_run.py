"""Task 4.21C. Cross two frozen Task 4.13 workloads with five loader budgets."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from task2_8_prepare import ROOT, read_json, write_json, digest
from task3_1_audit import require
from task4_5_run import environment
from task4_7_matrix import code
import task4_13_run as old
import task4_15_run as prior

BASE = ROOT/"results/task4_21c"
ARCHIVE = ROOT/"results/task4_13/confirm"
PARENTS = {"w90-quad": "w90-quad-125", "w60-normal": "w60-normal-250"}
LEVELS = (1000, 500, 375, 250, 125)
ARMS = ("S0", "Fixed", "Joint")
SEEDS = old.FRESH


def cells():
    return [[f"{work}-{level}", "B", seed, arm] for seed in SEEDS
            for level in reversed(LEVELS) for work in PARENTS for arm in ARMS]


def reused(cell):
    return cell[0] in PARENTS.values()


def folder(cell):
    return (ARCHIVE/cell[0] if reused(cell) else BASE)/"runs"/old.name(cell)


def source(cell):
    return (ARCHIVE if reused(cell) else BASE/"inputs")/cell[0]


def plan():
    previous = prior.protocol()
    require(read_json(prior.BASE/"protocol.json") == previous, "Changed 4.15")
    parity = read_json(prior.BASE/"parity.json")
    require(parity["protocol_sha256"] == digest(prior.BASE/"protocol.json"), "Parity mismatch")
    audit = read_json(ARCHIVE/"audit.json")
    for scene in PARENTS.values():
        path = ARCHIVE/scene/"freeze.json"
        frozen = read_json(path)
        require(audit["verified"] and audit["freeze"][scene] == digest(path)
                and code(frozen["modules"]) == frozen["modules"], "4.13 signature drift")
    return dict(stage="task4_21c", group="B", jobs=320, route="ends", seeds=list(SEEDS),
                arms=list(ARMS), levels=list(LEVELS), workloads=PARENTS, cells=cells(),
                reused=[c for c in cells() if reused(c)], protocol15=digest(prior.BASE/"protocol.json"),
                parity15=digest(prior.BASE/"parity.json"), code=previous["code"] | code(("task4_21c_run",)),
                parent={s:audit["freeze"][s] for s in PARENTS.values()}, archive_runs=digest(ARCHIVE/"runs.csv"),
                primary="Pooled mean JCT reduction Joint/S0 and Joint/Fixed; compare paired windows",
                metrics=["mean JCT","pooled nearest rank P95 JCT","mean queue","loader binding","AP choices"],
                bootstrap=dict(draws=5000,seed=3301,unit="paired window"))


def freeze():
    manifest = BASE/"protocol.json"
    protocol = plan()
    if not manifest.exists():
        BASE.mkdir(exist_ok=True)
        (BASE/".gitignore").write_bytes(b"/runs/\n/logs/\n/checks/\n")
        write_json(manifest,protocol)
    require(read_json(manifest) == protocol, "Protocol drift")
    for work, anchor in PARENTS.items():
        base = read_json(ARCHIVE/anchor/"freeze.json")
        for level in LEVELS:
            scene = f"{work}-{level}"
            if scene == anchor:
                continue
            target = BASE/"inputs"/scene
            path = target/"freeze.json"
            target.mkdir(parents=True,exist_ok=True)
            cfg = dict(base["composition"],pool=old.BUDGET[level],beta=level/1000)
            with patch.dict(old.SCENES,{scene:cfg}):
                spec = old.freeze(target,scene,("B",),SEEDS,not path.exists())
            for k in ("inputs","levels","oracle","dp_service","official","source_audit","modules",
                      "strict_sha256","trials_sha256","periods","route","pools"):
                require(base[k] == spec[k], f"Unpaired {scene}/{k}")
            spec.update(stage="task4_21c",parent=anchor)
            if not path.exists():
                write_json(path,spec)
            require(read_json(path) == spec, "Frozen scenario drift")
    for sub in ("runs","logs","checks"):
        (BASE/sub).mkdir(exist_ok=True)
    return digest(manifest)


def check(c,stamp):
    path = folder(c)
    receipt = read_json(path/"complete.json")
    info = read_json(path/"run.json")
    metrics = read_json(path/"metrics.json")
    spec = read_json(source(c)/"freeze.json")
    require(receipt["freeze_sha256"] == digest(source(c)/"freeze.json")
            and all(digest(path/k)==v for k,v in receipt["files"].items())
            and [info[k] for k in ("scene","group","seed","arm")] == c
            and info["loader_per_gpu"]==spec["beta"] and info["route"]=="ends"
            and metrics["stop_reason"]=="drained" and metrics["submitted"]==metrics["completed"]==320,
            "Replay receipt mismatch "+path.name)
    if not reused(c):
        require(info["protocol_sha256"]==receipt["protocol_sha256"]==stamp
                and info["switches"]==prior.SWITCHES[c[-1]], "Policy drift")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=7)
    parser.add_argument("--index",type=int)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if args.index is not None:
        c = cells()[args.index]
        spec = read_json(source(c)/"freeze.json")
        stamp = digest(BASE/"protocol.json")
        require(not reused(c) and c in spec["experiments"] and spec["protocol_sha256"]==stamp
                and spec["modules"]==code(spec["modules"]), "Bad launch")
        return prior.run(source(c),BASE,c,stamp)
    stamp = freeze()
    todo = sorted((i for i,c in enumerate(cells()) if not reused(c)),
                  key=lambda i: (int(cells()[i][0].split("-")[-1]), i))
    print("Task4.21C",stamp,"new",len(todo),"archive",len(cells())-len(todo),flush=True)

    def one(i):
        c = cells()[i]
        if not folder(c).exists():
            require(not args.verify,"Missing "+str(c))
            log = BASE/"logs"/(old.name(c)+".log")
            with log.open("ab") as f:
                rc = subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),
                                     "--index",str(i)],env=environment(),stdout=f,stderr=subprocess.STDOUT)
            if rc.returncode:
                raise RuntimeError(str(c)+log.read_bytes()[-1800:].decode(errors="replace"))
        return old.name(c),check(c,stamp)["wall_seconds"]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(one,i) for i in todo]
        for i,t in enumerate(as_completed(tasks),1):
            if t.exception():
                for u in tasks:
                    u.cancel()
            print(i,*t.result(),flush=True)
    for c in cells():
        if reused(c):
            check(c,stamp)
    require(plan()==read_json(BASE/"protocol.json"),"Protocol drift")
    print("Validated",len(cells()),"runs",flush=True)


if __name__ == "__main__":
    main()
