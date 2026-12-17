"""4.10 solver erratum: keep exact shares only when the discrete frontier is empty."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import task4_10_run as runner
from task4_9_policy import Contracts
from task3_2_allocate import EPS,FLOOR
from task2_8_prepare import digest,read_json,write_json
from task3_1_audit import require

ORIGINAL = Contracts.solve


def solve(self,capacity,specs):
    try:
        return ORIGINAL(self,capacity,specs)
    except ValueError as exc:
        if str(exc)!="Equal shares should always have feasible grid points":
            raise
    # RAM is fixed. Verify independently that even the cheapest CPU option
    # satisfying each floor would exceed the budget. Never mask other failures.
    occupied = sum(x[0] for x in specs)
    equal = tuple(self.service.e.host.node_share(capacity,occupied,x[0]) for x in specs)
    require(not self.move_ram and 1<=occupied<=capacity,"Invalid fallback")
    least = 0
    for spec,(cpu,ram) in zip(specs,equal,strict=True):
        floor = FLOOR*self.rate(spec,cpu,ram)
        valid = [q*spec[0] for q in self.cores if self.rate(spec,q*spec[0],ram)>=floor-EPS]
        require(valid,"Missing individual options")
        least += min(valid)
    require(least>self.cpu*capacity+EPS,"Feasible discrete grid was incorrectly rejected")
    stats = self.service.stats
    stats["grid_empty_calls"] += 1
    stats["grid_min_excess_max"] = max(stats["grid_min_excess_max"],least-self.cpu*capacity)
    if getattr(self.service,"_committing",False):
        stats["grid_empty_commits"] += 1
    return equal


def one(base,cell,stamp):
    original = runner.Service.assign
    def assign(self,shapes,commit):
        self._committing = commit
        try:
            return original(self,shapes,commit)
        finally:
            self._committing = False
    def save(path,record):
        if path.name=="run.json":
            record.update(erratum_sha256=digest(Path(__file__)),grid_outside_option="exact equal if infeasible")
        write_json(path,record)
    with patch.object(Contracts,"solve",solve),patch.object(runner.Service,"assign",assign), \
            patch.object(runner,"write_json",save):
        runner.one(base,cell,stamp)


def run(base,stamp,cell):
    target = base/"runs"/runner.name(cell)
    if target.exists():
        runner.run(base,stamp,cell)
        meta = read_json(target/"run.json")
        require(meta.get("erratum_sha256",digest(Path(__file__)))==digest(Path(__file__)),"Different erratum")
        return
    log = base/"logs"/(target.name+".resume.log")
    cmd = [sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),"--base",str(base),
           "--stamp",stamp,"--index",str(list(runner.cells()).index(cell))]
    with log.open("ab") as f:
        code = subprocess.run(cmd,env=runner.environment(),stdout=f,stderr=subprocess.STDOUT).returncode
    if code:
        print(log.read_bytes()[-1800:].decode(errors="replace"),flush=True)
        raise RuntimeError(target.name)
    info = read_json(target/"run.json")
    print(target.name,info["wall_seconds"],"grid fallbacks",info["ap_stats"].get("grid_empty_calls",0),flush=True)


def summarize(base):
    evidence = []
    for c in runner.cells():
        where = base/"runs"/runner.name(c)
        info = read_json(where/"run.json")
        stats = info["ap_stats"]
        skipped = read_json(where/"swap_events.json")
        require(all(x["unchanged"] and x["line"]==835 for x in skipped) and
                info["swap_exceptions"]==len(skipped),"Wrong native guard")
        if "erratum_sha256" in info:
            require(info["erratum_sha256"]==digest(Path(__file__)),"Erratum drift")
        evidence.append(dict(run=where.name,adapter="erratum_sha256" in info,
                             empty_calls=stats.get("grid_empty_calls",0),
                             empty_commits=stats.get("grid_empty_commits",0),
                             worst_minimum_excess=stats.get("grid_min_excess_max",0),
                             native_guard_skips=len(skipped)))
    result = dict(freeze=digest(base/"freeze.json"),adapter_sha256=digest(Path(__file__)),
                  affected_runs=sum(r["empty_calls"]>0 for r in evidence),
                  calls=sum(r["empty_calls"] for r in evidence),commits=sum(r["empty_commits"] for r in evidence),
                  native_guard_skips=sum(r["native_guard_skips"] for r in evidence),runs=evidence)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=runner.BASE)
    p.add_argument("--workers",type=int,default=10)
    p.add_argument("--stamp")
    p.add_argument("--index",type=int)
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    base = args.base.resolve()
    if args.index is not None:
        return one(base,list(runner.cells())[args.index],args.stamp)
    path = base/"freeze.json"
    if not path.exists():
        require(not args.check,"Missing design")
        for d in ("runs","logs"):
            (base/d).mkdir(parents=True,exist_ok=True)
        (base/".gitignore").write_bytes(b"/runs/\n/logs/\n")
        write_json(path,runner.freeze(base,True))
    require(read_json(path)==runner.freeze(base),"Changed design")
    if not args.check:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(partial(run,base,digest(path)),runner.cells()))
    evidence = summarize(base)
    file = base/"solver_audit.json"
    if args.check:
        require(read_json(file)==evidence,"Audit changed")
    else:
        write_json(file,evidence)
    print("Runs with fallback",evidence["affected_runs"],"calls",evidence["calls"],"commits",evidence["commits"])


if __name__=="__main__":
    main()
