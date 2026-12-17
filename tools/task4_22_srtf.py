"""Matched SRTF-Tune and SRTF-Share on the Task 4.14 event loop.

SRTF uses estimated remaining service, not remaining GPU-seconds. Fix width
at the user's request. For heterogeneous pools, choose the fastest feasible
ideal-rate type; prefer keeping the current device on ties. Share the same
packing and forecast between arms. Only the host grant function differs.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import task4_14_replay as sim
import task4_21a as philly
from task4_22_arena import SOURCES, ORDER, BASE, name, design as reference
from task4_22_tune import profile, tune_assign
from task4_7_matrix import code
from task2_8_prepare import digest,read_json,write_json
from task3_1_audit import require

FROZEN = BASE/"srtf_protocol.json"
ARMS = ("SRTF-Tune","SRTF-Share")
old_inputs = sim.inputs


def design():
    ref = reference()
    more = ("task4_14_allocate","task4_14_replay","task4_21a","task4_20_audit","task4_22_srtf")
    return dict(stage="task4_22",arms=list(ARMS),code=ref["code"]|code(more),
                sources=ref["sources"],cells=[[s,g,i,a] for s,g,i,_ in ref["cells"] for a in ARMS],
                jobs=320,period=300,route="ends",gpu="fixed width, highest ideal speed compatible pool",
                priority="estimated service seconds left using last grant or fastest feasible ideal on first offer",
                placement="compact, descending width, admit by SRTF, minimize new slots subject to host fit",
                ap="GPU first",tune="ideal/self/peer at installed fair share",share="per occupied card",
                costs="min(10n,40) on physical slot acquisition",paired_draws=5000)


def inputs(scene,group,seed):
    if scene in philly.FAMILIES:
        return philly.inputs(scene,group,seed)
    if scene!="w90-quad-250":
        return old_inputs(scene,group,seed)
    jobs,nodes,rates,old,meta=old_inputs("w90-quad-125",group,seed)
    base=SOURCES[scene]
    frozen=read_json(base/"freeze.json")
    require(all(old[k]==frozen[k] for k in ("inputs","levels","route","oracle","dp_service","pools"))
            and frozen["beta"]==.25 and old["beta"]==.125, "Unpaired loading experiment")
    return jobs,nodes,rates,frozen,meta


class Planner:
    def __init__(self,active,nodes,rates,jobs,service):
        require(not active and not service.optimize,"Unexpected AP option")
        self.service = service
        self.sizes = dict(nodes.values())
        self.nodes = nodes
        self.pools = {g:[n for n,(k,_) in nodes.items() if g==k] for g in self.sizes}
        self.inventory = {}
        for j in jobs.values():
            mk,t,n = key = j["model_key"],j["template"],j["requested_gpus"]
            if key in self.inventory:
                continue
            menu = self.inventory[key] = {}
            for g,size in self.sizes.items():
                w = min(n,size)
                if sim.device(g,n,size) not in rates[mk] or n%w:
                    continue
                demand,fair,top,base = profile(service.model,mk,t,g,n//w,w,size)
                menu[g] = top,demand,fair
            require(menu,"Missing fixed-width offer")

    def schedule(self,ready,prev,table,caps):
        grants = {}
        priority = []
        for j in ready:
            k,n = j["job"],j["requested_gpus"]
            opts = self.inventory[j["model_key"],j["template"],n]
            rate = j.get("rate_iterations_per_s")
            if not rate:
                rate = max(x[0] for x in opts.values())/j["batch"]
            priority.append((j["remaining_iterations"]/rate,j["arrive_round"],k,n,opts))
        left = caps.copy()
        for _,_,k,n,opts in sorted(priority):
            feasible = [g for g in opts if left[g]>=n]
            if not feasible:
                continue
            g=max(feasible,key=lambda g:(opts[g][0],prev.get(k)==(g,n)))
            grants[k]=(g,n,opts[g][1],opts[g][2])
            left[g]-=n
            if not any(left.values()):
                break
        self.service.tune_order = {k:i for i,k in enumerate(grants)}
        return self.pack(grants,table)

    def pack(self,grants,table):
        # Descending powers of two guarantee compact packability within a pool.
        # Use a preference for hosts that can fit the desired CPU and cache.
        result = {n:[""]*size for n,(_,size) in self.nodes.items()}
        budget = {n:[size*6,size*62.5] for n,(_,size) in self.nodes.items()}
        old = defaultdict(set)
        for n,row in table.items():
            for index,owner in enumerate(row):
                if owner:
                    old[owner].add((n,index))
        for k in sorted(grants,key=lambda a:-grants[a][1]):
            g,n,ideal,fair = grants[k]
            w = min(n,self.sizes[g])
            def cost(h):
                free = result[h].count("")
                keep = sum((h,i) in old[k] and not v for i,v in enumerate(result[h]))
                return (budget[h][0]<ideal[0] or budget[h][1]<ideal[1],-keep,free,h)
            # A multiple of w stays free on every eligible host.
            options = [h for h in self.pools[g] if result[h].count("")>=w]
            if len(options)<n//w:
                raise ValueError("Fragmented grant")
            hosts = sorted(options,key=cost)[:n//w]
            pair = ideal if all(not cost(h)[0] for h in hosts) else fair
            for h in hosts:
                available=[i for i,v in enumerate(result[h]) if not v]
                available.sort(key=lambda i:(h,i) not in old[k])
                for i in available[:w]:
                    result[h][i]=k
                for d in (0,1):
                    budget[h][d]-=pair[d]
        return result


def choose(arm,ready,prev,nodes,table,offers,caps):
    return offers.schedule(ready,prev,table,caps)


class Tuned(sim.Service):
    assign = tune_assign


def run(cell,stamp):
    scene,group,seed,arm=cell
    start=perf_counter()
    path=BASE/"runs"/name(cell)
    policy=Tuned if arm=="SRTF-Tune" else sim.Service
    if not path.exists():
        with (TemporaryDirectory(dir=BASE/"logs") as tmp,patch.object(sim,"inputs",inputs),
              patch.object(sim,"Service",policy),patch.object(sim,"choose",choose),
              patch.object(sim,"make_offers",Planner)):
            out=path.__class__(tmp)/"new"
            out.mkdir()
            manifest=sim.simulate(cell,out)
            tune=arm=="SRTF-Tune"
            require(bool(manifest["ap_stats"].get("tune_job_rounds"))==tune,"Incorrect allocator")
            manifest.update(stage="task4_22",active_cpu=tune,active_cache=tune,move_ram=tune,
                            gpu_policy="SRTF fixed cards",host_policy="TUNE" if tune else "Share",
                            direct_only=group=="D",protocol_sha256=stamp,wall_seconds=perf_counter()-start,
                            freeze_sha256=digest(SOURCES[scene]/"freeze.json"))
            write_json(out/"run.json",manifest)
            write_json(out/"complete.json",dict(files={p.name:digest(p) for p in out.iterdir()},
                protocol_sha256=stamp,freeze_sha256=manifest["freeze_sha256"]))
            out.rename(path)
    r=read_json(path/"run.json")
    done=read_json(path/"complete.json")
    require(done["protocol_sha256"]==stamp==r["protocol_sha256"] and
            [r[k] for k in ("scene","group","seed","arm")]==cell and
            all(digest(path/f)==v for f,v in done["files"].items()),"Bad receipt")
    # Bound process-wide CPU-service caches to one replay.
    profile.cache_clear()
    from task4_10_policy import Model
    Model.choose.cache_clear()
    return name(cell),round(r["wall_seconds"],2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--test",action="store_true",help="Run first matching pair of the B main panel")
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    protocol=design()
    for d in ("logs","runs"):
        (BASE/d).mkdir(exist_ok=True,parents=True)
    if not FROZEN.exists() and not args.verify:
        write_json(FROZEN,protocol)
    require(protocol==read_json(FROZEN),"Protocol mismatch")
    stamp=digest(FROZEN)
    todo=[c for c in protocol["cells"] if not args.test or c[:3]==["w90-quad-125","B",53101]]
    if args.verify:
        require(all((BASE/"runs"/name(c)/"complete.json").exists() for c in todo),"Missing results")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        queued = [pool.submit(run,c,stamp) for c in todo]
        for i,f in enumerate(as_completed(queued),1):
            print(i,*f.result(),flush=True)
    require(read_json(FROZEN)==design(),"Protocol drift")


if __name__=="__main__":
    main()
