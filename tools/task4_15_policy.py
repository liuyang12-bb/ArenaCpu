"""Controlled switches for the frozen ArenaCpu 4.13 scheduler, never the environment."""
from contextlib import ExitStack
from math import fsum
from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch

from task2_8_prepare import digest,read_json,write_json
from task2_9_analyze import topology
from task3_1_audit import require
from task3_3_audit import ORACLE
from task4_0_score import progress
from task4_5_queue import Launch
from task4_6_model import selection
from task4_9_model import key
from task4_10_policy import Service,POOLS
from task4_10_resume import solve
import task4_7_policy as arms
import task4_7_matrix as m
import task4_9_policy as policy
import task4_6_fast as fast
import task4_15_fast as accelerator

SWITCHES = dict(S0="",Q="Q",G="G",GQ="GQ",GQH="GQH",GQC="GQC",GQA="GQA",
                Fixed="GQHC",GQHA="GQHA",GQCA="GQCA",Joint="GQHCA",GHCA="GHCA",QCA="QCA")


class Conditional(Service):
    def __init__(self,e,rates,pool,bits):
        super().__init__(e,rates,pool,"Joint")
        self.optimize = "A" in bits
        self.aware = "C" in bits  # only node quota control in Service.assign
        self.predict_host = "H" in bits

    def nominal(self,mk,t,g,h,w,lock=None):
        if self.predict_host:
            return super().nominal(mk,t,g,h,w,lock)
        # Joint uses this single interface for compact LP offers and marginal GPU utilities.
        self.stats["gpu_only_prices"] += 1
        return self.model.rates[mk][key(g,h,w)][0]

    def assign(self,shapes,commit):
        require(commit or self.predict_host,"Host prediction leaked into a GPU-only preview")
        self._committing = commit
        try:
            return super().assign(shapes,commit)
        finally:
            self._committing = False


def gpu_layout(p,table,removed=()):
    """Price the same physical slots and fees as 4.9 layout without any CPU or AP prediction."""
    table.refresh()
    result = {}
    p.ap.stats["gpu_only_previews"] += 1
    for uid,ns in table.positions.items():
        if uid in removed or uid not in p.values:
            continue
        gpu = p.ri.node_pool[ns[0]].gpu_type
        widths = [table.counts[n][uid] for n in ns]
        changed = any(p.prior_slots[n][gid]!=uid for n in ns for gid,slot in table.get(n).items()
                      if slot["used_job_id"]==uid)
        mk = p.e.records[uid]["model_key"]
        dk = key(gpu,len(ns),widths[0])
        if min(widths)!=max(widths) or dk not in p.rates[mk]:
            return None
        top,left,_,_ = p.values[uid]
        result[uid] = (left,top,p.rates[mk][dk][0],p.e.tune(sum(widths)) if changed else 0)
    return result


def gpu_preview(p,table,removed):
    values = gpu_layout(p,table,removed)
    return None if values is None else fsum(progress(*x) for x in values.values())


def run(parent,base,cell,stamp):
    import task3_7_run as runner
    import task3_9_trace as recorder
    import task2_9_simulate as execution
    import task4_0_policy as fit
    import task4_2_exchange as exchange
    scene,group,seed,arm = cell
    bits = SWITCHES[arm]
    gpu,short,host,cpu,ap = (flag in bits for flag in "GQHCA")
    require(not host or gpu,"H modifies the improved GPU controller")
    c = m.Cell("holdout",group,"balanced",seed,"S4" if gpu else ("S1" if short else "S0"))
    frozen = read_json(parent/"freeze.json")
    src,labels = m.source(parent,c),m.level_path(parent,c)
    require(frozen["levels"][labels.name]==digest(labels) and frozen["scene"]==scene and
            frozen["route"]=="ends","Changed workload")
    name = "_".join(map(str,cell))
    target = base/"runs"/name
    require(not target.exists(),"Existing output")
    out = Path(mkdtemp(dir=base/"logs",prefix=name+"_"))
    nodes = topology(src/m.hold.SPEC)
    rates = selection(group,read_json(ORACLE/"gpu_rates.json"))
    initial,period = m.levels(parent,c),frozen["periods"][c.scenario]
    mode = "short" if short else "fifo"
    observe = recorder.observe
    controllers = []

    def assemble(engine,stream):
        fast.install(engine)
        opt = accelerator.install(engine,native=not gpu)
        service = engine.ap_service = Conditional(engine,rates,frozen["pool"],bits)
        require(service.model.ratio==frozen["beta"]/6 and
                {k:list(v) for k,v in service.model.clock.items()}==frozen["dp_service"],"Loader drift")
        # Use S1's exact short score on native GPU decisions. With G, 4.6 Bridge.start
        # already supplies the same raw best single-card rate multiplied by F(6,62.5).
        algorithm = policy.Joint(engine,nodes,rates,out) if gpu else arms.build(c,engine,nodes,rates,out)
        ctrl = Launch(engine,initial,period,mode,algorithm)
        ctrl.install()
        observe(engine,stream)
        algorithm.install()
        controllers.append((ctrl,service,opt))

    legacy = m.hold.Cell(30,3,6,False,seed,"share")
    with ExitStack() as stack:
        history = stack.enter_context(arms.install(c,nodes,rates))
        stack.enter_context(patch.dict(POOLS,frozen["pools"]))
        for obj,method,replacement in ((runner.matrix,"folder",lambda *_:out),
              (runner.matrix,"inputs",lambda *_:src),(recorder,"observe",assemble),
              (execution.Execution,"snapshot",policy.snapshot),(policy.Contracts,"solve",solve),
              (fit,"preview",policy.preview if host else gpu_preview),
              (exchange,"layout",policy.layout if host else gpu_layout)):
            stack.enter_context(patch.object(obj,method,replacement))
        stack.enter_context(recorder.capture(out))
        runner.replay(parent,m.ARENA,legacy,digest(parent/"freeze.json"))
    (ctrl,service,opt), = controllers
    info = read_json(out/"run.json")
    if gpu:
        write_json(out/"bridge.json",ctrl.policy.close())
        info.update(policy="balance",bridge_sha256=digest(out/"bridge.json"),
                    targets_sha256=digest(out/"targets.jsonl.gz"))
    write_json(out/"queues.json",ctrl.events)
    require(history["direct"]>0 and (group=="B" or not history["fallback"]),"Lookup policy broken")
    stats = service.stats
    require((not gpu or host or stats["gpu_only_prices"]>0) and
            (host or not stats["forecast_knapsacks"]) and (cpu or not stats["active_node_contracts"]),
            "Switch mismatch")
    info.update(scene=scene,panel="datamix",workload="datamix",group=group,stage="task4_15",arm=arm,
                protocol_sha256=stamp,switches=bits,variant=arm,supply=1.0,active_cpu=cpu,
                execution_policy="active" if cpu else "share",move_ram=False,active_cache=False,
                direct_only=group=="D",host_response="min_relative_and_budgeted_input",extra_indexes=True,
                mq_scenario=c.scenario,mq_period=period,uncached_db_queries=dict(history),queue_mode=mode,
                levels_sha256=digest(labels),queues_sha256=digest(out/"queues.json"),
                slots_sha256=digest(out/"slots.jsonl.gz"),ap_stats=dict(stats),acceleration=opt,
                ap_selected=ap,ap_forecast=host and ap,host_aware=host,improved_gpu=gpu,
                loader_per_gpu=frozen["beta"],loader_ratio=frozen["beta"]/6,pool=frozen["pool"],
                sensitive_pct=75.,route="ends",read_mapping=["ends","pdt"],
                ap_source="estimate_ratios",eligible_layouts="direct" if group=="D" else "native")
    write_json(out/"run.json",info)
    write_json(out/"complete.json",dict(files={p.name:digest(p) for p in out.iterdir() if p.is_file()},
        protocol_sha256=stamp,freeze_sha256=digest(parent/"freeze.json")))
    out.rename(target)
