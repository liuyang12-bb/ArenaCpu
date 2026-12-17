"""Factor switches only. Keep the frozen 4.6 throughput executor for every arm."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch
from task3_8_plan import device
from task4_3_order_only import Native
from task4_4_host import install as fix_quotas
import task4_6_model as relative

FIXED = {"S2":"no_host", "S3":"no_host", "S4":"no_cache", "S5":"no_cpu"}


@contextmanager
def install(c, nodes, rates):
    with ExitStack() as stack:
        history = stack.enter_context(relative.install(c.group,nodes,rates))
        if c.policy in FIXED:
            stack.enter_context(fix_quotas(FIXED[c.policy]))
        if c.policy == "S2":
            # This factor only feeds GPU action utilities and the bridge's nominal rate.
            # Execution and queue priority query the genuine HostModel directly.
            stack.enter_context(patch.object(relative,"factor",lambda host,rec:1.0))
        yield history


def build(c,engine,nodes,rates,out):
    cls = Native if c.policy in ("S0","S1") else relative.RelativeAdaptive
    policy = cls(engine,"balance",nodes,rates,out)
    if c.policy == "S2":
        # Limit the unit-response table to the target planner. Its choices, packing,
        # weights and tie order stay fixed. No synthetic rate enters the executor.
        original = policy.planner.catalog
        table = {t:dict(v,fractions=[[1.0]*len(row) for row in v["fractions"]])
                 for t,v in original["templates"].items()}
        policy.planner.catalog = dict(original, templates=table)
        # Both fit preview and pair preview call this one distinct predictor.
        assert policy.predictor is not engine.host
        policy.predictor.limit = lambda record,allocations:float("inf")
    # S3 through S6 already score exactly this way in RelativeAdaptive. S1
    # would otherwise use the old request anchor, S2 its GPU-only utility.
    if c.policy in ("S1","S2"):
        host = engine.host
        capacities = dict(nodes.values())
        i = host.catalog["cpu_per_gpu"].index(host.cpu)
        j = host.catalog["ram_gb_per_gpu"].index(host.ram)
        speeds = {}
        for uid,r in engine.records.items():
            table = rates[r["model_key"]]
            top = max(table[key][0] for g,w in capacities.items() if (key:=device(g,1,w)) in table)
            speeds[uid] = top*host.catalog["templates"][r["template"]]["fractions"][i][j]
        def priority(job):
            r = engine.records[job.uuid]
            return r["remaining_iterations"]*r["batch"]/speeds[job.uuid]
        policy.priority = priority
    return policy
