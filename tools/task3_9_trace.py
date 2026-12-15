"""Read-only instrumentation of actual Arena scheduling passes, searches and slot charges."""
from collections import Counter
from contextlib import contextmanager
from functools import wraps
import gzip
import json
from unittest.mock import patch

import task2_9_simulate as execution


def observe(engine, stream):
    import scheduler as native
    s = engine.scheduler
    ri = s.resource_interface
    aliases = {k: r["job"] for k, r in engine.records.items()}
    aliases[native.EMPTY_JOB_ID] = ""
    order = {k: tuple(row) for k,row in ri.get_crs_table().items()}
    limits = dict(global_eta=native.GLOBAL_ETA, local_eta=native.LOCAL_ETA,
                  upgrades=native.MAX_UPGRADE_STEP_NUM, restarts=native.MAX_RESTART_TRIAL_NUM,
                  tune=[engine.tune(n) for n in (1,2,4,8,16)])
    if limits != dict(global_eta=4096,local_eta=256,upgrades=10,restarts=100,tune=[10,20,40,40,40]):
        raise ValueError("Unexpected scheduling configuration")
    phases, stack = [], []
    loops = 0

    def slots(table):
        result = {}
        for node, ids in order.items():
            row = table.get(node)
            owners = []
            for gid in ids:
                slot = row[gid]
                owner = aliases[slot["used_job_id"]]
                if slot["status"] != (native.USED_STATUS if owner else native.IDLE_STATUS):
                    raise ValueError("Unresolved temporary slot at decision boundary")
                owners.append(owner)
            result[engine.capacity[node][1]] = owners
        return result

    def wrap_phase(label, method):
        @wraps(method)
        def run(*args, **kwargs):
            stats = Counter()
            phases.append(dict(name=label, counts=stats))
            stack.append(stats)
            try:
                return method(*args, **kwargs)
            finally:
                stack.pop()
        return run

    for name in ("_fit_new_jobs","_pending_jobs_restart_trial","_introspective_migration_search",
                 "_running_jobs_upgrade_trial","_eliminate_unnecessary_suspend_resume"):
        setattr(s, name, wrap_phase(name, getattr(s, name)))

    bounds, search = s._get_migration_num_bound, s._migration_search_internal
    bubble, commit = s._rhd_bubble_migration, ri.apply_sched
    parse = s._parse_crs_table_change

    def budget(job_list):
        g, loc = bounds(job_list)
        if g != limits["global_eta"] or any(value != limits["local_eta"] for value in loc.values()):
            raise ValueError("Changed RHD budget")
        stack[-1]["resets"] += 1
        return g, loc

    def rhd(*args, **kwargs):
        nonlocal loops
        loops += 1
        return bubble(*args, **kwargs)

    def inspect(target_job, crs_table, global_mgrt_num, local_mgrt_num):
        start = loops
        result = search(target_job,crs_table,global_mgrt_num,local_mgrt_num)
        g, l, remain, n = global_mgrt_num, local_mgrt_num, result[4], loops-start
        if not (0 <= remain <= g <= limits["global_eta"] and
                0 <= n <= min(g,l) and 0 <= l <= limits["local_eta"]):
            raise ValueError("Out of range native RHD search")
        t = stack[-1]
        t["searches"] += 1
        t["iterations"] += n
        t["peak_iterations"] = max(t["peak_iterations"],n)
        t["peak_pass_debit"] = max(t["peak_pass_debit"],limits["global_eta"]-remain)
        return result

    def apply(crs_table):
        if stack:
            stack[-1]["commits"] += 1
        return commit(crs_table)

    def change(prev_crs_table, new_crs_table, *args, **kwargs):
        changed = parse(prev_crs_table,new_crs_table,*args,**kwargs)
        if kwargs.get("quiet_mode"):
            entry = dict(round=engine.round, limits=limits, phases=phases, before=slots(prev_crs_table),
                         after=slots(new_crs_table), changed=sorted(aliases[k] for k in changed))
            print(json.dumps(entry, separators=(",",":")),file=stream)
            phases.clear()
        return changed

    s._get_migration_num_bound, s._migration_search_internal = budget, inspect
    s._rhd_bubble_migration, ri.apply_sched, s._parse_crs_table_change = rhd, apply, change


@contextmanager
def capture(out, policy=None):
    """Run one 3.7 worker, after acceleration and host-executor installation."""
    original = execution.Execution.install
    out = out.resolve()
    handles = []

    def install(self, native):
        original(self,native)
        if native or handles:
            raise ValueError("Expected a single host-constrained simulation")
        stream = gzip.open(out/"slots.jsonl.gz","xt",compresslevel=2,encoding="utf8")
        handles.append(stream)
        observe(self,stream)
        if policy is not None:
            policy(self)
    try:
        with patch.object(execution.Execution,"install",install):
            yield
        if len(handles)!=1:
            raise ValueError("Missing Arena hook")
    finally:
        for stream in handles:
            stream.close()
