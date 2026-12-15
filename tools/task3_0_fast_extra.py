"""Optional read-only traversal and snapshot acceleration after task3_0_fast."""


def install(sim):
    import scheduler as arena
    from utils import deepcopy_pickle

    sched = sim.scheduler
    if not hasattr(sched.resource_interface.get_crs_table(), "locations"):
        raise ValueError("Install task3_0_fast before task3_0_fast_extra")
    types = {n: node.gpu_type for n, node in sched.resource_interface.node_pool.items()}

    def run_ids(target_job, crs_table):
        # Iterate in the original node and slot order. A reserved opportunism
        # slot can have an owner but its status can be IDLE in a trial.
        result, seen = [], set()
        for row in crs_table.values():
            for slot in row.values():
                jid = slot["used_job_id"]
                if slot["status"] == arena.USED_STATUS and jid not in seen:
                    job = sched.get_job_by_uuid(jid)
                    if sched.prepend_profile_overhead and job.profile_time_budget > 0:
                        continue
                    seen.add(jid)
                    result.append(jid)
        assert target_job.uuid not in seen
        result.append(target_job.uuid)
        return result

    def clone(obj):
        # Match Job.__getstate__ / __setstate__ and copy both mutable fields.
        if type(obj) is not arena.Job:
            return deepcopy_pickle(obj)
        new = arena.Job.__new__(arena.Job)
        new.__setstate__(vars(obj))
        quota = arena.ResourceQuota.__new__(arena.ResourceQuota)
        quota.__setstate__(obj.resource_quota.__getstate__())
        new.resource_quota = quota
        if obj.resource_alloc is not None:
            new.resource_alloc = arena.Resources(
                {n: list(ids) for n, ids in obj.resource_alloc.node_to_gpu_table.items()})
        return new

    def stat(job_id, crs_table, overwrite_job=None):
        if overwrite_job:
            job, job_id = overwrite_job, overwrite_job.uuid
        else:
            job = sched.get_job_by_uuid(job_id)
        nodes = crs_table.locations(job_id)
        if nodes:
            gpu = types[nodes[0]]
            count = sum(crs_table.counts[n][job_id] for n in nodes)
            size = len(nodes)
        else:
            gpu, count = job.resource_quota.gpu_type, job.resource_quota.gpu_num
            size = max(1, count // arena.NODE_CAPACITY[gpu])
        assert arena.is_power_of(2, count)
        return gpu, count, [count // size] * size, list(nodes)

    parse = sched._parse_crs_table_change

    def compare(prev_crs_table, new_crs_table, *args, **kwargs):
        return parse(dict.copy(prev_crs_table), dict.copy(new_crs_table), *args, **kwargs)

    arena.deepcopy_pickle = clone
    sched._get_run_job_ids = run_ids
    sched._get_job_rt_stat = stat
    sched._parse_crs_table_change = compare
    sched._is_type_existed = lambda crs_table, gpu_type: gpu_type in crs_table.by_type
