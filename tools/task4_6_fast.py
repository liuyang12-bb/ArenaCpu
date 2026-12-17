"""Process-local, policy-independent acceleration of the pinned Arena replay.

Install after the 3.0 indexes and before policy/trace wrappers. Only immutable
native GPU queries are memoized. In particular the outer joint policy still
computes its job-dependent score at every call. No search result is reused.
"""


def install(engine):
    import scheduler as arena
    s = engine.scheduler
    if s.enable_ddl or s.is_runtime or s._dummy_test or not s._sched_with_opt:
        raise ValueError("Expected standard offline optimal-profile replay")
    if not hasattr(s.resource_interface.get_crs_table(), "positions"):
        raise ValueError("Expected IndexedCRS")
    raw_ids = s._get_run_job_ids
    raw_shrink = s._shrink_one_job_and_migration_search
    raw_htc = s._htc_one_job_and_migration_search
    raw_delta = s._get_delta_thr
    raw_feasible = s._is_alloc_feasible
    raw_stat = s._get_job_rt_stat
    raw_sort = s._sort_partial_occ_nodes
    raw_bubble = s._rhd_bubble_migration
    kinds = {n: node.gpu_type for n, node in s.resource_interface.node_pool.items()}
    db = s.db_querier
    dcache, fcache = {}, {}

    def stat(job_id, crs_table, overwrite_job=None):
        # Already placed: IndexedCRS is the source of truth, even for an
        # overwritten job. Only unplaced jobs need a registry/quota lookup.
        uid = overwrite_job.uuid if overwrite_job else job_id
        if crs_table.dirty:
            crs_table.refresh()
        nodes = crs_table.positions.get(uid)
        if not nodes:
            return raw_stat(job_id, crs_table, overwrite_job)
        n = len(nodes)
        count = (crs_table.counts[nodes[0]][uid] if n == 1 else
                 sum(crs_table.counts[node][uid] for node in nodes))
        assert count > 0 and (count & (count - 1)) == 0
        return kinds[nodes[0]], count, [count // n] * n, list(nodes)

    # Lines 1577-1598: fewer than two partially filled nodes means zero
    # pairs. The immediate re-sort at line 1736 then has identical inputs.
    # Keep every RHD iteration (including the trace debit), and reuse only
    # this specific stable sort. All nonempty pairings run unmodified.
    last_table = last_gpu = last_width = last_result = None
    unchanged = False

    def partial(crs_table, gpu_type, gpu_num):
        nonlocal last_table, last_gpu, last_width, last_result, unchanged
        if (unchanged and last_table is crs_table and not crs_table.dirty
                and last_gpu == gpu_type and last_width == gpu_num):
            unchanged = False
            return last_result
        unchanged = False
        last_table, last_gpu, last_width = crs_table, gpu_type, gpu_num
        last_result = raw_sort(crs_table, gpu_type, gpu_num)
        return last_result

    def bubble(node_bubble_num_list, crs_table, node_cap):
        nonlocal unchanged
        if (len(node_bubble_num_list) < 2 and last_table is crs_table
                and last_result[0] is node_bubble_num_list and not crs_table.dirty):
            unchanged = True
            return crs_table
        unchanged = False
        return raw_bubble(node_bubble_num_list, crs_table, node_cap)

    # scheduler.py:149-272. Keep the exact native result, including either
    # infeasibility sentinel, and the native query/oom counter increments.
    def delta(target_job, new_gpu_type, new_gpu_num, new_locality, prev_gpu_type=None,
              prev_gpu_num=None, prev_locality=None, query_with_opt=False):
        key = (target_job.model_name, target_job.batch_size, new_gpu_type,
               new_gpu_num, tuple(new_locality), prev_gpu_type, prev_gpu_num,
               tuple(prev_locality) if prev_locality is not None else None, query_with_opt)
        hit = dcache.get(key)
        if hit is None:
            count, oom = db._all_event_count, db._oom_event_count
            result = raw_delta(target_job, new_gpu_type, new_gpu_num, new_locality,
                               prev_gpu_type, prev_gpu_num, prev_locality, query_with_opt)
            dcache[key] = result, db._all_event_count - count, db._oom_event_count - oom
            return result
        result, count, oom = hit
        db._all_event_count += count
        db._oom_event_count += oom
        return result

    def feasible(target_job, gpu_type, locality, force_opt=False):
        key = target_job.model_name, target_job.batch_size, gpu_type, tuple(locality), force_opt
        hit = fcache.get(key)
        if hit is None:
            count, oom = db._all_event_count, db._oom_event_count
            result = raw_feasible(target_job, gpu_type, locality, force_opt)
            fcache[key] = result, db._all_event_count - count, db._oom_event_count - oom
            return result
        result, count, oom = hit
        db._all_event_count += count
        db._oom_event_count += oom
        return result

    # The two consumers in _job_downgrade_search (2463,2526) only inspect one
    # GPU type per call. Defer the scan until that type is known. Within it,
    # preserve node and slot order and distinguish USED from recolored slots.
    class Candidates:
        __slots__ = ("job", "table")

        def __init__(self, target_job, crs_table):
            self.job, self.table = target_job, crs_table

        def __iter__(self):
            return iter(raw_ids(self.job, self.table))

        def select(self, gpu, lower, upper):
            t = self.table
            if t.dirty:
                t.refresh()
            seen, answer = set(), []
            if lower <= upper:
                for node in t.by_type.get(gpu, ()):
                    for slot in t.get(node).values():
                        uid = slot["used_job_id"]
                        if slot["status"] != arena.USED_STATUS or uid in seen:
                            continue
                        seen.add(uid)
                        places = t.positions[uid]
                        width = (t.counts[node][uid] if len(places) == 1 else
                                 sum(t.counts[n][uid] for n in places))
                        if lower <= width <= upper:
                            if s.prepend_profile_overhead and s.get_job_by_uuid(uid).profile_time_budget > 0:
                                continue
                            answer.append(uid)
            # The target is special: shrink reads its current BFS quota,
            # HTC may resolve the original job again. Keep both checks native.
            assert self.job.uuid not in seen
            answer.append(self.job.uuid)
            return answer

    def shrink(_target_job, cur_gpu_type, cand_job_id_list, crs_table, gain,
               global_mgrt_num, local_mgrt_num):
        if isinstance(cand_job_id_list, Candidates):
            # Lines 2073-2111 skip width one before scoring. Dropping these
            # cannot change the maximum for any job eligible to shrink.
            cand_job_id_list = cand_job_id_list.select(cur_gpu_type, 2, float("inf"))
        return raw_shrink(_target_job, cur_gpu_type, cand_job_id_list, crs_table, gain,
                          global_mgrt_num, local_mgrt_num)

    def htc(_target_job, cand_job_id_list, crs_table, gain, global_mgrt_num, local_mgrt_num):
        if isinstance(cand_job_id_list, Candidates):
            # Lines 2239-2267 clone jobs before checking type and sufficiency.
            # No other type with enough free slots implies no trial or debit.
            gpu = s._get_job_rt_stat(_target_job.uuid, crs_table, _target_job)[0]
            limit = max((crs_table.totals.get(g, 0) for g in s.supported_gpu_types
                         if g != gpu), default=0)
            cand_job_id_list = cand_job_id_list.select(gpu, 1, limit)
        return raw_htc(_target_job, cand_job_id_list, crs_table, gain,
                       global_mgrt_num, local_mgrt_num)

    s._get_delta_thr = delta
    s._is_alloc_feasible = feasible
    s._get_job_rt_stat = stat
    s._sort_partial_occ_nodes = partial
    s._rhd_bubble_migration = bubble
    s._get_run_job_ids = Candidates
    s._shrink_one_job_and_migration_search = shrink
    s._htc_one_job_and_migration_search = htc
