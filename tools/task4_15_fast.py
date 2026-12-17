"""Process-local accelerations for the frozen Task 4.13 Crius simulation.

Install after task4_6_fast and before the slot observer. Only executed RHD
calls enter that observer. Empty iterations omitted here are counted separately.
"""
from hashlib import sha256
from pathlib import Path
from textwrap import dedent
from types import MethodType
import inspect


SCHEDULER_SHA = "e1c19a5063b2bce31516e11e2d65685f8d5098f4c5558568ba16a2299b0b3ba6"


def _skip_empty_rhd(s, stats):
    """Collapse the fixed point of the RHD loop in the verified source only.

    A step on fewer than two partial nodes performs zero pair operations.
    Re-sorting the unchanged table yields the same ordered lists. Both direct
    placement tests have already failed at the initial or preceding check.
    Preserve the virtual count, the relaxed trial, the migrated flag, and the
    original distinction between failed attempts and charged successful moves.
    """
    method = s._migration_search_internal
    path = Path(inspect.getfile(method))
    if sha256(path.read_bytes()).hexdigest() != SCHEDULER_SHA or method.__self__ is not s:
        raise ValueError("Unexpected Arena migration implementation")
    original = dedent(inspect.getsource(method))
    marker = "    while mgrt_cnt < mgrt_upper_bnd:\n"
    if original.count(marker) != 1 or "_rhd_bubble_migration(" not in original:
        raise ValueError("Unexpected RHD loop")
    guard = (
        "        if len(node_bubble_num_list) < 2:\n"
        "            _empty_stats['rhd_fixed_points'] += 1\n"
        "            _empty_stats['rhd_empty_iterations_skipped'] += mgrt_upper_bnd - mgrt_cnt\n"
        "            mgrt_cnt = mgrt_upper_bnd\n"
        "            break\n"
    )
    # Compile just the verified method into a private namespace. The original
    # module, scheduler class and working tree stay unchanged.
    namespace = dict(method.__func__.__globals__, _empty_stats=stats)
    src = original.replace(marker, marker + guard)
    exec(compile(src, "<task4_15_empty_rhd>", "exec"), namespace)
    s._migration_search_internal = MethodType(namespace[method.__name__], s)


def _cache_failures(engine, stats):
    """Reuse only failed native admission BFS searches with identical inputs.

    In this mode the candidate generator scores GPU table throughput alone.
    No remaining work, template, deadline or queue priority is consulted. An
    unplaced target appears last in the ordered candidate list and can be
    renamed without affecting an empty result. No returned placement is cached.
    """
    s = engine.scheduler
    search = s._job_downgrade_search
    delta, feasible = s._get_delta_thr, s._is_alloc_feasible
    previous = None
    failed = set()

    def downgrade(target_job, crs_table, iter_num, global_mgrt_num, local_mgrt_num):
        nonlocal previous
        if s._get_delta_thr is not delta or s._is_alloc_feasible is not feasible:
            raise ValueError("Cannot memoize job-dependent GPU scoring")
        if (target_job.is_blocker or target_job.is_opportunism or
                crs_table.locations(target_job.uuid) or target_job.resource_alloc is not None):
            stats["bfs_bypass"] += 1
            return search(target_job, crs_table, iter_num, global_mgrt_num, local_mgrt_num)

        # Slot order matters for tie-breaking. Node and slot keys are fixed by
        # IndexedCRS. Invalidate even within the same round on any slot change.
        state = (engine.round, len(s.running_job_queue), s.disable_htc, s.disable_scaling,
                 tuple((slot["status"], slot["used_job_id"])
                       for row in crs_table.values() for slot in row.values()))
        if previous != state:
            failed.clear()
            previous = state
        q = target_job.resource_quota
        key = (target_job.model_name, target_job.batch_size, target_job.status,
               q.gpu_type, q.gpu_num, tuple(q.locality), iter_num, global_mgrt_num, local_mgrt_num)
        if key in failed:
            stats["bfs_failure_hits"] += 1
            return False, []
        stats["bfs_evaluated"] += 1
        outcome = search(target_job, crs_table, iter_num, global_mgrt_num, local_mgrt_num)
        if outcome == (False, []):
            failed.add(key)
        return outcome

    s._job_downgrade_search = downgrade


def install(engine, native: bool):
    """Enable the failed-BFS memo only for an unmodified GPU decision policy."""
    s = engine.scheduler
    if (type(native) is not bool or s.enable_ddl or s.is_runtime or s._dummy_test
            or s.verbose or s.prepend_profile_overhead or not s._sched_with_opt):
        raise ValueError("Requires standard offline optimal-profile replay")
    stats = dict(native_failure_cache=native, rhd_fixed_points=0, rhd_empty_iterations_skipped=0,
                 bfs_failure_hits=0, bfs_evaluated=0, bfs_bypass=0)
    _skip_empty_rhd(s, stats)
    if native:
        _cache_failures(engine, stats)
    return stats
