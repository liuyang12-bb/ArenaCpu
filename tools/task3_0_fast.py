"""Process-local data structure acceleration for the pinned Arena simulator.

The scheduler owns the search loops, comparisons, state transitions and tie
breaks.  Its CRS tables have a fixed key order and only two mutable scalar
fields per GPU.  Index them incrementally instead of scanning 1,280 slots
for each candidate.  No upstream source file is edited.
"""

from collections import defaultdict


class _Slot(dict):
    __slots__ = ("node", "dirty")

    def __setitem__(self, key, value):
        if self[key] != value:
            self.dirty.add(self.node)
            dict.__setitem__(self, key, value)


class IndexedCRS(dict):
    """Ordered node table. Arena writes via table[nid][gid][field] only.

    items()/get() expose rows for read-only observers. Subscription detaches
    the row and tracks subsequent field assignments even via retained slots.
    """

    def __init__(self, source, idle="IDLE", empty=""):
        super().__init__(source)
        self.idle, self.empty = idle, empty
        self.order = {node: i for i, node in enumerate(self)}
        self.by_type = defaultdict(list)
        self.counts, self.positions, self.free = {}, {}, {}
        self.totals = defaultdict(int)
        self.owned = set()
        self.dirty = set(self)
        for node, row in self.items():
            self.by_type[next(iter(row.values()))["type"]].append(node)
        self.refresh()

    def __getitem__(self, node):
        row = self.get(node)
        if node not in self.owned:
            if row is None:
                raise KeyError(node)
            row = {gpu: _Slot(slot) for gpu, slot in row.items()}
            for slot in row.values():
                slot.node, slot.dirty = node, self.dirty
            self[node] = row
            self.owned.add(node)
        return row

    def refresh(self):
        for node in self.dirty:
            row = self.get(node)
            old = self.counts.get(node, {})
            free, new = 0, {}
            for slot in row.values():
                free += slot["status"] == self.idle
                job = slot["used_job_id"]
                if job != self.empty:
                    new[job] = new.get(job, 0) + 1
            gpu = slot["type"]
            self.totals[gpu] += free - self.free.get(node, 0)
            self.free[node] = free
            if new != old:
                for job in old.keys() - new.keys():
                    places = tuple(n for n in self.positions[job] if n != node)
                    if places:
                        self.positions[job] = places
                    else:
                        del self.positions[job]
                for job in new.keys() - old.keys():
                    places = self.positions.get(job, ()) + (node,)
                    self.positions[job] = tuple(sorted(places, key=self.order.get))
            self.counts[node] = new
        self.dirty.clear()

    def locations(self, job):
        if self.dirty:
            self.refresh()
        if job == self.empty:
            return tuple(n for n in self if any(slot["used_job_id"] == job for slot in self.get(n).values()))
        return self.positions.get(job, ())

    def fork(self):
        if self.dirty:
            self.refresh()
        other = IndexedCRS.__new__(IndexedCRS)
        dict.update(other, self)
        other.idle, other.empty = self.idle, self.empty
        other.order, other.by_type = self.order, self.by_type
        other.owned, other.dirty = set(), set()
        for node in self.owned:
            other[node] = {gpu: slot.copy() for gpu, slot in self.get(node).items()}
        other.counts, other.positions = self.counts.copy(), self.positions.copy()
        other.free, other.totals = self.free.copy(), self.totals.copy()
        return other


def install(sim):
    """Call once per simulation after constructing the Crius simulator."""
    import scheduler as arena
    from utils import deepcopy

    sched = sim.scheduler
    if sched.is_runtime or not sched._sched_with_opt:
        raise ValueError("Task 3.0 acceleration expects simulated Crius with --sched_with_opt")
    ri = sched.resource_interface
    raw_get, raw_apply = ri.get_crs_table, ri.apply_sched
    current = IndexedCRS(raw_get(), arena.IDLE_STATUS, arena.EMPTY_JOB_ID)
    gpu_types = {n: node.gpu_type for n, node in ri.node_pool.items()}

    def get():
        return current.fork()

    def apply(crs_table):
        nonlocal current
        # The official writer only reads the table. A plain shallow mapping
        # avoids detaching every row during its full-cluster traversal.
        raw_apply(dict.copy(crs_table))
        current = crs_table.fork()

    def gpu_type(job_id, crs_table):
        places = crs_table.locations(job_id)
        return gpu_types[places[0]] if places else None

    def cards(job_id, crs_table):
        places = crs_table.locations(job_id)
        if job_id == arena.EMPTY_JOB_ID:
            return sum(x["used_job_id"] == job_id for n in places for x in crs_table.get(n).values())
        return sum(crs_table.counts[n][job_id] for n in places)

    def clear(job_id, crs_table):
        places = crs_table.locations(job_id)
        for n in places:
            for slot in crs_table[n].values():
                if slot["used_job_id"] == job_id:
                    slot["status"] = arena.IDLE_STATUS
                    slot["used_job_id"] = arena.EMPTY_JOB_ID
        return bool(places)

    def sufficient(crs_table, gpu_type, gpu_num):
        if crs_table.dirty:
            crs_table.refresh()
        return crs_table.totals.get(gpu_type, 0) >= max(gpu_num, 1)

    def partial(crs_table, gpu_type, gpu_num):
        if crs_table.dirty:
            crs_table.refresh()
        cap = arena.NODE_CAPACITY[gpu_type]
        occupied, empty = [], []
        for n in crs_table.by_type.get(gpu_type, ()):
            free = crs_table.free[n]
            if free == cap:
                empty.append(n)
            elif 0 < free < cap:
                occupied.append([n, free])
        occupied.sort(key=lambda pair: pair[1], reverse=True)
        for index, (_, free) in enumerate(occupied):
            gpu_num -= free
            if gpu_num <= 0:
                return occupied[:index + 1], empty
        return occupied, empty

    original_occ = sched._get_occ_resources

    def allocations(crs_table, job_id, print_option=True):
        if print_option:
            return original_occ(crs_table, job_id, print_option)
        return {n: [g for g, slot in crs_table.get(n).items() if slot["used_job_id"] == job_id]
                for n in crs_table.locations(job_id)}

    def update(crs_table):
        for job in sched.running_job_queue:
            mapping = allocations(crs_table, job.uuid, False)
            assert mapping
            kind = gpu_types[next(iter(mapping))]
            locality = [len(v) for v in mapping.values()]
            count = sum(locality)
            assert all(gpu_types[n] == kind for n in mapping)
            assert arena.FAKE_JOB_ID in str(job.uuid) or (
                len(set(locality)) == 1 and (count == 1 or count % 2 == 0))
            job.resource_quota = arena.ResourceQuota(job.uuid, count, kind, locality)
            job.update_resource_alloc(new_resources=arena.Resources(mapping))

    # The queried table is immutable in this experiment. Preserve both native
    # diagnostic counters and use native queries on every new configuration.
    db = sched.db_querier
    raw_query, cache = db.query_db, {}

    def query(query_cfgs, force_opt=False):
        if not query_cfgs.only_opt:
            return raw_query(query_cfgs, force_opt)
        key = tuple(vars(query_cfgs).values()) + (force_opt,)
        if key in cache:
            result, oom = cache[key]
            db._all_event_count += 1
            db._oom_event_count += oom
            return result
        before = db._oom_event_count
        result = raw_query(query_cfgs, force_opt)
        cache[key] = result, db._oom_event_count - before
        return result

    db.query_db = query
    arena.deepcopy = lambda obj: obj.fork() if isinstance(obj, IndexedCRS) else deepcopy(obj)
    ri.get_crs_table, ri.apply_sched = get, apply
    sched._tmp_occ_nids = lambda job_id, crs_table: list(crs_table.locations(job_id))
    sched._tmp_job_gpu_type, sched._tmp_occ_gpu_num = gpu_type, cards
    sched._clear_placement, sched._is_sufficient = clear, sufficient
    sched._sort_partial_occ_nodes = partial
    sched._get_occ_resources, sched._update_run_jobs = allocations, update
