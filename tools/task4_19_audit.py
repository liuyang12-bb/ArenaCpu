"""Read-only audit of one Task 4.19 weak-scaling replay.

Check physical execution, queue order and committed CPU/AP decisions from the
ledgers. The target audit checks LP eligibility, capacity, hits and accounting
without invoking the online planner. Compare every archived field with 4.17
core6 at the shared 128-card point. No simulation or forecast files required.
"""
import csv
import gzip
import io
from collections import Counter, defaultdict
from functools import lru_cache, partial
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, read_json
from task2_9_analyze import topology
from task3_1_analysis import load_run
from task3_1_audit import require
from task3_7_audit import check_jobs, primary
import task3_9_slots as slots
import task4_5_audit as queue
from task4_6_audit import nominal, available
from task4_9_audit import PATCH_LOCK
from task4_13_verify import tables
from task4_14_stats import job_fields, INPUTS, OUTCOMES
import task4_15_audit as lp
from task4_16_audit import recount, summary


PARENT = ROOT/"results/task4_17"
WIDTHS = {"a100":4, "v100":16, "a40":2, "a10":2}
EXTRA = ("slot_decisions", "slot_quiet_rounds", "slot_charge_s", "slot_startup_s",
         "slot_charges", "slot_startups", "slot_searches", "slot_rhd_iterations",
         "slot_upgrade_commits", "mq_promotions", "mq_promoted_starts",
         "mq_stop_capacity", "mq_stop_limit")
FIELDS = (*lp.FIELDS, *EXTRA, "eligible", "mixed_model", "mixed_template", "active_jobs",
          "dp_gain_nodes", "grid_no_option_commits", "grid_no_option_calls", "core6_matched_jobs")


@lru_cache(maxsize=1)
def core6(stamp):
    """Index the published, hash-bound job ledger once per audit process."""
    raw = gzip.decompress((PARENT/"jobs.csv.gz").read_bytes())
    require(sha256(raw).hexdigest() == stamp, "Changed Task 4.17 job ledger")
    result = defaultdict(dict)
    for r in csv.DictReader(io.StringIO(raw.decode("utf8")), strict=True):
        if r["case_id"] != "core6":
            continue
        block = result[int(r["seed"]), r["arm"]]
        require(r["scene"] == "mix250" and r["group"] == "B" and r["job"] not in block,
                "Invalid or duplicate Task 4.17 core6 job")
        block[r["job"]] = job_fields(r)
    return dict(result)


def anchor(run, seed, arm):
    seal = read_json(PARENT/"audit.json")["uncompressed_sha256"]["jobs.csv.gz"]
    expected = core6(seal)[seed, arm]
    require(len(expected) == 320 and expected.keys() == run.jobs.keys(), "Missing anchor jobs")
    for j, row in run.jobs.items():
        for k in (*INPUTS, *OUTCOMES):
            require(row[k] == expected[j][k], f"Task 4.17 mismatch {seed}/{arm}/{j}/{k}")
    return len(expected)


def metadata(root, path, source, run, cards, seed, arm):
    m = run.manifest
    protocol = root/"protocol.json"
    plan = read_json(protocol)
    frozen = read_json(source/"freeze.json")
    parent = PARENT/"inputs/mix250/freeze.json"
    old = read_json(parent)
    done = read_json(path/"complete.json")
    files = done["files"]
    required = lp.REQUIRED | {"timing.json", "schedule.json"}
    require(required <= files.keys() == {p.name for p in path.iterdir() if p.is_file()
            and p.name != "complete.json"} and all(digest(path/k) == v for k,v in files.items()),
            "Changed replay files")
    require(m["protocol_sha256"] == done["protocol_sha256"] == frozen["protocol_sha256"] == digest(protocol)
            and m["freeze_sha256"] == done["freeze_sha256"] == digest(source/"freeze.json")
            and plan["parent"] == digest(PARENT/"audit.json")
            and frozen["parent_417"] == digest(parent) == read_json(PARENT/"audit.json")["freeze"]["mix250"]
            and all(frozen[k] == old[k] for k in ("dp_service","strict_sha256","oracle","source_audit"))
            and digest(primary.ORACLE/"gpu_rates.json") == frozen["oracle"]["gpu_rates_sha256"]
            and digest(primary.CATALOG) == frozen["oracle"]["catalog_sha256"] == m["catalog_sha256"],
            "Protocol, reference or rates changed")
    scene = f"scale{cards}"
    require(plan["stage"] == frozen["stage"] == m["stage"] == "task4_19"
            and m["n_cards"] == frozen["capacity"] == cards and m["group"] == plan["group"] == "B"
            and m["scene"] == frozen["scene"] == scene and m["arm"] == m["variant"] == arm
            and m["seed"] == seed and seed in plan["seeds"][str(cards)] == frozen["seeds"]
            and [cards,seed,arm] in plan["cells"] and [scene,"B",seed,arm] in frozen["experiments"]
            and plan["period_s"] == run.origin == 300 and plan["jobs_per_64"] == 160
            and plan["load"] == m["load"] == 3, "Unexpected protocol or cell")
    joint = arm == "Joint"
    require(m["switches"] == ("GQHCA" if joint else "")
            and all(m[k] is joint for k in ("improved_gpu","active_cpu","host_aware","ap_selected","ap_forecast"))
            and not m["active_cache"] and not m["move_ram"] and not m["direct_only"]
            and m["policy"] == ("balance" if joint else "share")
            and m["execution_policy"] == ("active" if joint else "share")
            and m["queue_mode"] == ("short" if joint else "fifo")
            and m["mq_period"] == 12 and m["mq_scenario"] == "balanced", "Unexpected policy")
    require(m["loader_per_gpu"] == frozen["beta"] == plan["beta"] == .25 and m["loader_ratio"] == .25/6
            and m["pool"] == frozen["pool"] == "quarter" and m["route"] == frozen["route"] == "ends"
            and m["read_mapping"] == ["ends","pdt"] and m["eligible_layouts"] == "native"
            and m["ap_source"] == "estimate_ratios" and m["overhead"] == "arena"
            and m["cpu"] == m["nominal_cpu"] == plan["nominal_cpu"] == 6 and m["ram"] == 62.5
            and m["supply"] == 1 and m["spread"] == m["skip_rounds"] == 0 and not m["flip"]
            and m["sensitive_pct"] == 60 and not run.metrics["gpu_runtime_modules"],
            "Unexpected service model")
    for file, field in lp.BRIDGE.items():
        require((file in files) == (field in m) == joint and (not joint or files[file] == m[field]),
                "Wrong LP artifacts")
    require(m["timing_sha256"] == files["timing.json"] and m["queues_sha256"] == files["queues.json"]
            and m["slots_sha256"] == files["slots.jsonl.gz"], "Changed decision ledgers")
    if cards == 128:
        key, name = f"m30_l3_s{seed}", f"balanced_s{seed}.json"
        require(frozen["inputs"][key] == old["inputs"][key] and frozen["levels"][name] == old["levels"][name],
                "Mismatched anchor inputs")
    return frozen, tables(source, m["freeze_sha256"], .25)


def physical(path, source, run, frozen, rates, cards, seed):
    jobs, m = run.jobs, run.manifest
    blocks = cards//64
    key = f"m30_l3_s{seed}"
    src = source/"holdout/inputs"/key
    spec = frozen["inputs"][key]
    trace, hardware, tags = (src/k for k in ("simulate_trace_philly.csv","sim_cluster_spec.json","labels.json"))
    levels = source/"holdout/levels"/f"balanced_s{seed}.json"
    require(read_json(src/"meta.json") == spec and len(jobs) == spec["jobs"] == frozen["jobs"] == 160*blocks
            and m["rounds"] == spec["rounds"]
            and all(r["reference_source"] == "requested_official_exact" for r in jobs.values())
            and all(digest(file) == m[k+"_sha256"] == spec[k+"_sha256"] for k,file in
                    (("trace",trace),("topology",hardware),("labels",tags)))
            and digest(levels) == frozen["levels"][levels.name] == m["levels_sha256"], "Unpaired workload")
    for field, mix in (("requested_gpus",{1:32,2:96,4:32}),
                       ("template",{"low_sensitivity":64,"cpu_sensitive":64,"cpu_cache_sensitive":32}),
                       ("model_key",{"wide_resnet_500M_256":96,"moe_690M_256":40,"bert_760M_128":24})):
        require(Counter(r[field] for r in jobs.values()) == {k:v*blocks for k,v in mix.items()},
                "Wrong composition "+field)
    nodes = topology(hardware)
    budgets = dict.fromkeys(nodes, 6)
    require(Counter(nodes.values()) == {(g,w):cards//(4*w) for g,w in WIDTHS.items()}
            and m["node_cpu"] == budgets, "Changed topology or CPU budget")
    ranked = sorted(jobs, key=lambda j:sha256(f"arena-mq-45/{seed}/{j}".encode()).digest())
    initial = {j:1+(i>=53*blocks)+(i>=107*blocks) for i,j in enumerate(ranked)}
    require(initial == read_json(levels), "Changed initial priorities")
    seconds = {j:nominal(r,rates.rates,rates.host,True) for j,r in jobs.items()}
    callback = queue.LaunchAudit(jobs,initial,m["mq_period"],m["queue_mode"],seconds,read_json(path/"queues.json"))
    # The queue verifier has a legacy default of 128. Use this replay's physical
    # cap for both policies. Its independent reconstruction keeps all retry limits.
    with PATCH_LOCK:
        check_jobs(run, primary.source_rows(trace), nodes, read_json(tags), rates.rates)
        with (patch.object(slots,"phases",callback),
              patch.object(queue,"reconstruct",partial(queue.reconstruct,capacity=cards))):
            checks = slots.verify_slots(path,nodes)
    callback.finish(checks,run.origin)
    return nodes,budgets,checks


def audit(root, cards, seed, arm):
    """Return flat counts for one completed run. Any mismatch raises."""
    require(type(cards) is int and cards in (64,128,256,512,1024)
            and type(seed) is int and arm in ("S0","Joint"), "Invalid replay identity")
    root = Path(root).resolve()
    source = root/"inputs"/str(cards)
    path = root/"runs"/f"scale{cards}_B_{seed}_{arm}"
    marker = path/"complete.json"
    original = digest(marker)
    run = load_run(path)
    frozen,rates = metadata(root,path,source,run,cards,seed,arm)
    nodes,budgets,checks = physical(path,source,run,frozen,rates,cards,seed)
    stats = recount(path,run,nodes,budgets,rates,checks)
    summary(path,run,stats,checks)
    if arm == "Joint":
        lp.targets(path,run.manifest,run.jobs,nodes,rates,available(rates.rates,False),checks,stats)
    if cards == 128:
        stats["core6_matched_jobs"] = anchor(run,seed,arm)
    for k in EXTRA:
        stats[k] = checks[k]
    require(digest(marker) == original and all(int(stats[k]) == stats[k] >= 0 for k in FIELDS),
            "Changed completion marker or invalid counters")
    return {k:int(stats[k]) for k in FIELDS}
