"""Check run provenance and summarize pre-specified observation windows."""
import argparse
import csv
from collections import Counter
from gzip import open as gzopen
import json
from pathlib import Path

from task2_8_prepare import ROOT, digest, read_json, write_json

BASE = ROOT / "results/task3_0"
TOOLS = ROOT / "tools"
FILES = {"executor": "task2_9_simulate", "observer": "task3_0_observe", "fast": "task3_0_fast",
         "fast_extra": "task3_0_fast_extra", "launcher": "task3_0_indexed", "guard": "task3_0_guarded"}


def check(run, analysis):
    m = read_json(run / "run.json")
    assert m["rounds"] == 1440 and m["observation_complete"]
    for field, name in FILES.items():
        if field == "guard" and "guard_sha256" not in m:
            continue
        assert digest(TOOLS / (name + ".py")) == m[field + "_sha256"]
    metrics = read_json(run / "metrics.json")
    assert not metrics["gpu_runtime_modules"] and not (run / "stderr.log").stat().st_size
    assert metrics["submitted"] == 794 and metrics["rounds"] == 1440
    assert metrics["stop_reason"] == "max_drain_rounds" and m["max_drain_rounds"] == 0
    summary = read_json(analysis / "candidates.json")
    assert all(digest(run / f) == v for f, v in summary["inputs"].items())
    assert summary["analyzer"] == digest(TOOLS / "task3_0_candidates.py")
    assert summary["slots_sha256"] == digest(TOOLS / "task3_0_slots.py")
    decisions = read_json(run / "observation.json")
    assert summary["decisions"] == sum(decisions.get(k,0) for k in ("arrival","upgrade","restart"))
    assert decisions["arrival"] == 794
    gate = read_json(analysis / "gate.json")
    assert gate["scores_sha256"] == digest(analysis / "scores.jsonl.gz")
    assert gate["analyzer"] == digest(TOOLS / "task3_0_gate.py")
    with gzopen(run / "rounds.jsonl.gz", "rt") as f:
        start = json.loads(next(f))["interval_start_s"]
    swaps = read_json(run / "swap_events.json") if (run / "swap_events.json").exists() else []
    assert len(swaps) == m.get("swap_exceptions", 0)
    assert all(e["unchanged"] for e in swaps)
    job_input = [(j["job"], j["arrive_round"], j["batch"], j["model_key"], j["input_iter"],
                  j["requested_gpus"], j["k_samples_per_s"], j["template"]) for j in read_json(run / "jobs.json")]
    return dict(completed=metrics["completed"], submitted=metrics["submitted"],
                wall_s=m["wall_seconds"], guard_rounds=[(e["timer"]-start)//300 for e in swaps],
                observations=decisions, **summary["verification"]), job_input


def windows(run, base, validation):
    folder = base / "analysis" / run
    load = read_json(folder / "load.json")["windows"]
    choices = read_json(folder / "candidates.json")["windows"]
    gate = read_json(folder / "gate.json")["summaries"]
    # Compare one incremental gain per tick to observed work at that tick.
    # Do not carry hypothetical placements or altered job lifetimes forward.
    gain = {}
    with gzopen(folder / "gate_steps.jsonl.gz","rt") as stream:
        for x in map(json.loads, stream):
            if x["kind"] == "upgrade" and x.get("beats_controls"):
                assert x["round"] not in gain
                gain[x["round"]] = x["gain_over_controls"]
    records = {j["job"]:j for j in read_json(base / "runs" / run / "jobs.json")}
    work = {}
    with gzopen(base / "runs" / run / "rounds.jsonl.gz","rt") as stream:
        for x in map(json.loads, stream):
            total = 0.
            for item in x["running"]:
                r = records[item["job"]]
                n = sum(k for _,k,_,_ in item["nodes"])
                seconds = 300 - (min(n * 10, 40) if item["changed"] else 0)
                samples = min(item["remaining_iterations"] * r["batch"], seconds * item["effective_samples_per_s"])
                total += samples / (r["k_samples_per_s"] / 1.10)
            work[x["round"]] = total
    for w in ("0-239", "240-959", "960-1199", "1200-1439", "960-1439", "all"):
        l = load[w]
        d = choices[w]
        c = Counter(d["counts"])
        row = dict(run=run, window=w, guard_count=len(validation["guard_rounds"]),
                   allocation_pct=l["mean_gpu_allocation_pct"], full_rounds=l["full_rounds"],
                   pending_rounds=l["queue"]["rounds_with_pending"], peak_pending=l["queue"]["peak_pending"],
                   queue_and_slowdown=l["queue"]["rounds_with_pending_and_data_slowdown"],
                   free_v100_rounds=l["by_gpu"]["v100"]["rounds_with_empty_node"],
                   co_tenant_pct=l["nodes"]["colocated_pct_of_active_nodes"],
                   host_loss_pp=l["host"]["gpu_weighted_loss_pp"],
                   fallback_pct=l["native_fallback_pct"],
                   arrival_unrated=c["arrival_unrated_candidates"], upgrade_unrated=c["upgrade_unrated_candidates"],
                   upgrades=c["upgrade_steps"], upgrades_taken=c["upgrade_selected"],
                   htc=c["htc_feasible"], growth=c["grow_feasible"], rev=c["reversals"],
                   rev_strict=c["strict_reversals"], positive_rev=c["positive_reversals"],
                   strict_rev_beats_both=c["steps_with_strict_reversal_beating_both"],
                   to_v100=sum(val.get("reversals",0) for dest,val in d["htc_directions"].items()
                               if dest.endswith("->v100")),
                   a100_to_v100=d["htc_directions"].get("a100->v100",{}).get("reversals",0),
                   ties=c["slower_gpu_tied"], cost_neutral=c["cost_neutral_tie"],
                   rev_jobs=d["coverage"].get("reversals",{}).get("distinct_jobs",0),
                   rev_gpu_time_pct=d["coverage"].get("reversals",{}).get("gpu_time_pct",0),
                   flexible_same_job=c["selected_with_multiple_for_same_job"],
                   same_job_improvement=c["same_job_gain"], same_job_strict=c["same_job_strict_gain"],
                   same_job_strict_htc=c["same_job_strict_same_card"],
                   arrival_steps=c["arrival_steps"], arrival_multiple=c["arrival_multiple"],
                   restart_steps=c["restart_steps"])
        for key, var in d["variants"].items():
            row["rev_" + key] = var["htc_reversals"]
        lo, hi = (0,1439) if w == "all" else map(int, w.split("-"))
        row["last_step_extra_ref_seconds"] = sum(gain.get(i,0.) for i in range(lo,hi+1))
        row["observed_ref_seconds"] = sum(work[i] for i in range(lo,hi+1))
        row["one_interval_scale_pct"] = 100 * row["last_step_extra_ref_seconds"] / row["observed_ref_seconds"]
        for kind in ("upgrade","arrival"):
            fields = gate.get(w+"/"+kind, {})
            for key in ("selected","endpoint_changed","strict","strict_multiple","beats_arena","beats_controls",
                        "unique_beneficiaries","same_target","same_card","no_bystander_loss","with_queue",
                        "best_htc","best_grow","beyond_controls_prop","beyond_controls_cap2",
                        "beyond_controls_supply080","beyond_controls_supply125"):
                row[kind + "_" + key] = fields.get(key, 0)
        yield row


def main(base):
    rows = []
    report = dict(runs={})
    seeds = {}
    for name in ("native_validation_extra", "plain_prefix", "parity", "guard_prefix_c3", "guard_prefix_c12"):
        result = read_json(base / (name + ".json"))
        assert result.get("passed", result.get("mismatched_node_job_card_allocations") == 0)
        report[name] = result.get("compared_rounds", result.get("rounds_compared"))
    for cpu in (3,6):
        for seed in (2901,2902,2903):
            name = f"c{cpu}_s{seed}"
            status, job_input = check(base / "runs" / name, base / "analysis" / name)
            assert job_input == seeds.setdefault(seed, job_input)
            report["runs"][name] = status
            rows.extend(windows(name, base, status))
    with (base / "windows.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    status = list(report["runs"].values())
    report.update(matched_seeds=sorted(seeds),
                  decisions=sum(sum(x["observations"].get(k,0) for k in ("upgrade","arrival","restart"))
                                for x in status),
                  observations=sum(x["verified_running_job_rounds"] for x in status),
                  changes=sum(x["verified_reschedules"] for x in status),
                  csv_sha256=digest(base / "windows.csv"))
    write_json(base / "validation.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    main(parser.parse_args().base)
