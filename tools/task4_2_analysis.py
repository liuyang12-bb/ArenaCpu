"""Paired Task 4.2 replay contrasts, retaining Task 4.1 job and phase accounting."""
import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from task2_8_prepare import digest, read_json, write_json
from task3_1_audit import require
from task3_3_analysis import draws
from task3_3_load import write_csv
import task4_0_analysis as ledger
import task4_1_analysis as previous
import task4_2_matrix as matrix


def comparisons(policies):
    """Each candidate vs all available controls and each later control vs earlier controls."""
    controls = ("share", "compact", "transfer")
    require(set(controls[:2]) < set(policies) and len(set(policies)) == len(policies),
            "Missing control or duplicate policy")
    return tuple((p, c) for i, c in enumerate(controls) if c in policies
                 for p in policies if p not in controls[:i+1])


def paired_draws(n):
    """The inherited sampler always adds the point estimate before any bootstrap draws."""
    return draws(n) if n > 1 else ()


def analyze_group(labels, by_seed, plan):
    with patch.object(previous, "comparisons", comparisons), patch.object(ledger, "draws", paired_draws):
        return previous.analyze_group(labels, by_seed, plan)


def analyze(base):
    plan = read_json(base/"freeze.json")
    contrasts = comparisons(plan["policies"])
    primary = plan["primary"]
    require((primary["policy"], primary["control"]) in contrasts, "Missing primary contrast")
    with patch.object(ledger, "matrix", matrix):
        groups = ledger.load_runs(base, plan)
    tables = defaultdict(list)
    for (mix, load, cpu), by_seed in sorted(groups.items()):
        labels = dict(stage=plan["stage"], mix=mix, load=load, cpu=cpu)
        for name, rows in analyze_group(labels, by_seed, plan).items():
            tables[name].extend(rows)
    require(plan["cells"] == len(tables["runs"]) == len(matrix.cells(plan)), "Incomplete matrix")
    main, = [r for r in tables["summary"] if all(r[k] == primary[k] for k in ("mix", "policy", "control"))]
    for name, rows in tables.items():
        write_csv(base/(name+".csv"), rows)
    note = ("No confidence limits are estimated for a single window." if len(plan["seeds"]) == 1 else
            "Resample paired whole windows 5000 times with replacement, RNG 3301. Recompute pooled means and "
            "nearest-rank P95. Limits use nearest-rank 2.5 and 97.5 percentiles and are descriptive. "
            "Undefined ratios or intervals with undefined draws are blank.")
    result = dict(stage=plan["stage"], primary=main, seeds=plan["seeds"], runs=len(tables["runs"]),
                  comparisons=contrasts, freeze_sha256=digest(base/"freeze.json"),
                  audit_sha256=digest(base/"audit.json"), analyzer_sha256=digest(Path(__file__)),
                  inherited_analyzer_sha256=digest(Path(previous.__file__)),
                  ledger_sha256=digest(Path(ledger.__file__)),
                  output_sha256={n+".csv":digest(base/(n+".csv")) for n in tables},
                  gain="100 times (named control minus policy) divided by that control. Pool submitted jobs "
                       "through drain. Mean JCT is primary. Waiting includes interruptions.",
                  phases="Submission includes completions at the cutoff. Drain ends at the final completion. "
                         "Phase contributions divide total job seconds saved by the control's full JCT. "
                         "Inflight averages weight by phase duration. GPU hours include reconfiguration.",
                  intervals=note)
    write_json(base/"analysis.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=matrix.BASE)
    meta = analyze(parser.parse_args().base.resolve())
    print(meta["stage"], meta["runs"], "audited replays,", len(meta["seeds"]), "paired windows")
