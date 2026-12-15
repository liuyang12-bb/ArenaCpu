"""Task 4.1 paired replay statistics with Arena-Share and frozen Compact controls."""
import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from task2_8_prepare import digest, read_json, write_json
from task3_1_audit import require
from task3_3_load import write_csv
import task4_0_analysis as previous
import task4_1_matrix as matrix


def comparisons(policies):
    controls = ("share", "compact")
    require(set(controls) < set(policies) and len(policies) == len(set(policies)), "Missing or duplicate policy")
    return tuple((p, c) for c in controls for p in policies if p != "share" and p != c)


def analyze_group(labels, by_seed, plan):
    """Change the second control only. Keep the previous paired bootstrap and phase accounting."""
    with patch.object(previous, "comparisons", comparisons):
        return previous.analyze_group(labels, by_seed, plan)


def analyze(base):
    plan = read_json(base/"freeze.json")
    contrasts = comparisons(plan["policies"])
    require((plan["primary"]["policy"], plan["primary"]["control"]) in contrasts,
            "Missing frozen primary contrast")
    with patch.object(previous, "matrix", matrix):
        groups = previous.load_runs(base, plan)
    tables = defaultdict(list)
    for (mix, load, cpu), windows in sorted(groups.items()):
        labels = dict(stage=plan["stage"], mix=mix, load=load, cpu=cpu)
        for name, rows in analyze_group(labels, windows, plan).items():
            tables[name].extend(rows)
    require(plan["cells"] == len(tables["runs"]) == len(matrix.cells(plan)), "Incomplete replay matrix")
    primary = plan["primary"]
    main, = [r for r in tables["summary"] if all(r[k] == primary[k] for k in ("mix", "policy", "control"))]
    for name, rows in tables.items():
        write_csv(base/(name+".csv"), rows)
    result = dict(stage=plan["stage"], primary=main, seeds=plan["seeds"], runs=len(tables["runs"]),
                  comparisons=contrasts, freeze_sha256=digest(base/"freeze.json"),
                  audit_sha256=digest(base/"audit.json"), analyzer_sha256=digest(Path(__file__)),
                  inherited_analyzer_sha256=digest(Path(previous.__file__)),
                  output_sha256={name+".csv": digest(base/(name+".csv")) for name in tables},
                  gain="100 times (named control minus policy) divided by that control. Pool all jobs through "
                       "drain. The primary metric is mean JCT. Queue time includes interruptions.",
                  phases="Per-job residence in submission plus drain equals JCT. Submission includes completions "
                         "at the cutoff. Drain ends at the last completion. Inflight means weight by elapsed "
                         "rounds. GPU assignment counts reservations including reconfiguration.",
                  intervals="5000 paired whole-window bootstrap draws with replacement, RNG 3301. Recompute pooled "
                            "means and nearest-rank P95. Limits use nearest-rank 2.5 and 97.5 percentiles. "
                            "Undefined gains or intervals with undefined draws are blank. Development and stream "
                            "intervals are descriptive. Stream repacks test jobs and adds no independent sample.")
    write_json(base/"analysis.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=matrix.BASE)
    meta = analyze(parser.parse_args().base.resolve())
    print(meta["stage"], meta["runs"], "verified replays,", len(meta["seeds"]), "paired windows")
