"""Check GPU-side support and analytical CPU crossover thresholds. No training runs."""
import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose
from pathlib import Path

from task4_8c_model import Layout

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results/task4_8/catalog"
DEST = ROOT / "results/task4_8d/catalog"
OPTIONS = {2: ("112", "121", "211"), 4: ("114", "122", "141", "212", "221", "411")}


def check(flag, detail):
    if not flag:
        raise ValueError(detail)


def rows(name):
    data = (SRC / name).read_text(encoding="utf-8-sig")
    hashes = json.loads((SRC / "summary.json").read_bytes())["table_sha256_lf"]
    check(sha256(data.encode()).hexdigest() == hashes[name], name)
    return list(csv.DictReader(io.StringIO(data)))


def compare(meta, rates, mode, order, scope):
    """The fastest option first loses when s < max(rho_w) * G_i for a lower-load rival i."""
    h = int(meta["num_hosts"])
    work = {k: Layout(*map(int, k), h, mode, order).coefficients() for k in rates}
    peak = {k: max(x) for k, x in work.items()}
    win = max(rates, key=rates.get)
    check(len(set(rates.values())) == len(rates), "Ties need separate comparison")
    alt = max((k for k in rates if peak[k] < peak[win]), key=rates.get, default=None)
    cut = peak[win] * rates[alt] if alt else 0
    # Test both sides of the symbolic boundary, including the equality case.
    if alt:
        for factor in (.999, 1., 1.001):
            s = cut * factor
            effective = {k: min(g, s / peak[k]) for k, g in rates.items()}
            gap = max(effective.values()) - effective[win]
            check((gap > 1e-9) == (factor < 1), (meta, mode, order, scope, factor))
    return dict(**meta, mode=mode, order=order, scope=scope,
                options="|".join(sorted(rates)), gpu_winner=win, gpu_sps=rates[win],
                winner_load="|".join(map(str, work[win])), enough_sps=peak[win] * rates[win],
                rival=alt, rival_gpu_sps=rates.get(alt),
                rival_load="|".join(map(str, work[alt])) if alt else None,
                strict_below_sps=cut)


def tables():
    groups = defaultdict(dict)
    for x in rows("strict_candidates.csv"):
        if int(x["num_gpus"]) not in OPTIONS:
            continue
        key = x["model_key"], x["device_key"]
        degree = x["pp"] + x["dp"] + x["mp"]
        g = float(x["throughput_samples_per_s"])
        check(x["source"] == "arena_estimate" and x["degree_multiplicity"] == "1" and
              degree not in groups[key] and isclose(g * float(x["iteration_time_s"]), int(x["batch_size"])), x)
        groups[key][degree] = g

    inventory, analysis = [], []
    for x in rows("layouts.csv"):
        n = int(x["num_gpus"])
        if n not in OPTIONS:
            continue
        m, dev = x["model_key"], x["device_key"]
        rates = groups.pop((m, dev), {})
        expected = set(OPTIONS[n])
        absent = expected - rates.keys()
        check(len(rates) == int(x["strict_rows"]) and rates.keys() <= expected and
              (not absent) == (x["complete_degree_set"] == "True"), x)
        model, params, batch = m.rsplit("_", 2)
        meta = dict(model_key=m, model_name=model, param_num=params, batch_size=batch, device_key=dev,
                    num_gpus=n, num_hosts=x["num_hosts"], gpu_type=x["gpu_type"],
                    complete=not absent, optimal_direct=x["optimal_direct"])
        state = ("partial" if absent else "complete") if x["state"] == "eligible" else x["state"]
        inventory.append(dict(**meta, state=state, duplicate_keys=x["repeated_degree_keys"],
                              raw_rows=x["raw_degree_rows"], strict_rows=len(rates),
                              unavailable="|".join(sorted(absent)),
                              **{f"g_{k}": rates.get(k) for k in OPTIONS[2] + OPTIONS[4]}))
        dp = f"1{n}1"
        scopes = {"all": rates} if not absent else {}
        for p in (("211",) if n == 2 else ("221", "411", "212")):
            if dp in rates and p in rates:
                scopes[f"{p}_vs_dp"] = {dp: rates[dp], p: rates[p]}
        for scope, subset in scopes.items():
            for mode in ("first", "ends"):
                for order in ("pdt", "dpt"):
                    analysis.append(compare(meta, subset, mode, order, scope))
    check(not groups, "Unmatched GPU layout")
    return {"inventory.csv": inventory, "thresholds.csv": analysis}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.check:
        DEST.mkdir(parents=True, exist_ok=True)
    for name, data in tables().items():
        buf = io.StringIO()
        writer = csv.DictWriter(buf, list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
        output = buf.getvalue().encode()
        file = DEST / name
        if args.check:
            check(file.read_bytes() == output, name)
        else:
            file.write_bytes(output)
        print(name, len(data), sha256(output).hexdigest())
        if name == "inventory.csv":
            print(Counter(r["state"] for r in data if int(r["num_hosts"]) <= 2))


if __name__ == "__main__":
    main()
