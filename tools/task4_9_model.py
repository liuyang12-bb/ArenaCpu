"""Task 4.9. A measured input ceiling distinct from the existing S4 response."""
from collections import defaultdict
from functools import lru_cache
import json
from math import isfinite, prod
from statistics import median
from typing import NamedTuple

from task4_8c_model import Layout
from task4_8d_catalog import rows, SRC, ROOT
from task4_8d_analysis import BASE
from task4_8d_transfer import calibrate

CLOCKS = BASE / "measure/trials.jsonl"
TABLE = SRC / "strict_candidates.csv"
WRN = "wide_resnet_500M_256"
MOE = "moe_690M_256"


def calibration():
    """One shared core, two distinct cores. No additional speed beyond observed concurrency."""
    samples = defaultdict(list)
    for line in CLOCKS.read_bytes().splitlines():
        t = json.loads(line)
        _, pipe, shape, cores, peers, route = t["case"]
        if peers or route != "dp":
            continue
        if shape == "pair":
            samples[pipe, cores].append(t["rate"])
        if shape == "text":
            samples[pipe, 1].append(min(calibrate(t)))
    if len(samples) != 6 or any(len(v) != 3 for v in samples.values()):
        raise ValueError("Incomplete DP calibration")
    return {p: (median(samples[p, 1]), median(samples[p, 2]) if (p, 2) in samples else None)
            for p in ("standard", "augmix", "online", "tokens")}


def candidates():
    data = defaultdict(list)
    for r in rows("strict_candidates.csv"):
        if r["task_model"] != "True" or r["complete_degree_set"] != "True":
            continue
        h, w = int(r["num_hosts"]), int(r["gpus_per_host"])
        p = tuple(int(r[k]) for k in ("pp", "dp", "mp"))
        est = float(r["throughput_samples_per_s"])
        if r["status"] != "ok" or prod(p) != h*w or not 0 < est < float("inf"):
            raise ValueError(r)
        # Two full end-stage readers if PP>1. One leader for each TP group.
        rho = Layout(*p, h, policy="ends", order="pdt").coefficients()
        data[r["model_key"], r["device_key"]].append((est, p, rho))
    for key, items in data.items():
        items.sort(reverse=True)
        n = prod(items[0][1])
        allowed = {(a,b,n//(a*b)) for a in range(1,n+1) for b in range(1,n+1) if not n%(a*b)}
        if len(allowed) != len(items) or allowed != {p for _,p,_ in items}:
            raise ValueError(key)
    if sum(len(v)>1 for v in data.values()) != 27:
        raise ValueError("Candidate inventory drift")
    return dict(data)


class Choice(NamedTuple):
    speed: float
    gpu: float
    ap: tuple | None
    best: tuple | None
    limit: float | None
    fraction: float
    scalar: float
    baseline: float
    pipe: str | None


def key(gpu, h, w):
    return f"{h}_{gpu}_{h}_n_{w}_d"


class Model:
    def __init__(self, panel, rates, host):
        if panel not in ("mixed", "limited"):
            raise ValueError(panel)
        self.panel, self.rates, self.host = panel, rates, host
        self.table, self.clock = candidates(), calibration()

    def pipe(self, mk, template):
        if mk == WRN:
            return "augmix" if self.panel == "limited" or template != "low_sensitivity" else "standard"
        if mk == MOE:
            return "tokens" if template == "low_sensitivity" else "online"
        return None

    @lru_cache(maxsize=65536)
    def choose(self, mk, template, dk, budgets, optimize, lock=None):
        """budgets = ((local slots, total CPU, total RAM), ...) in stable node order."""
        scalar = self.rates[mk][dk][0]
        f = min(self.host.fraction(template, c/w, m/w) for w,c,m in budgets)
        plans = self.table.get((mk,dk))
        pipe = self.pipe(mk,template)
        if not plans:
            if lock is not None:
                raise ValueError("No AP evidence for locked plan")
            return Choice(scalar*f, scalar, None, None, None, f, scalar, scalar*f, None)
        top, best, _ = plans[0]
        selected = None
        for est, p, rho in plans:
            if selected and (not optimize or pipe is None) and lock is None:
                break
            # Keep the exact native scalar for the fastest degree. Only the ratios
            # between explicit plans are transferred, even in the direct-only group.
            gpu = scalar if est == top else scalar*(est/top)
            cap = None
            if pipe:
                one,two = self.clock[pipe]
                cap = float("inf")
                for share, (_,c,_) in zip(rho,budgets,strict=True):
                    if not share:
                        continue
                    useful = min(c, share*p[1], 1 if self.panel == "limited" or two is None else 2)
                    supply = one*useful if useful <= 1 else one+(useful-1)*(two-one)
                    cap = min(cap,supply/share)
                if not (0 < cap and isfinite(cap)):
                    raise ValueError("Invalid input service")
            v = gpu*f if cap is None else min(gpu*f, cap)
            if p == best:
                base = v
            if lock is not None and p != lock:
                continue
            if selected is None or v > selected.speed + 1e-10:
                selected = Choice(v,gpu,p,best,cap,f,scalar,base,pipe)
        if selected is None:
            raise ValueError(("Missing AP",mk,dk,lock))
        return selected
