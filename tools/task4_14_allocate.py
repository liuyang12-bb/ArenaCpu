"""Task 4.14 allocation adapters. All rates here use only available compact layouts."""
from collections import Counter, defaultdict
from functools import lru_cache
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def fixed_fifo(ready, rates, nodes, table, prev):
    """Strict arrival order within a requested GPU pool, no migration or backfill."""
    out = {n:[k if k in prev else "" for k in row] for n,row in table.items()}
    sizes = dict(nodes.values())
    blocked = set()
    for j in ready:
        k = j["job"]
        g = j["reference_device_key"].split("_")[1]
        n = j["requested_gpus"]
        if k in prev or g in blocked:
            continue
        if (g, n) not in rates[j["model_key"]]:
            raise ValueError("Missing requested configuration")
        local = min(n,sizes[g])
        avail = sorted((row.count(""),a) for a,row in out.items()
                       if nodes[a][0]==g and row.count("")>=local)
        if len(avail)<n//local:
            blocked.add(g)
            continue
        for _,a in avail[:n//local]:
            for _ in range(local):
                out[a][out[a].index("")] = k
    return out


def gavel(ready, rates, capacities, prev):
    """Arena Gavel throughput objective and fixed-width admission, aggregated by job type.

    Every running job must keep its requested number of GPUs, with at most three
    changes of GPU type per admission attempt. The new job must fit as well.
    A table miss is forbidden. The next distinct queued type can try on failure.
    """
    kinds = tuple(capacities)
    by_id = {j["job"]: (j["model_key"], j["requested_gpus"]) for j in ready}
    result = prev.copy()
    spare = sum(capacities.values()) - sum(n for g,n in prev.values())
    tried = set()
    for j in ready:
        uid = j["job"]
        if not spare:
            break
        mk, n = by_id[uid]
        if uid in result or n > spare or (mk,n) in tried:
            continue
        groups = defaultdict(list)
        for k,(g,w) in sorted(result.items()):
            groups[(*by_id[k],g)].append(k)
        groups[mk,n,""].append(uid)
        desc = tuple((m,w,old,len(ids),tuple(rates[m].get((g,w),0.) for g in kinds))
                     for (m,w,old),ids in sorted(groups.items()))
        counts = _solve(desc,kinds,tuple(capacities.values()))
        if counts is None:
            tried.add((mk,n))
            continue
        new = {}
        for (m,w,old), row in zip(sorted(groups),counts,strict=True):
            ids = iter(groups[m,w,old])
            for g,count in zip(kinds,row,strict=True):
                for _ in range(count):
                    new[next(ids)] = (g,w)
            if next(ids,None) is not None:
                raise ValueError("Lost job")
        if new.keys()!=result.keys()|{uid} or sum(result[k]!=new[k] for k in result)>3:
            raise ValueError("Admission invariant")
        result = new
        spare -= n
        tried.clear()
    return result


@lru_cache(maxsize=4096)
def _solve(desc,kinds,capacity):
    """Identical-job counts implement the binary objective without label symmetry."""
    m,k = len(desc),len(kinds)
    A = np.zeros((m+k+1,m*k))
    lower,upper = np.zeros(len(A)),np.zeros(len(A))
    upper[m:-1],upper[-1] = capacity,3
    coeff,bounds = np.zeros(m*k),np.zeros(m*k)
    for i,(_,n,old,count,speeds) in enumerate(desc):
        lower[i] = upper[i] = count
        for t,(g,v) in enumerate(zip(kinds,speeds,strict=True)):
            col = i*k+t
            A[i,col],A[m+t,col],A[-1,col] = 1,n,int(bool(old) and old!=g)
            coeff[col],bounds[col] = -v,(count if v>0 else 0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected.*threads.*")
        res = milp(coeff,integrality=1,bounds=Bounds(0,bounds),
                   constraints=LinearConstraint(A,lower,upper),
                   options=dict(threads=1,mip_rel_gap=0.))
    if res.status==2:
        return None
    if not res.success:
        raise RuntimeError(res.message)
    x = np.rint(res.x).astype(int)
    if not (np.allclose(x,res.x,atol=1e-6,rtol=0) and np.all(x>=0) and np.all(x<=bounds)
            and np.all(A@x >= lower) and np.all(A@x <= upper)):
        raise RuntimeError("Invalid integral admission")
    return tuple(tuple(map(int,row)) for row in x.reshape(m,k))


def place(allocation, nodes, table):
    """Compact physical placement. Prefer old physical slots for an unchanged grant.

    Multiples of a node fill whole nodes. Smaller powers of two nest within a
    node. Descending widths guarantee realizability for the elastic algorithms.
    """
    out = {n:[""]*w for n,(_,w) in nodes.items()}
    old = defaultdict(list)
    for n,row in table.items():
        for t,j in enumerate(row):
            if j:
                old[j].append((n,t))
    sizes = dict(nodes.values())
    def kept(j):
        g,w = allocation[j]
        return len(old[j])==w and nodes[old[j][0][0]][0]==g
    def store(j,slots):
        for n,i in slots:
            if out[n][i]:
                raise ValueError("Double placement")
            out[n][i] = j
    pools = defaultdict(list)
    for n,(g,_) in nodes.items():
        pools[g].append(n)
    for j in sorted(allocation,key=lambda a:(-allocation[a][1],not kept(a),not bool(old[a]),a)):
        g,w = allocation[j]
        if kept(j) and all(not out[n][t] for n,t in old[j]):
            store(j,old[j])
            continue
        cap = sizes[g]
        local = min(w,cap)
        overlap = Counter(n for n,i in old[j] if not out[n][i])
        # Pack partially occupied hosts ahead of fresh ones when reuse is equal.
        avail = [(n,row.count("")) for n in pools[g] if (row:=out[n]).count("")>=local]
        avail.sort(key=lambda x:(-overlap[x[0]],x[1],x[0]))
        if len(avail)<w//local or w%local:
            raise ValueError("Unrealizable grant")
        for n,_ in avail[:w//local]:
            free = [(n,i) for i,owner in enumerate(out[n]) if not owner]
            free.sort(key=lambda x:(x not in old[j],x))
            store(j,free[:local])
    return out
