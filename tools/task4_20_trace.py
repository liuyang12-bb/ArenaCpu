"""Task 4.20. Map a contiguous 320-job trace to paired Arena inputs, entirely in memory.

Only the elapsed submission times, requested card counts and lengths are trace-derived.
Model, batch, GPU family and host profile are assigned. One reference iteration uses
the exact compact request period in milliseconds; the CSV uses Arena's 5x encoding.
"""
from collections import Counter
from functools import lru_cache
from random import Random

from task2_8_prepare import digest, read_json
from task3_1_audit import require
from task4_8_probe import EST
from task4_19_inputs import h, work, SOURCE, WIDTHS, TAGS


@lru_cache(maxsize=1)
def _reference():
    frozen = read_json(SOURCE/"freeze.json")
    topo = (SOURCE/"holdout/inputs/m30_l3_s53101"/h.SPEC).read_bytes()
    rate_file = work.ORACLE/"gpu_rates.json"
    require(h.fingerprint(topo)==frozen["inputs"]["m30_l3_s53101"]["topology_sha256"]
            and digest(rate_file)==frozen["oracle"]["gpu_rates_sha256"]
            and digest(EST)==frozen["strict_sha256"], "Reference files changed")
    rates = read_json(rate_file)
    plans = {(r["model_key"],r["device_key"]) for r in work.catalog("strict_candidates.csv")
             if r["complete_degree_set"]=="True" and r["source"]=="arena_estimate"}
    choices = {}
    for model,batch in work.MODELS:
        mk = model.replace("__","_")+f"_{batch}"
        for n in (1,2,4):
            group = []
            for gpu,cap in WIDTHS.items():
                width = min(n,cap)
                hosts = n//width
                dk = f"{hosts}_{gpu}_{hosts}_n_{width}_d"
                if dk not in rates[mk] or (n>1 and (mk,dk) not in plans):
                    continue
                period,direct = h.legacy.period(rates,WIDTHS,model,batch,gpu,n)
                if direct:
                    group.append((gpu,period,mk,dk))
            require(group,(mk,n))
            choices[model,n] = tuple(group)
    return topo,choices


def build(entries,seed,clock):
    """Return (metadata, blobs) without persisting identifiers or absolute timestamps."""
    entries = list(entries)
    require(clock in ("raw","x3") and type(seed) is int and seed>0 and len(entries)==320,
            "Expected a 320-job trace, a positive seed and raw or x3")
    for i,r in enumerate(entries):
        require(isinstance(r.get("id"),str) and r["id"] and
                all(type(r[k]) is int for k in ("arrival","duration","gpus")) and
                r["duration"]>0 and r["gpus"] in (1,2,4) and
                (not i or entries[i-1]["arrival"]<=r["arrival"]), f"Invalid trace row {i}")
    require(len({r["id"] for r in entries})==320,"Repeated source job")
    topo,choices = _reference()
    streams = [seed*10+i for i in range(3)]
    models = [pair for pair,count in zip(work.MODELS,(192,80,48),strict=True)
              for _ in range(count)]
    tags = [t for t,c in zip(("low_sensitivity","cpu_sensitive","cpu_cache_sensitive"),
                             TAGS,strict=True) for _ in range(2*c)]
    Random(streams[0]).shuffle(models)
    Random(streams[1]).shuffle(tags)
    rng = Random(streams[2])
    groups = {k:list(v) for k,v in choices.items()}
    for group in groups.values():
        rng.shuffle(group)

    start = entries[0]["arrival"]
    span = entries[-1]["arrival"]-start
    jobs,labels,raw,errors = [],{},[],[]
    counts,requests,calibration = Counter(),Counter(),Counter()
    cost = clamps = 0
    for i,(r,(model,batch),tag) in enumerate(zip(entries,models,tags,strict=True)):
        key = f"syn420-{seed}-{i:03}"
        n,d,offset = r["gpus"],r["duration"],r["arrival"]-start
        pool = groups[model,n]
        gpu,period,mk,dk = pool[counts[model,n]%len(pool)]
        counts[model,n] += 1
        requests[mk+"/"+dk] += 1
        calibration[mk+"/"+gpu] += 1
        nearest = (1000*d+period//2)//period
        clamps += int(nearest==0)
        iterations = max(1,nearest)
        errors.append(iterations*period-1000*d)
        cost += n*iterations*period
        raw.append(dict(submission_time=offset,duration=d,num_gpu=n))
        jobs.append(dict(job_id=key,submission_time=offset,num_iteration=5*iterations,
                         model_name=model,deadline=d,batch_size=batch,num_gpu=n,gpu_type=gpu))
        labels[key] = tag

    # TraceManager groups [first,first+300], then (first+300,first+600], etc.
    # Cumulative integer ceiling keeps all input ties and does not accumulate drift.
    budget = 3*128*300000
    target = (cost+budget-1)//budget
    scaled = clock=="x3" and span>0
    length = target if scaled else max(1,(span+299)//300)
    num,den = (length*300,span) if scaled else (1,1)
    bins = [0]*length
    roundups = 0
    for j in jobs:
        whole,remainder = divmod(j["submission_time"]*num,den)
        roundups += int(remainder>0)
        elapsed = whole+int(remainder>0)
        t = h.ORIGIN+elapsed
        j.update(submission_time=t,deadline=str(t+j["deadline"]))
        bins[max(0,(elapsed-1)//300)] += 1
    require(sum(bins)==320 and bins[0] and bins[-1],"TraceManager bin mismatch")
    blobs = {h.TRACE:h.as_csv(jobs),h.SPEC:topo,"labels.json":h.encoded(labels)}
    meta = dict(seed=seed,panel="datamix",jobs=320,mix=30,load=3 if scaled else None,
                scenario="m30_l3",clock=clock,source_span_s=span,clock_degenerate=span==0,
                arrival_scale=num/den,arrival_scale_num=num,arrival_scale_den=den,
                arrival_roundups=roundups,source_duration_s=sum(r["duration"] for r in entries),
                duration_mae_s=sum(map(abs,errors))/320000,
                duration_max_abs_error_s=max(map(abs,errors))/1000,
                duration_mape_pct=sum(abs(e)/r["duration"] for r,e in zip(entries,errors))/3200,
                duration_signed_error_s=sum(errors)/1000,minimum_step_clamps=clamps,
                rounds=length,cost_gpu_ms=cost,realized_load=cost/(128*300000*length),
                raw_sha256=h.fingerprint(h.as_csv(raw)),reference_fallback=0,
                duration_seed=None,assignment_seeds=streams,
                tick_first=h.ORIGIN,tick_last=jobs[-1]["submission_time"],arrival_counts=bins,
                cards=dict(Counter(str(j["num_gpu"]) for j in jobs)),
                models=dict(Counter(j["model_name"] for j in jobs)),
                templates=dict(Counter(labels.values())),requests=dict(requests),
                calibration_gpu_counts=dict(calibration),cross_gpu_calibrations=0,
                trace_sha256=h.fingerprint(blobs[h.TRACE]),topology_sha256=h.fingerprint(topo),
                labels_sha256=h.fingerprint(blobs["labels.json"]))
    blobs["meta.json"] = h.encoded(meta)
    return meta,blobs
