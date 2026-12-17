"""Task 4.19 weak scaling inputs. Keep the Task 4.17 core6 calibration and 160-job mix.

The duration stream and workload blocks are nested by seed across scales.
The continuous arrival clock is renormalized at each size to the same 3x load.
Balanced priority ranks use the 4.5 digest over the actual Arena job aliases.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
from unittest.mock import patch

from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_1_audit import require
from task4_7_matrix import code
import task4_10_workload as work

h = work.h
PARENT = ROOT/"results/task4_17"
SOURCE = PARENT/"inputs/mix250"
SIZES = (64,128,256,512,1024)
WIDTHS = {"a100":4,"v100":16,"a40":2,"a10":2}
TAGS = (64,64,32)
ARMS = ("Joint","S0")


def block_seed(seed,b):
    # 10*seed+b (4.10) would alias a neighbouring window at b >= 10.
    return 10*seed+b if b<2 else 10_000_000+32*seed+b


def priorities(seed,blocks):
    count = 160*blocks
    ids = [f"job_{i:0{len(str(count))}d}" for i in range(1,count+1)]
    ranked = sorted(ids,key=lambda j:sha256(f"arena-mq-45/{seed}/{j}".encode()).digest())
    levels = {j:1+(i>=53*blocks)+(i>=107*blocks) for i,j in enumerate(ranked)}
    return {j:levels[j] for j in ids}


def workload(seed,cards,topology,values,rates,plans):
    """Regenerate the original iterations and requests, changing only size-dependent terms."""
    blocks = cards//64
    total = 160*blocks
    seeds = [block_seed(seed,b) for b in range(blocks)]
    rng = Random(430000+seed)
    raw,jobs,labels = [],[],{}
    cost,cross = 0,0
    calibration,requests = Counter(),Counter()
    for assignment_seed in seeds:
        # assignment initializes Random(10*seed+block). Use an offset for new blocks.
        for (model,batch,n,gpu),tag in work.assignment(seed,assignment_seed-10*seed):
            i = len(jobs)
            key = f"syn410-{seed}-{i:03}"
            d = h.interpolate(values,rng.randrange(h.SCALE))
            raw.append(dict(job_id=key,submission_time=str(i),duration=str(d),deadline=str(i+d)))
            mk = model.replace("__","_")+f"_{batch}"
            width = min(n,WIDTHS[gpu])
            hosts = n//width
            dk = f"{hosts}_{gpu}_{hosts}_n_{width}_d"
            ref = "a40" if gpu=="a10" and model!="moe__690M" else gpu
            single,supported = h.legacy.period(rates,WIDTHS,model,batch,ref,1)
            period,direct = h.legacy.period(rates,WIDTHS,model,batch,gpu,n)
            require(supported and direct and (n==1 or (mk,dk) in plans),(mk,dk))
            iterations = (1000*d+single//2)//single
            require(iterations>0,"Empty job")
            cost += n*period*iterations
            cross += int(ref!=gpu)
            requests[mk+"/"+dk] += 1
            calibration[mk+"/"+ref] += 1
            jobs.append(dict(job_id=key,submission_time=i,num_iteration=5*iterations,model_name=model,
                             deadline=d,batch_size=batch,num_gpu=n,gpu_type=gpu))
            labels[key] = tag
    load = 3*cards*300000
    length = (cost+load-1)//load
    bins = Counter()
    for i,j in enumerate(jobs):
        # Use a continuous clock also at 160 jobs (not the 4.3 four-burst short panel).
        t = h.ORIGIN+(i*length*300+total-2)//(total-1)
        j.update(submission_time=t,deadline=str(t+j["deadline"]))
        bins[max(0,(t-h.ORIGIN-1)//300)] += 1
    require(len(jobs)==len(labels)==total and sum(bins.values())==total and min(bins)==0
            and max(bins)==length-1 and (length-1)*load<cost<=length*load,"Invalid arrivals")
    blobs = {h.TRACE:h.as_csv(jobs),h.SPEC:topology,"labels.json":h.encoded(labels)}
    meta = dict(seed=seed,panel="datamix",jobs=total,mix=30,load=3,scenario="m30_l3",
                rounds=length,cost_gpu_ms=cost,realized_load=cost/(cards*300000*length),
                raw_sha256=h.fingerprint(h.as_csv(raw)),reference_fallback=0,
                duration_seed=430000+seed,assignment_seeds=seeds,
                tick_first=h.ORIGIN,tick_last=h.ORIGIN+300*length,
                arrival_counts=[bins[i] for i in range(length)],
                cards=dict(Counter(str(j["num_gpu"]) for j in jobs)),
                models=dict(Counter(j["model_name"] for j in jobs)),
                templates=dict(Counter(labels.values())),requests=dict(requests),
                calibration_gpu_counts=dict(calibration),cross_gpu_calibrations=cross,
                trace_sha256=h.fingerprint(blobs[h.TRACE]),topology_sha256=h.fingerprint(topology),
                labels_sha256=h.fingerprint(blobs["labels.json"]))
    require(meta["cards"]=={"1":32*blocks,"2":96*blocks,"4":32*blocks}
            and meta["models"]=={"wide_resnet__500M":96*blocks,"moe__690M":40*blocks,"bert__760M":24*blocks}
            and meta["templates"]=={"low_sensitivity":64*blocks,"cpu_sensitive":64*blocks,
                                    "cpu_cache_sensitive":32*blocks},"Changed composition")
    blobs["meta.json"] = h.encoded(meta)
    return meta,blobs


def prepare(root,cards,seeds,stamp):
    """Create once, then regenerate and compare bytes without changing existing inputs."""
    seeds = list(seeds)
    require(type(cards) is int and cards in SIZES and seeds and len(set(seeds))==len(seeds),
            "Invalid scaling panel")
    blocks = cards//64
    source = read_json(SOURCE/"freeze.json")
    audit = read_json(PARENT/"audit.json")
    protocol = read_json(PARENT/"protocol.json")
    require(digest(SOURCE/"freeze.json")==audit["freeze"]["mix250"]
            and digest(PARENT/"protocol.json")==source["protocol_sha256"]==audit["protocol"]
            and source["scene"]=="mix250" and source["beta"]==.25 and source["route"]=="ends"
            and source["jobs"]==320 and all(type(s) is int and s in source["seeds"] for s in seeds)
            and source["modules"]==code(source["modules"]),"Changed 4.17 input source")
    expected = dict(scene="mix250",nominal_cpu=6,spread=0,tags=list(TAGS),pool="quarter",
                    beta=.25,noise=dict(gpu=0,loader=0,work=0,ap=0))
    require(protocol["cases"]["core6"]==expected and
            len({block_seed(s,b) for s in seeds for b in range(blocks)})==blocks*len(seeds),
            "Changed core6 reference or repeated assignment streams")
    values,provenance = h.calibration(h.ARENA)
    require(provenance==source["source_audit"]
            and digest(work.ORACLE/"gpu_rates.json")==source["oracle"]["gpu_rates_sha256"],
            "Changed scaling calibration")
    rates = read_json(work.ORACLE/"gpu_rates.json")
    plans = {(r["model_key"],r["device_key"]) for r in work.catalog("strict_candidates.csv")
             if r["complete_degree_set"]=="True" and r["source"]=="arena_estimate"}
    topo = {g:dict(node_num=cards//(4*w)) for g,w in WIDTHS.items()}
    require(sum(v["node_num"]*WIDTHS[k] for k,v in topo.items())==cards,"Topology mismatch")
    topology = h.encoded([topo])
    folder = Path(root)/"inputs"/str(cards)
    target = folder/"freeze.json"
    fresh = not target.exists()
    hold = folder/"holdout"
    require(not fresh or not hold.exists(),"Unsealed input folder")
    inputs,levels = {},{}
    with (patch.object(work,"PANELS",{"datamix":seeds}),patch.dict(work.TAGS,datamix=TAGS)):
        for seed in seeds:
            key = f"m30_l3_s{seed}"
            folder_in = hold/"inputs"/key
            labels = hold/"levels"/f"balanced_s{seed}.json"
            inputs[key],blobs = workload(seed,cards,topology,values,rates,plans)
            priority = priorities(seed,blocks)
            if cards==128:
                ref = SOURCE/"holdout"
                require(inputs[key]==source["inputs"][key] and
                        all((ref/"inputs"/key/file).read_bytes()==data for file,data in blobs.items())
                        and priority==read_json(ref/"levels"/labels.name),"128-card reference drift")
            if fresh:
                folder_in.mkdir(parents=True)
                for file,data in blobs.items():
                    (folder_in/file).write_bytes(data)
                write_json(labels,priority)
            require(set(blobs)=={p.name for p in folder_in.iterdir()}
                    and all((folder_in/k).read_bytes()==v for k,v in blobs.items())
                    and read_json(labels)==priority,"Input drift "+key)
            levels[labels.name] = digest(labels)
            if cards==128:
                require(levels[labels.name]==source["levels"][labels.name],"128-card priorities differ")
    for directory,keys in (("inputs",inputs),("levels",levels)):
        require(set(keys)=={p.name for p in (hold/directory).iterdir()},"Unexpected inputs")
    scene = f"scale{cards}"
    spec = dict(source,stage="task4_19",scene=scene,capacity=cards,jobs=160*blocks,
                seeds=seeds,windows_per_panel=len(seeds),inputs=inputs,levels=levels,
                modules=source["modules"]|code(("task4_19_inputs",)),
                parent_417=digest(SOURCE/"freeze.json"),protocol_sha256=stamp,
                comparison="Weak scaling of Joint and Arena S0 at the core6 reference",
                arms=[["datamix","quarter","B",s,a] for s in seeds for a in ARMS],
                experiments=[[scene,"B",s,a] for s in seeds for a in ARMS])
    if fresh:
        write_json(target,spec)
    require(read_json(target)==spec,"Changed scaling manifest")
    return spec
