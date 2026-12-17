"""Reconstruct six paired workloads and bind the verified controls to Task 4.22.

Only frozen inputs, archived ledgers and completed job records are read here.
No placement decisions, rate estimates or job completions are simulated.
"""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

from task4_4_verify import digest, require
from task4_5_verify import clocks, metrics
from task4_14_stats import INPUTS, OUTCOMES, JOBS, load, render, rows, job_fields, signature


RESULTS = Path(__file__).resolve().parents[1]/"results"
NEW = RESULTS/"task4_22"
OUT = RESULTS/"task4_22_stats"
CONTROLS = ("S0","Fixed","Joint")
TUNED = ("Arena-Tune","SRTF-Tune","SRTF-Share")
ARMS = (*CONTROLS,*TUNED)
PANELS = {("w90-quad-125","B"):"task4_21c", ("w90-quad-250","B"):"task4_21c",
          ("w60-normal-250","B"):"task4_21c", ("w90-quad-125","D"):"task4_14",
          ("raw250","B"):"task4_21_stats", ("norm250","B"):"task4_21_stats"}
TAGS = ("scene","group","seed","arm")
PHILLY = ("raw250","norm250")
ORACLE = RESULTS/"task3_3/oracle/gpu_rates.json"


def seeds(scene):
    first = 58001 if scene in PHILLY else 53101
    return range(first,first+8)


def cells(arms):
    for scene,group in PANELS:
        for s in seeds(scene):
            for a in arms:
                yield scene,group,s,a


def run_name(cell):
    return "_".join(map(str,cell))


def seed_key(row):
    scene = row["clock"]+"250" if "clock" in row else row["scene"]
    return scene,row["group"],int(row["seed"]),row["arm"]


def payload(path):
    raw = path.read_bytes()
    return gzip.decompress(raw) if path.suffix==".gz" else raw


def file_hash(data):
    return sha256(data).hexdigest()


def dataset(scene):
    if scene in PHILLY:
        return RESULTS/"task4_20/inputs"/scene
    if scene=="w90-quad-250":
        return RESULTS/"task4_21c/inputs"/scene
    return RESULTS/"task4_13/confirm"/scene


def expected(scene,seed,rates,rate_hash):
    """Derive each submitted configuration and amount of work from its CSV."""
    base = dataset(scene)
    f = load(base/"freeze.json")
    key = f"m30_l3_s{seed}"
    spec = f["inputs"][key]
    src = base/"holdout/inputs"/key
    trace = src/"simulate_trace_philly.csv"
    tags = src/"labels.json"
    levels = base/"holdout/levels"/f"balanced_s{seed}.json"
    beta = .125 if scene=="w90-quad-125" else .25
    require(f["scene"]==scene and f["beta"]==beta and f["route"]=="ends" and spec==load(src/"meta.json")
            and spec["jobs"]==320 and spec["tick_first"]==300 and rate_hash==f["oracle"]["gpu_rates_sha256"]
            and digest(trace)==spec["trace_sha256"] and digest(tags)==spec["labels_sha256"]
            and digest(src/"sim_cluster_spec.json")==spec["topology_sha256"]
            and digest(levels)==f["levels"][levels.name] and set(load(levels))==set(JOBS),key)
    records,arrivals,labels = [],[],load(tags)
    bins = Counter()
    for name,r in zip(JOBS,rows(trace),strict=True):
        n,g = int(r["num_gpu"]),r["gpu_type"]
        width = min(n,{"a100":4,"a10":2,"a40":2,"v100":16}[g])
        device = f"{n//width}_{g}_{n//width}_n_{width}_d"
        batch,model = int(r["batch_size"]),r["model_name"]
        mk = model.replace("__","_")+f"_{batch}"
        speed,exact = rates[mk][device]
        seconds = round(batch/speed,3)
        start = int(r["submission_time"])
        t = max(0,(start-301)//300)
        work,remainder = divmod(int(r["num_iteration"]),5)
        require(exact and work>0 and not remainder and speed==batch/seconds and start>=300
                and (not arrivals or start>=arrivals[-1]), "Invalid trace "+key)
        bins[t] += 1
        arrivals.append(start)
        records.append(dict(job=name,arrive_round=t,batch=batch,model_key=mk,input_iter=work,
                            family=model.split("__")[0],requested_gpus=n,k_samples_per_s=speed,
                            reference_seconds=seconds*work,reference_device_key=device,
                            reference_source="requested_official_exact",template=labels[r["job_id"]]))
    cost = sum(round(j["reference_seconds"]*1000)*j["requested_gpus"] for j in records)
    require(len(labels)==320 and cost==spec["cost_gpu_ms"] and arrivals[0]==300
            and [bins[i] for i in range(spec["rounds"])]==spec["arrival_counts"],"Trace workload drift")
    info = dict(beta=beta,freeze_sha256=digest(base/"freeze.json"),trace_sha256=spec["trace_sha256"],
                levels_sha256=digest(levels),labels_sha256=digest(tags),inputs=signature(records),
                jobs=len(records),iterations=sum(j["input_iter"] for j in records),
                samples=sum(j["input_iter"]*j["batch"] for j in records),requested_gpu_ms=cost)
    return records,arrivals,info


def sources():
    """Authenticate the uncompressed job and run ledgers referenced by each source audit."""
    records,meta,stamps = defaultdict(list),{},{}
    for source in sorted(set(PANELS.values())):
        root = RESULTS/source
        proof = load(root/"audit.json")
        stamp = digest(root/"audit.json")
        files = proof["uncompressed_sha256"]
        summary = "sources.csv" if source=="task4_21_stats" else "runs.csv"
        for filename in (summary,"jobs.csv.gz"):
            require(file_hash(payload(root/filename))==files[filename],"Changed "+source+"/"+filename)
            for r in rows(root/filename):
                c = seed_key(r)
                if PANELS.get(c[:2])!=source or c[-1] not in CONTROLS:
                    continue
                if filename==summary:
                    require(c not in meta,c)
                    meta[c] = r
                else:
                    require(r["run"]==meta[c]["run"],c)
                    records[c].append(job_fields(r))
        require(stamp==digest(root/"audit.json"),"Changed audit "+source)
        stamps[source] = dict(audit_sha256=stamp,records={f:files[f] for f in (summary,"jobs.csv.gz")})
    require(records.keys()==meta.keys()==set(cells(CONTROLS)),"Missing or duplicated controls")
    return records,meta,stamps


def check_jobs(js,label):
    require([r["job"] for r in js]==JOBS,"Incomplete job IDs "+label)
    for j in js:
        t,q,w = clocks(j)
        require(0<=w<=q<t and all(type(j[k]) is int and j[k]>=0 for k in
                ("arrive_round","changes","start_time_s","completion_time_s","jct_s","queue_s"))
                and j["changes"]>=1 and j["input_iter"]>0 and j["batch"]>0
                and j["reference_source"]=="requested_official_exact",label+"/"+j["job"])


def history():
    archive,metadata,stamps = sources()
    rates,rate_hash = load(ORACLE),digest(ORACLE)
    checks,windows,controls = {},[],[]
    by_input = {}
    for scene,group in PANELS:
        for seed in seeds(scene):
            original,arrival,spec = expected(scene,seed,rates,rate_hash)
            sample = scene,group,seed
            checks[sample] = original,arrival,spec
            windows.append(dict(scene=scene,group=group,seed=seed,**spec))
            # The quad panels share the exact workload. Philly's two clocks
            # differ only in submission time and the corresponding admission bin.
            cohort = "quad" if scene.startswith("w90") else "philly" if scene in PHILLY else scene
            sig = [[j[k] for k in INPUTS if cohort!="philly" or k!="arrive_round"] for j in original]
            common = sig,spec["levels_sha256"],arrival if cohort!="philly" else None
            require(by_input.setdefault((cohort,seed),common)==common,"Unmatched input "+str(sample))
            for arm in CONTROLS:
                c = (*sample,arm)
                batch,row = archive[c],metadata[c]
                check_jobs(batch,run_name(c))
                require(row["inputs"]==spec["inputs"]==signature(batch)
                        and all(all(r[k]==j[k] for k in INPUTS) for r,j in zip(batch,original,strict=True)),c)
                if "mean_jct_s" in row:
                    scores = metrics({j["job"]:clocks(j) for j in batch})
                    require(all(float(row[k+"_s"])==v for k,v in scores.items()),"Control clock mismatch "+str(c))
                controls.append(dict(zip(TAGS,c),source=PANELS[c[:2]],source_run=row["run"],
                                     complete_sha256=row["complete_sha256"],inputs=row["inputs"]))
    manifest = dict(reused=len(controls),observations=sum(map(len,archive.values())),archives=stamps,
                    reference_rates_sha256=rate_hash,inputs_sha256=file_hash(render(windows)),
                    controls_sha256=file_hash(render(controls)),paired_quad=True,paired_philly_clocks=True)
    return archive,checks,controls,windows,manifest


def tuned(cell,spec):
    scene,group,seed,arm = cell
    folder = NEW/"runs"/run_name(cell)
    protocol = NEW/("arena_protocol.json" if arm=="Arena-Tune" else "srtf_protocol.json")
    done,info = load(folder/"complete.json"),load(folder/"run.json")
    files = done["files"]
    design = load(protocol)
    require({"run.json","jobs.json"}<=files.keys() and list(cell) in design["cells"]
            and digest(protocol)==done["protocol_sha256"]==info["protocol_sha256"]
            and design["sources"][scene]["freeze"]==done["freeze_sha256"]==info["freeze_sha256"]
            and all(digest(folder/name)==stamp for name,stamp in files.items())
            and tuple(info[k] for k in TAGS)==cell and info["loader_per_gpu"]==spec["beta"]
            and all(info[k]==spec[k] for k in ("trace_sha256","labels_sha256","freeze_sha256"))
            and info["direct_only"]==(group=="D") and info["host_policy"]==("Share" if arm=="SRTF-Share" else "TUNE"),
            "Unverified replay "+run_name(cell))
    js = sorted(load(folder/"jobs.json"),key=lambda r:r["job"])
    check_jobs(js,run_name(cell))
    require(signature(js)==spec["inputs"],"New baseline changed inputs "+run_name(cell))
    meta = dict(zip(TAGS,cell),source=NEW.name,source_run=folder.name,
                complete_sha256=digest(folder/"complete.json"),inputs=spec["inputs"])
    return js,meta


def extract(only_history=False):
    archive,checks,controls,windows,proof = history()
    if only_history:
        return {"inputs.csv":render(windows),"controls.csv":render(controls),
                "history.json":(json.dumps(proof,indent=2)+"\n").encode()}
    meta = {seed_key(r):r for r in controls}
    jobs,runs = [],[]
    for c in cells(ARMS):
        original,arrivals,spec = checks[c[:3]]
        js,source = (archive[c],meta[c]) if c[-1] in CONTROLS else tuned(c,spec)
        runs.append(source)
        for j,request,start in zip(js,original,arrivals,strict=True):
            require(all(j[k]==request[k] for k in INPUTS),"Changed job "+run_name(c)+"/"+j["job"])
            jobs.append(dict(zip(TAGS,c),submission_time_s=start,**{k:j[k] for k in (*INPUTS,*OUTCOMES)}))
    return {"inputs.csv":render(windows),"controls.csv":render(controls),
            "history.json":(json.dumps(proof,indent=2)+"\n").encode(),
            "sources.csv":render(runs),"jobs.csv.gz":render(jobs)}


def decode(raw):
    return csv.DictReader(io.StringIO(raw.decode("utf8")),strict=True)


def portable(data):
    proof = json.loads(data["history.json"])
    require(file_hash(data["inputs.csv"])==proof["inputs_sha256"]
            and file_hash(data["controls.csv"])==proof["controls_sha256"],"Changed source signatures")
    windows = {(r["scene"],r["group"],int(r["seed"])):r for r in decode(data["inputs.csv"])}
    refs = {seed_key(r):r for r in decode(data["controls.csv"])}
    sources_map = {seed_key(r):r for r in decode(data["sources.csv"])}
    jobs,starts = defaultdict(list),{}
    for r in decode(data["jobs.csv.gz"]):
        cell = seed_key(r)
        record = job_fields(r)
        t = int(r["submission_time_s"])
        require(t>=300 and record["arrive_round"]==max(0,(t-301)//300)
                and starts.setdefault((*cell[:3],record["job"]),t)==t,"Changed submission")
        jobs[cell].append(record)
    require(len(windows)==48 and refs.keys()==set(cells(CONTROLS)) and
            sources_map.keys()==jobs.keys()==set(cells(ARMS)),"Incomplete panels")
    blocks = {}
    for c,batch in jobs.items():
        m = windows[c[:3]]
        check_jobs(batch,run_name(c))
        require((c not in refs or sources_map[c]==refs[c]) and signature(batch)==m["inputs"]==sources_map[c]["inputs"]
                and sum(j["input_iter"] for j in batch)==int(m["iterations"])
                and sum(j["input_iter"]*j["batch"] for j in batch)==int(m["samples"])
                and sum(round(j["reference_seconds"]*1000)*j["requested_gpus"] for j in batch)==int(m["requested_gpu_ms"]),
                "Changed workload "+run_name(c))
        blocks[c] = {(c[2],j["job"]):clocks(j) for j in batch}
    return blocks,starts
