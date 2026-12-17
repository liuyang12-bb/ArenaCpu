"""Create or verify the eight Task 4.20 Philly windows. No simulator dependency.

Run with the official LFS checkout in ../philly-traces relative to the project.
Only cluster_job_log is opened inside the tar stream. The saved files never include
original identifiers, absolute per-job timestamps, placements or queue observations.
"""
from collections import Counter
from datetime import datetime
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import tarfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT.parent/"philly-traces/trace-data.tar.gz"
BASE = ROOT/"results/task4_20_source"
MANIFEST = BASE/"manifest.json"
URL = "https://github.com/msr-fiddle/philly-traces"
COMMIT = "29a1b87fa2d9ed80b83c9e3a37f3a88d382b031d"
LFS = "2037ccf63a725a02be718b0e1aeee6142c90b7f62d0d849295120e9f6ba13d2c"
SIZE = 1055988361
SEEDS = tuple(range(58001,58009))
COUNT = 320
ATTRIBUTION = f"""# Philly trace excerpt for Task 4.20

Source: Microsoft Research, Project Fiddle, [Philly traces]({URL}/tree/{COMMIT}),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See the [original license]({URL}/blob/{COMMIT}/LICENSE) and
Jeon et al., [Analysis of Large-Scale Multi-Tenant GPU Clusters for DNN Training
Workloads](https://arxiv.org/abs/1901.05758), USENIX ATC 2019.

Changes made for this experiment include filtering jobs, sorting by submission,
selecting eight contiguous windows within the eligible sequence, replacing IDs with
local aliases, subtracting each window's first submission, calculating the duration
of the sole attempt and counting its GPUs. Each input row contains only those four
derived fields. The derived trace excerpts retain CC BY 4.0 attribution.
The simulated hardware, models and resource profiles are supplied separately.
"""


def require(ok,detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(2**20),b""):
            h.update(block)
    return h.hexdigest()


def encode(data):
    return (json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()


def _array(stream,hasher):
    """Incremental JSON-array decoding, retaining at most a chunk plus one record."""
    import codecs
    decoder = json.JSONDecoder()
    text = codecs.getincrementaldecoder("utf-8-sig")()
    buf,started,ended = "",False,False
    while True:
        block = stream.read(2**20)
        hasher.update(block)
        buf += text.decode(block,final=not block)
        pos = 0
        while pos<len(buf):
            if buf[pos].isspace() or buf[pos]==",":
                pos += 1
            elif not started:
                require(buf[pos]=="[","Expected job array")
                started = True
                pos += 1
            elif buf[pos]=="]":
                ended = True
                pos += 1
            else:
                require(not ended and buf[pos]=="{","Invalid job object")
                try:
                    job,pos = decoder.raw_decode(buf,pos)
                except json.JSONDecodeError:
                    if not block:
                        raise
                    break
                yield job
        buf = buf[pos:]
        require(len(buf)<64*2**20,"Unexpected record size")
        if not block:
            require(ended and not buf,"Truncated job log")
            return


def _eligible(rows):
    stages = ("all","pass","one_attempt","valid_times","submit_le_start","positive_duration",
              "valid_gpu_detail","gpus_1_2_4")
    counts = dict.fromkeys(stages,0)
    statuses,card_counts = Counter(),Counter()
    accepted = []
    seen = set()
    for row in rows:
        counts["all"] += 1
        statuses[row["status"]] += 1
        if row["status"]!="Pass":
            continue
        counts["pass"] += 1
        if len(row["attempts"])!=1:
            continue
        counts["one_attempt"] += 1
        attempt, = row["attempts"]
        try:
            submitted,start,end = [datetime.strptime(t,"%Y-%m-%d %H:%M:%S")
                                  for t in (row["submitted_time"],attempt["start_time"],attempt["end_time"])]
        except (TypeError,ValueError,KeyError):
            continue
        counts["valid_times"] += 1
        if submitted>start:
            continue
        counts["submit_le_start"] += 1
        duration = int((end-start).total_seconds())
        if duration<=0:
            continue
        counts["positive_duration"] += 1
        details = attempt.get("detail") or []
        if not details or not all(x.get("ip") and isinstance(x.get("gpus"),list) for x in details):
            continue
        slots = [(x["ip"],g) for x in details for g in x["gpus"]]
        if not slots or len(set(slots))!=len(slots) or any(not g for _,g in slots):
            continue
        counts["valid_gpu_detail"] += 1
        card_counts[str(len(slots))] += 1
        if len(slots) not in (1,2,4):
            continue
        counts["gpus_1_2_4"] += 1
        seen.add(sha256(row["jobid"].encode()).digest())
        accepted.append((submitted,duration,len(slots)))
    require(len(accepted)==len(seen) and len(accepted)>=COUNT*len(SEEDS),"Insufficient distinct jobs")
    accepted.sort(key=lambda x:x[0])  # Python stable sort preserves source order on ties.
    return accepted,counts,dict(statuses),dict(card_counts)


def _extract():
    require(ARCHIVE.stat().st_size==SIZE and digest(ARCHIVE)==LFS,"Unexpected LFS file")
    with gzip.open(ARCHIVE,"rb") as stream, tarfile.open(fileobj=stream,mode="r|",bufsize=2**20) as tar:
        for member in tar:
            if member.name.rsplit("/",1)[-1]=="cluster_job_log":
                require(member.isfile(),"Unexpected archive member type")
                hasher = sha256()
                with tar.extractfile(member) as source:
                    result = _eligible(_array(source,hasher))
                return dict(member=member.name,member_bytes=member.size,
                            member_sha256=hasher.hexdigest()),result
    raise ValueError("Missing cluster_job_log")


def _window(jobs,i,seed):
    lo,hi = i*len(jobs)//len(SEEDS),(i+1)*len(jobs)//len(SEEDS)
    start = (lo+hi-COUNT)//2
    selected = jobs[start:start+COUNT]
    first = selected[0][0]
    rows = [dict(id=f"w{seed}-{j:03}",arrival=int((submission-first).total_seconds()),
                 duration=duration,gpus=gpus) for j,(submission,duration,gpus) in enumerate(selected)]
    data = encode(rows)
    durations = sorted(r["duration"] for r in rows)
    ties = Counter(r["arrival"] for r in rows)
    stats = dict(sha256=sha256(data).hexdigest(),rows=len(rows),stratum_start=lo,stratum_stop=hi,
                 eligible_start=start,eligible_stop=start+COUNT,first_date=str(first.date()),
                 last_date=str(selected[-1][0].date()),span_s=rows[-1]["arrival"],
                 tied_submissions=len(rows)-len(ties),peak_same_second=max(ties.values()),
                 cards=dict(Counter(str(r["gpus"]) for r in rows)),
                 duration_min_s=durations[0],duration_median_s=median(durations),
                 duration_p95_s=durations[COUNT*95//100-1],duration_max_s=durations[-1],
                 duration_sum_s=sum(durations),gpu_seconds=sum(r["duration"]*r["gpus"] for r in rows))
    return data,stats


def prepare():
    """Read the pinned source, then create once or compare every output byte."""
    member,(jobs,counts,statuses,cards) = _extract()
    require(counts["all"]==117325,"Upstream row count mismatch")
    blobs = {"ATTRIBUTION.md":ATTRIBUTION.encode()}
    windows = {}
    for i,seed in enumerate(SEEDS):
        blobs[f"{seed}.json"],windows[str(seed)] = _window(jobs,i,seed)
    spec = dict(stage="task4_20_source",url=URL,commit=COMMIT,lfs_sha256=LFS,lfs_bytes=SIZE,
                archive=ARCHIVE.name,**member,license="CC BY 4.0",credit="ATTRIBUTION.md",
                attribution_sha256=sha256(blobs["ATTRIBUTION.md"]).hexdigest(),
                code_sha256=digest(Path(__file__)),status_counts=statuses,funnel=counts,
                gpu_counts_before_card_filter=cards,first_eligible_date=str(jobs[0][0].date()),
                last_eligible_date=str(jobs[-1][0].date()),
                time_basis="Naive wall-clock seconds as logged. The job log omits UTC offsets. "
                           "No DST correction. Intervals spanning a clock change may differ by one hour.",
                semantics="Arrival = submission relative to first selected submission. "
                          "Duration = end minus start of sole attempt, without queue or clipping. "
                          "GPU count = distinct host/device pairs in that attempt, not an observed request.",
                selection="Stable sort by submitted_time, then split N eligible jobs at floor(i*N/8). "
                          "Take [floor((lo+hi-320)/2),floor((lo+hi-320)/2)+320) in each stratum. "
                          "All indices zero-based, stop exclusive. Ties retain original order. "
                          "No workload statistics or simulator outputs were used for selection.",
                seeds=list(SEEDS),selected=COUNT*len(SEEDS),windows=windows)
    blobs[MANIFEST.name] = encode(spec)
    if not BASE.exists():
        BASE.mkdir(parents=True)
        for name,blob in blobs.items():
            (BASE/name).write_bytes(blob)
    require(set(blobs)=={p.name for p in BASE.iterdir()} and
            all((BASE/k).read_bytes()==v for k,v in blobs.items()),"Saved Philly excerpts differ")
    return spec


def entries(seed):
    """Read a checked window without needing the original multi-GB dataset."""
    require(type(seed) is int and seed in SEEDS,"Unknown Philly window")
    spec = json.loads(MANIFEST.read_bytes())
    data = (BASE/f"{seed}.json").read_bytes()
    require(spec["lfs_sha256"]==LFS and spec["code_sha256"]==digest(Path(__file__))
            and sha256(data).hexdigest()==spec["windows"][str(seed)]["sha256"],"Source drift")
    rows = json.loads(data)
    require(len(rows)==COUNT and rows[0]["arrival"]==0 and
            all(set(r)=={"id","arrival","duration","gpus"} and r["id"]==f"w{seed}-{i:03}"
                for i,r in enumerate(rows)),"Invalid saved rows")
    return rows


if __name__=="__main__":
    info = prepare()
    print(info["funnel"])
    for s in SEEDS:
        entries(s)
        print(s,info["windows"][str(s)])
