"""Re-read each physical execution ledger with 4.24A's occupancy and input accounting."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import sleep
import json

from task4_14_stats import render, digest, require
from task4_24a_ledger import log_counts

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"results/task4_24c"


def read(path):
    return json.loads(path.read_bytes())


def one(path,tag):
    saved=read(path)
    summary=saved["data"]["run"]
    jobs=saved["data"]["jobs"]
    run=ROOT/summary["file"]
    require(saved["tag"]["protocol"]==tag and summary["complete_sha256"]==digest(run/"complete.json"),
            "Changed source "+run.name)
    receipt=read(run/"complete.json")
    require(receipt["files"]["rounds.jsonl.gz"]==digest(run/"rounds.jsonl.gz"),"Changed rounds")
    usage=log_counts(run,jobs)
    for k,other in (("gpu_rounds","slot_gpu_rounds"),("job_rounds","job_rounds"),
                    ("fallback_gpu_rounds","fallback_gpu_rounds"),("input_binding_actual","input_binding_actual")):
        require(usage[k]==summary[other],"Round count drift")
    require(usage["rounds"]*128==summary["capacity_gpu_rounds"],"Available cards")
    return dict(run=run.name,workload=summary["workload"],scene=summary["scene"],seed=summary["seed"],
                arm=summary["arm"],complete_sha256=summary["complete_sha256"],**usage)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--watch",action="store_true")
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    protocol=BASE/"protocol.json"
    stamp=digest(protocol)
    names=["_".join(map(str,c)) for c in read(protocol)["cells"]]
    pending=names.copy()
    data={}
    while pending:
        ready=[k for k in pending if (BASE/"checks"/(k+".json")).exists()]
        if not ready:
            require(a.watch,"Still waiting for "+pending[0])
            sleep(6)
            continue
        for key in ready:
            try:
                data[key]=one(BASE/"checks"/(key+".json"),stamp)
            except json.JSONDecodeError:
                if a.watch:
                    sleep(1)
                    continue
                raise
            pending.remove(key)
            if len(data)%16==0:
                print(len(data),key,flush=True)
    require(len(data)==168 and stamp==digest(protocol),"Missing cells")
    raw=render([data[k] for k in names])
    dest=BASE/"resources.csv"
    if a.verify:
        require(dest.read_bytes()==raw,"Different resource counts")
    else:
        dest.write_bytes(raw)
    print(len(data),sha256(raw).hexdigest())


if __name__=="__main__":
    main()
