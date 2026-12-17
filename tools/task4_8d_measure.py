"""CPU-only real dataset traversal. One persistent PyTorch process per logical rank.
The benchmark consumes batches but does not execute the GPU-side model.
"""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time
import traceback

for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","RAYON_NUM_THREADS"):
    os.environ[k]="1"
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmark.common.affinity import bind, physical_groups, select_cpus, psutil

BASE=ROOT/"results/task4_8d"
RAW=ROOT/"data/cpu_benchmark/224x224/raw"
IMAGE=RAW/"source/imagenette2/train"
TEXT=ROOT/"data/cpu_benchmark/gpt"
PROTOCOL=ROOT/"docs/task4_8d_protocol.md"
SEED=480404
B=256
LEN=1024
BLOCKS=3


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(f):
    return sha256(f.read_bytes()).hexdigest()


def read(f):
    return json.loads(f.read_bytes())


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def save(f,x):
    f.write_bytes((json.dumps(x,indent=2,allow_nan=False)+"\n").encode())


def sources(smoke):
    photos=RAW/"jpeg_inventory.csv"
    check(read(RAW/"dataset.json")["inventory_sha256"]==sha(photos),"inventory")
    with photos.open(encoding="utf-8-sig") as f:
        data={r["sha256"]:r["relative_path"] for r in csv.DictReader(f) if r["split"]=="train"}
    keys=sorted(data)
    random.Random(481903).shuffle(keys)
    # Remove 4.8C main, warm-up and pressure images in the original order.
    keys=keys[18*B:]
    random.Random(SEED).shuffle(keys)
    check(len(keys)>=BLOCKS*5*B+3*B,"not enough unique images")
    jobs={}
    for k,n in [("back",B),("warm",B),("smoke",B)] + [
           (str(b)+t,c*B) for b in range(1,BLOCKS+1) for t,c in [("pair",1),("quad",4)]]:
        taken,keys=keys[:n],keys[n:]
        jobs[k]=[data[x] for x in taken]
        if k in ("back","warm","smoke") or not smoke:
            for x in taken:
                check(sha(RAW/"source"/data[x])==x,"JPEG digest")
    for name,h in read(TEXT/"manifest.json")["prepared_sha256"].items():
        check(sha(TEXT/name)==h,"input text")
    return jobs


def matrix(smoke=False):
    result=[]
    rng=random.Random(SEED)
    for block in range(1,(1 if smoke else BLOCKS)+1):
        tests=[]
        for pipe in ("standard","augmix"):
            for cores in (1,2):
                for path in ("dp","label","full"):
                    tests.append((pipe,"pair",cores,0,path))
            for peers in ((0,2) if pipe=="augmix" else (0,)):
                for path in ("dp","label","spread"):
                    tests.append((pipe,"quad",1,peers,path))
        for pipe in ("tokens","online"):
            for path in ("dp","full"):
                tests.append((pipe,"text",1,0,path))
        if smoke:
            tests=[v for v in tests if v[1]=="text" or (v[1]=="pair" and v[0]=="standard" and v[2]==1)
                   or (v[1]=="quad" and v[3]==2)]
        rng.shuffle(tests)
        result.extend((block,*v) for v in tests)
    return result


def route(case,cpus):
    block,pipe,shape,cores,peers,path=case
    world=4 if shape=="quad" else 2
    dp=world if path=="dp" else world//2
    roles=[]
    for rank in range(world):
        node=0 if shape=="pair" else rank//(world//2)
        cpu=cpus[rank if shape=="pair" and cores==2 else node]
        if path=="spread":
            part,stage=divmod(rank,2)
        else:
            stage,part=divmod(rank,dp)
        fields="both" if path=="dp" else ("inputs" if not stage else "labels")
        metadata=stage and path in ("label","spread")
        roles.append((rank,node,cpu,dp,part,fields,bool(metadata)))
    return roles


def pack(block,n):
    index=read(TEXT/"offsets.json")
    random.Random(SEED+block).shuffle(index)
    pos=off=0
    stream=[]
    for _ in range(n):
        seq=[]
        need=LEN+1
        while need:
            x=index[pos%len(index)]
            take=min(x[3]-off,need)
            seq.append((x,off,take))
            need-=take
            off+=take
            if off==x[3]:
                pos+=1
                off=0
        stream.append(seq)
    return stream


class Source:
    def __init__(self,jobs):
        import torch, numpy as np
        from torchvision import transforms as T
        from torchvision.datasets import ImageFolder
        from benchmark.gpt.tokenizer import encoding
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        self.t=torch
        self.img=ImageFolder(str(IMAGE))
        mapping={str(Path(p).relative_to(RAW/"source")).replace(chr(92),"/"):i
                 for i,(p,y) in enumerate(self.img.samples)}
        self.ids={k:[mapping[p] for p in vs] for k,vs in jobs.items()}
        self.streams={b:pack(b,4*B) for b in range(1,BLOCKS+1)}
        self.tokens=np.memmap(TEXT/"tokens.i32",dtype="<i4",mode="r")
        self.text=(TEXT/"text.utf8").open("rb")
        self.enc=encoding(TEXT)
        self.aug={k:T.Compose([T.RandomResizedCrop(224,antialias=True),T.RandomHorizontalFlip()]
            +([T.AugMix()] if k=="augmix" else [])+[T.PILToTensor(),T.ConvertImageDtype(torch.float),
             T.Normalize((.485,.456,.406),(.229,.224,.225))]) for k in ("standard","augmix")}

    def config(self,case,meta,key,n):
        self.block,self.pipe,self.shape,*_=case
        self.n,self.meta,self.key=n,meta,key
        self.reads=0
        if self.shape!="text":
            self.img.transform=self.aug[self.pipe]

    def __len__(self):
        return self.n

    def __getitem__(self,i):
        if self.shape!="text":
            idx=self.ids[self.key][i]
            if self.meta:
                return i,self.img.targets[idx]
            self.t.random.default_generator.manual_seed(SEED+self.block*10000+i)
            x,y=self.img[idx]
            self.reads+=1
            return i,y,x
        toks=[]
        for (p,sz,base,n),off,take in self.streams[self.block][i]:
            if self.pipe=="online":
                self.text.seek(p)
                ids=self.enc.encode_ordinary(self.text.read(sz).decode("utf8"))+[self.enc.eot_token]
                check(len(ids)==n,"token count")
                toks.extend(ids[off:off+take])
            else:
                toks.extend(self.tokens[base+off:base+off+take].tolist())
        x=self.t.tensor(toks,dtype=self.t.long)
        self.reads+=1
        return i,x[1:],x[:-1]


def rank_worker(c,jobs,initial):
    try:
        bind([initial])
        src=Source(jobs)
        from torch.utils.data import DataLoader,DistributedSampler
        c.send(("up",os.getpid()))
        while True:
            msg=c.recv()
            if msg is None:
                break
            case,role,key,n=msg
            rank,node,cpu,replicas,part,fields,meta=role
            bind([cpu])
            src.config(case,meta,key,n)
            sample=DistributedSampler(src,num_replicas=replicas,rank=part,shuffle=False,drop_last=True)
            batch=DataLoader(src,sampler=sample,batch_size=8,num_workers=0,drop_last=True)
            c.send("ready")
            check(c.recv()=="go","go")
            begin=time.perf_counter_ns()
            c0=time.process_time_ns()
            ids=[]
            labels=[]
            marks=[]
            for item in batch:
                ids.extend(item[0].tolist())
                if case[2]=="text":
                    x,y=item[2],item[1]
                    for a,b in zip(x.numpy(),y.numpy()):
                        marks.append(sha256(a.tobytes()+b.tobytes()).hexdigest()[:16])
                else:
                    labels.extend(item[1].tolist())
                    if not meta:
                        for a in item[2][:,:,::32,::32].numpy():
                            marks.append(sha256(a.tobytes()).hexdigest()[:16])
            used=time.process_time_ns()-c0
            stop=time.perf_counter_ns()
            c.send(dict(rank=rank,node=node,affinity=psutil.Process().cpu_affinity(),
                        pid=os.getpid(),fields=fields,metadata=meta,ids=ids,labels=labels,
                        sha16=marks,reads=src.reads,begin=begin,end=stop,cpu_ns=used))
    except BaseException:
        c.send(("error",traceback.format_exc()))
        raise
    finally:
        c.close()


def other(c,cpu,paths,count):
    try:
        bind([cpu])
        from PIL import Image
        c.send(("up",os.getpid()))
        while True:
            offset=c.recv()
            if offset is None:
                break
            while not c.poll():
                with Image.open(RAW/"source"/paths[(offset+count.value)%len(paths)]) as f:
                    img=f.convert("RGB").resize((224,224),Image.Resampling.BILINEAR)
                    _=img.tobytes()
                count.value+=1
            check(c.recv()=="stop","peer stop")
            c.send(psutil.Process().cpu_affinity())
    except BaseException:
        c.send(("error",traceback.format_exc()))
        raise
    finally:
        c.close()


def recv(c):
    check(c.poll(240),"process timeout")
    ans=c.recv()
    if isinstance(ans,tuple) and ans[0]=="error":
        raise RuntimeError(ans[1])
    return ans


def trial(case,cs,others,cpus,smoke=False,warm=False):
    block,pipe,shape,cores,peers,path=case
    n=32 if smoke or warm else (B if shape=="pair" else 4*B)
    key="warm" if warm else "smoke" if smoke else str(block)+shape
    roles=route(case,cpus)
    ranks=cs[:len(roles)]
    for c,role in zip(ranks,roles):
        c.send((case,role,key,n))
    check(all(recv(c)=="ready" for c in ranks),"ready")
    active=others if peers else []
    for i,(c,t) in enumerate(active):
        t.value=0
        c.send(29*i)
    wait=time.monotonic()+30
    while any(t.value<3 for c,t in active):
        check(time.monotonic()<wait,"peer warmup")
        time.sleep(.04)
    initial=[t.value for c,t in active]
    start=time.perf_counter_ns()
    for c in ranks:
        c.send("go")
    entries=[recv(c) for c in ranks]
    steps=[t.value-v for (c,t),v in zip(active,initial)]
    for c,t in active:
        c.send("stop")
    for i,(c,t) in enumerate(active):
        check(recv(c)==[cpus[i//2]] and steps[i]>0,"inactive peer")
    hashes={}
    targets={}
    for r,(_,_,cpu,f,j,_,meta) in zip(entries,roles):
        ids=r["ids"]
        check(r["affinity"]==[cpu] and ids==list(range(j,n,f)),"sampler")
        check(start<=r["begin"]<r["end"] and r["reads"]==len(r["sha16"])==(0 if meta else len(ids)),"clock")
        for k,v in zip(ids,r["sha16"]):
            check(hashes.setdefault(k,v)==v,"mismatched decode")
        for k,v in zip(ids,r["labels"]):
            check(targets.setdefault(k,v)==v,"mismatched label")
    check(len(hashes)==n and (shape=="text" or len(targets)==n),"coverage")
    stamp_hash=sha256(str((sorted(hashes.items()),sorted(targets.items()))).encode()).hexdigest()
    duration=(max(r["end"] for r in entries)-start)*1e-9
    return dict(case=case,n=n,content=stamp_hash,rank_data=entries,start=start,
                elapsed=duration,rate=n/duration,peer_images=steps,completed=stamp())

def run(out,smoke):
    from importlib.metadata import version
    out.mkdir(exist_ok=True,parents=True)
    check(not any(out.iterdir()),"Need an empty output folder")
    allowed=psutil.Process().cpu_affinity()
    groups=physical_groups(allowed)
    cpus=select_cpus(groups,3,"physical")
    jobs=sources(smoke)
    seq=matrix(smoke)
    inputs=[PROTOCOL,Path(__file__).resolve(),ROOT/"benchmark/common/affinity.py",
            ROOT/"benchmark/gpt/tokenizer.py",ROOT/"benchmark/prepare_data.py",
            RAW/"dataset.json",RAW/"jpeg_inventory.csv",TEXT/"manifest.json",
            ROOT/"results/task4_8/catalog/strict_candidates.csv"]
    plan=dict(start=stamp(),smoke=smoke,python=sys.version,seed=SEED,cpus=cpus,groups=groups,
        versions={k:version(k) for k in ("torch","torchvision","numpy","pillow","psutil","tiktoken")},
        trials=seq,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in inputs},
        photos={k:sha256("\n".join(v).encode()).hexdigest() for k,v in jobs.items()})
    save(out/"plan.json",plan)
    ctx=mp.get_context("spawn")
    pool=[]
    cs=[]
    back=[]
    def add(func,*args):
        c,s=ctx.Pipe()
        proc=ctx.Process(target=func,args=(s,*args),daemon=True)
        proc.start()
        s.close()
        pool.append((c,proc))
        return c
    seconds=time.monotonic()
    print("Boot",len(seq),plan["versions"],cpus,flush=True)
    seen={}
    try:
        for i in range(4):
            cs.append(add(rank_worker,jobs,cpus[i//2]))
        for i in range(4):
            t=ctx.RawValue("i",0)
            back.append((add(other,cpus[i//2],jobs["back"],t),t))
        for c,p in pool:
            check(recv(c)==("up",p.pid),"startup")
        bind([cpus[-1]])
        for pipe,shape in [("standard","quad"),("augmix","quad"),("online","text"),("tokens","text")]:
            trial((1,pipe,shape,1,0,"dp"),cs,back,cpus,warm=True)
        print("Ready",round(time.monotonic()-seconds,1),flush=True)
        with (out/"trials.jsonl").open("x",encoding="utf8",newline="\n") as f:
            for i,case in enumerate(seq,1):
                r=trial(case,cs,back,cpus,smoke=smoke)
                key=(case[0],case[2],case[1] if case[2]!="text" else "text")
                check(seen.setdefault(key,r["content"])==r["content"],"consistency")
                f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
                f.flush()
                print(i,*case,round(r["rate"],2),round(time.monotonic()-seconds,2),flush=True)
    finally:
        for c,p in pool:
            if p.is_alive():
                try:
                    c.send(None)
                except OSError:
                    pass
        for c,p in pool:
            p.join(20)
            c.close()
        bind(allowed)
    check(all(p.exitcode==0 for _,p in pool),"worker exits")
    check(all(sha(ROOT/f)==v for f,v in plan["inputs"].items()),"source changed")
    save(out/"complete.json",dict(stop=stamp(),seconds=time.monotonic()-seconds,trials=len(seq),
        plan=sha(out/"plan.json"),log=sha(out/"trials.jsonl")))
    print("Complete",len(seq))


if __name__=="__main__":
    mp.freeze_support()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=BASE/"measure")
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    run(args.out,args.smoke)
