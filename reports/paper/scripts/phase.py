"""Decompose resident job time at the end of the submission interval.
Aligned series cover every job including those arriving before t=0 and remaining in queue.
The last (empty) snapshot is not a simulated service interval.
"""
from bench_evidence import ROOT
from pathlib import Path
from hashlib import sha256
import csv, json, statistics as st
from collections import Counter
b=ROOT/'results/task4_5'
out=Path(__file__).resolve().parents[1]
audit=json.loads((b/'audit.json').read_bytes())
aligned={}; phases=[]
for sc in ('balanced','ordinary','high'):
    for arm in ('share_fifo','joint_fifo','joint_short'):
        total=pre=0
        joined=Counter()
        for s in range(4601,4609):
            d=b/'runs'/f'{sc}_s{s}_{arm}'
            def read(name):
                raw=(d/name).read_bytes()
                if sha256(raw).hexdigest()!=audit['files'][d.name][name]:
                    raise ValueError(d/name)
                return json.loads(raw)
            L=read('run.json')['rounds']
            records=read('jobs.json')
            assert len(records)==320
            events=Counter()
            for j in records:
                a=j['arrive_round']; f=j['completion_time_s']//300-1
                assert a<L and (f-a)*300==j['jct_s'] and j['remaining_iterations']==0
                events[a-L]+=1;events[f-L]-=1
                total+=(f-a)*5;pre+=(min(f,L)-a)*5
            n=0
            for t in range(min(events),max(events)+1):
                n+=events[t];joined[t]+=n
            assert n==0
        assert sum(joined.values())*5==total and sum(v for k,v in joined.items() if k<0)*5==pre
        if sc=='balanced':
            aligned[arm]=joined
        print(sc,arm,pre/2560,(total-pre)/2560)
        phases.append([sc,arm,pre/2560,(total-pre)/2560,total/2560,
                       'results/task4_5/runs/'+sc+'_s{4601..4608}_'+arm+'/jobs.json + run.json'])
with (out/'phase.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['scenario','policy','submission_min_per_job','drain_min_per_job','JCT_min_per_job','source']);w.writerows(phases)
with (out/'unfinished.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['minutes_relative_to_cutoff',*aligned])
    for k in range(min(map(min,aligned.values())),max(map(max,aligned.values()))+1):
        w.writerow([k*5,*[v[k]/8 for v in aligned.values()]])
print('window-aligned counts',[(k,min(v),max(v),v[0]/8) for k,v in aligned.items()])
