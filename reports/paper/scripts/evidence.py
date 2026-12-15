"""Regenerate the data accompanying this briefing from the existing archives, without simulations."""
from pathlib import Path
import csv,json,gzip,statistics as st,math,hashlib
o=Path(__file__).resolve().parents[1]
root=o.parents[1]
if (root/'ArenaCpu-publish').is_dir():root=root/'ArenaCpu-publish'
def read(p):return json.loads(p.read_bytes())
def check(p,digest):
    if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError(p)
def csvrows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
res=root/'results/task4_5'
a=read(res/'audit.json')
check(res/'freeze.json',a['freeze_sha256'])
p=root/'data/arena/optimal_records.csv'
profiles=read(root/'data/arena/task2_9/host_profiles.json')
check(p,profiles['sources']['optimal']['sha256'])
gpu=[r for r in csvrows(p) if r['model_key']=='moe_690M_256' and r['num_hosts']=='1'
     and (r['gpu_type'],r['num_gpus']) in [('a10','1'),('a10','2'),('a100','1')]]
for r in gpu:assert abs(256/float(r['iteration_time_s'])-float(r['throughput_samples_per_s']))<1e-6
assert len(gpu)==3
path=res/'runs/balanced_s4601_joint_short'
for f in ['bridge.json','jobs.json','rounds.jsonl.gz']:check(path/f,a['files'][path.name][f])
jobs={v['job']:v for v in read(path/'jobs.json')}
move,=[z for z in read(path/'bridge.json')['moves'] if z['round']==18 and z['donor']=='job_112' and z['receiver']=='job_025']
assert move['kind']=='swap' and move['idle']==0
case={}
with gzip.open(path/'rounds.jsonl.gz') as f:
    for line in f:
        event=json.loads(line);i=event['round']
        if i<17:continue
        if i>18:break
        for r in event['running']:
            j=r['job']
            if j not in ('job_025','job_046','job_112'):continue
            node,n,c,m=r['nodes'][0]
            assert len(r['nodes'])==1 and n==1 and m==62.5 and jobs[j]['model_key']=='moe_690M_256'
            meta=jobs[j]
            def supply(cpu):
                ratio=profiles['templates'][meta['template']]['fractions'][profiles['cpu_per_gpu'].index(cpu)][0]
                return ratio*meta['k_samples_per_s']/meta['requested_gpus']
            g=r['gpu_samples_per_s'];v=r['effective_samples_per_s']
            assert abs(min(g,supply(c))-v)<1e-6
            case[str(i)+'_'+j[-3:]]=dict(node=node,gpu=r['gpu'].upper(),cpu=c,cache_gb=m,gpu_rate=g,
                    effective=v,supply=supply(c),fixed_six_core_rate=min(g,supply(6)),template=meta['template'])
assert len(case)==6
stats={}
for s in ('balanced','ordinary','high'):
    for policy in ('share_fifo','joint_fifo','joint_short','share_short','joint_backfill'):
        allrows=[]
        for seed in range(4601,4609):
            folder=res/f'runs/{s}_s{seed}_{policy}'
            check(folder/'jobs.json',a['files'][folder.name]['jobs.json'])
            block=read(folder/'jobs.json')
            assert len(block)==320 and all(r['remaining_iterations']==0 for r in block)
            for r in block:assert r['completion_time_s']-300*(r['arrive_round']+1)==r['jct_s']
            allrows.extend(block)
        times=[r['jct_s']/60 for r in allrows]
        wait=[r['queue_s']/60 for r in allrows]
        mean=st.mean(times);q=st.mean(wait)
        stats[s+'_'+policy]=dict(jobs=len(allrows),jct=mean,queue=q,run=mean-q,p95=sorted(times)[math.ceil(.95*len(times))-1],
            reduction_pct=0 if policy=='share_fifo' else 100*(1-mean/stats[s+'_share_fifo']['jct']))
evidence=dict(gpu_database=gpu,case=case,move=move,stats=stats,units='Job times in minutes; training and supply rates in samples/s',
    provenance=['data/arena/optimal_records.csv','data/arena/task2_9/host_profiles.json',
    'results/task4_5/runs/balanced_s4601_joint_short/bridge.json + rounds.jsonl.gz',
    'results/task4_5/runs/{scenario}_s{4601..4608}_{policy}/jobs.json'])
(o/'evidence.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False),encoding='utf-8')
print(len(case),'observations;',len(stats)*8,'paired replay ledgers checked')
