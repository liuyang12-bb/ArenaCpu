"""Python 3.10+. Read original ledgers, validate provenance, and rebuild the report CSV.
Does not import any scheduler, modify any inputs, or deserialize pickles.
"""
import csv, gzip, json, math, random, statistics as st
from collections import Counter
from pathlib import Path
from hashlib import sha256
import bench_evidence as be
ROOT=be.ROOT
OUT=Path(__file__).resolve().parents[1]
B=ROOT/'results/task4_5'
A=ROOT/'results/task4_4'
seeds=range(4601,4609)
rows=[]
def read(p): return json.loads(p.read_bytes())
def hashof(p): return sha256(p.read_bytes()).hexdigest()
def check(ok,msg):
    if not ok: raise ValueError(str(msg))
def push(exp,cfg,k,x,u,src,n=8,ci=(None,None)):
    rows.append(dict(experiment=exp,config=cfg,metric=k,value=x,unit=u,n=n,lo95=ci[0],hi95=ci[1],source=src))
def lines(p):
    with gzip.open(p) as f:
        for line in f: yield json.loads(line)
def pct(a,b): return 100*(b-a)/b
def p95(a): return sorted(a)[(95*len(a)+99)//100-1]
def index(path,keys):
    with path.open(encoding='utf-8-sig') as f: return {tuple(r[k] for k in keys):r for r in csv.DictReader(f)}
rng=random.Random(3301)
samples=[rng.choices(range(8),k=8) for _ in range(5000)]
versions={}; sigs={}
def ledgers(d,audit,s):
    def checked(file):
        check(hashof(d/file)==audit['files'][d.name][file],d/file)
        return read(d/file)
    jobs=sorted(checked('jobs.json'),key=lambda j:j['job'])
    check(len({r['job'] for r in jobs})==len(jobs)==320,d)
    keys='job arrive_round batch model_key input_iter requested_gpus template k_samples_per_s reference_device_key reference_seconds'.split()
    ids=[tuple(j[k] for k in keys) for j in jobs]
    check(sigs.setdefault(s,ids)==ids,('different inputs',d))
    for r in jobs:
        start=300*(1+r['arrive_round'])
        check(r['jct_s']==r['completion_time_s']-start and r['remaining_iterations']==r['debt_s']==0
              and 0<=r['start_time_s']-start<=r['queue_s']<r['jct_s'],(d,r['job']))
    return jobs,checked
def comparison(exp,p,q,blocks,src,expected=None):
    x,y=blocks[p],blocks[q]
    l=[sum(t['jct_s'] for t in group) for group in x]
    h=[sum(t['jct_s'] for t in group) for group in y]
    gain=pct(sum(l),sum(h))
    distr=sorted(pct(sum(l[i] for i in w),sum(h[i] for i in w)) for w in samples)
    ci=(distr[124],distr[4874])
    if expected is not None:
        for k,v in zip(('gain_pct','lo95','hi95'),(gain,*ci)):
            check(math.isclose(float(expected[k]),v,abs_tol=1e-7),(p,q,k,v,expected[k]))
    label=p+' vs '+q
    push(exp,label,'mean_JCT_reduction',gain,'%',src,ci=ci)
    for threshold in (20,25):
        push(exp,label,'above_'+str(threshold),sum(pct(a,b)>threshold for a,b in zip(l,h)),'windows',src)
    paired=[(a['jct_s'],b['jct_s']) for block,ref in zip(x,y) for a,b in zip(block,ref)]
    for key,f in [('slower',lambda a,b:a>b),('slower_over_10pct',lambda a,b:10*a>11*b)]:
        push(exp,label,key,sum(f(a,b) for a,b in paired),'jobs',src)
    if exp.startswith('task4_5'):
        for s,v,t in zip(seeds,l,h): push(exp,label,'JCT_reduction_s'+str(s),pct(v,t),'%',src,1)
        if sum(l)!=sum(h):
            def drain(group):
                return sum(max(0,t['jct_s']-300*(versions[s]-t['arrive_round'])) for s,block in zip(seeds,group) for t in block)
            push(exp,label,'net_savings_after_submission',100*(drain(y)-drain(x))/(sum(h)-sum(l)),'%',src)
    print(exp,label,'%.3f [%.3f,%.3f]'%(gain,*ci))
def times(exp,p,blocks,src):
    allj=sum(blocks,[])
    ts=[j['jct_s']/60 for j in allj]; q=[j['queue_s']/60 for j in allj]
    push(exp,p,'completed',len(ts),'jobs',src)
    for k,x in [('mean_JCT',st.mean(ts)),('median_JCT',st.median(ts)),('P95_JCT',p95(ts)),
                ('mean_queue',st.mean(q)),('P95_queue',p95(q)),('mean_run',st.mean(ts)-st.mean(q))]:
        push(exp,p,k,x,'min',src)
def example(d,jobs):
    a=next(r for r in lines(d/'rounds.jsonl.gz') if r['round']==18)
    plan=read(ROOT/be.CAT)
    for e in a['running']:
        if e['nodes'][0][0]!='node_30': continue
        uid=e['job']; j=jobs[int(uid[-3:])-1]; g=e['gpu_samples_per_s']
        check(e['gpu']=='a10' and len(e['nodes'])==1 and e['nodes'][0][1]==1,uid)
        def score(c):
            f=plan['templates'][j['template']]['fractions'][plan['cpu_per_gpu'].index(c)][0]
            return min(g,f*j['k_samples_per_s']/j['requested_gpus'])
        c=e['nodes'][0][2]
        check(math.isclose(score(c),e['effective_samples_per_s']),uid)
        for k,v,u in [('assigned_cpu',c,'cores'),('assigned_cache',e['nodes'][0][3],'GB'),('GPU',g,'samples/s'),
                     ('fixed_6c_rate',score(6),'samples/s'),('actual_rate',score(c),'samples/s')]:
            push('task4_5_s4601_r18',uid,k,v,u,str(d.relative_to(ROOT).as_posix())+'/rounds.jsonl.gz + jobs.json + '+be.CAT,1)
    for k,v in read(d/'bridge.json')['moves'][0].items():
        if isinstance(v,(int,float)):push('task4_5_s4601_r2','job_009 -> job_023',k,v,'s' if k.endswith('_s') else 'score' if k=='gain' else 'count',d.relative_to(ROOT).as_posix()+'/bridge.json',1)
def main():
    plan=read(B/'freeze.json'); audit=read(B/'audit.json')
    check(audit['freeze_sha256']==hashof(B/'freeze.json') and audit['complete_matrix'] and audit['runs']==240,'audit')
    for k,v in plan['modules'].items():check(hashof(ROOT/'tools'/(k+'.py'))==v,k)
    check(hashof(ROOT/'docs/task4_5_protocol.md')==plan['protocol_sha256'],'protocol')
    for k,u in [('runs','replays'),('rounds','rounds'),('jobs','job records'),('budget_violations','violations'),
                ('mq_violations','violations'),('rate_mismatches','mismatches')]:
        push('task4_5_audit','all',k,audit[k],u,'results/task4_5/audit.json')
    for k in ('budget_violations','mq_violations','rate_mismatches'):
        check(audit[k]==0,k)
    truth=index(B/'summary.csv',['scenario','policy','control'])
    actions=index(B/'actions.csv',['scenario','policy'])
    for s in seeds:
        meta=plan['inputs'][f'm30_l3_s{s}']; versions[s]=meta['rounds']
        for k,u in [('rounds','submission rounds'),('realized_load','ratio'),('jobs','jobs')]:
            push('task4_5_inputs',str(s),k,meta[k],u,'results/task4_5/freeze.json',1)
        path=ROOT/f'results/task4_3/holdout/inputs/m30_l3_s{s}'
        for file,k in [('simulate_trace_philly.csv','trace_sha256'),('sim_cluster_spec.json','topology_sha256'),('labels.json','labels_sha256')]:
            check(hashof(path/file)==meta[k],file)
    for sc in plan['scenarios']:
        exp='task4_5_'+sc; blocks={}; prefix='results/task4_5/runs/'+sc+'_s{seed}_'
        for p in plan['policies']:
            blocks[p]=[]; src=prefix+p+'/'; count=Counter(); latency=[]; levels={k:[] for k in (1,2,3)}
            detail=sc=='balanced' and p in ('joint_fifo','share_fifo','joint_short')
            for s in seeds:
                d=ROOT/src.format(seed=s)
                jobs,checked=ledgers(d,audit,s); blocks[p].append(jobs)
                run=checked('run.json'); met=checked('metrics.json')
                info=plan['inputs'][f'm30_l3_s{s}']
                lab=B/'levels'/f'{sc}_s{s}.json'
                check(run['variant']==p and run['mq_period']==plan['periods'][sc] and run['freeze_sha256']==audit['freeze_sha256']
                    and all(run[k]==plan['oracle'][k] for k in ('arena_db_sha256','arena_commit','catalog_sha256'))
                    and run['execution_policy']==('share' if p.startswith('share') else 'active')
                    and hashof(lab)==run['levels_sha256']==plan['levels'][lab.name] and run['rounds']==versions[s]
                    and all(run[k]==info[k] for k in ('trace_sha256','topology_sha256','labels_sha256'))
                    and run['catalog_sha256']==hashof(ROOT/be.CAT)
                    and (run['cpu'],run['ram'],run['supply'],run['overhead'],run['input_map'])==(6,62.5,1.1,'arena','cards')
                    and met['completed']==met['submitted']==320 and met['stop_reason']=='drained',d)
                labels=read(lab)
                for r in jobs: levels[labels[r['job']]].append(r['jct_s']/60)
                check(max(r['completion_time_s'] for r in jobs)==300*met['rounds'],d)
                if not detail:continue
                if p=='joint_short' and s==4601:example(d,jobs)
                dur=checked('schedule.json')['durations_s']
                check(len(dur)==met['rounds'],d)
                for log in ['slots.jsonl.gz','rounds.jsonl.gz']:
                    check(hashof(d/log)==audit['files'][d.name][log],log)
                for event in lines(d/'slots.jsonl.gz'):
                    latency.append(dur[event['round']])
                    before={j for n in event['before'].values() for j in n if j}
                    after=Counter(j for n in event['after'].values() for j in n if j)
                    for j in event['changed']:
                        if j in before and j in after:
                            count['reconfigurations']+=1; count['reconfiguration_s']+=min(40,10*after[j])
                count['available_rounds']+=len(dur)-1
                for stamp in lines(d/'rounds.jsonl.gz'):
                    for job in stamp['running']:
                        for node,w,c,m in job['nodes']:
                            count['GPU']+=w;count['CPU']+=c;count['cache']+=m
                if p.startswith('joint'):
                    bridge=checked('bridge.json')
                    count.update(bridge['events']); count['solves']+=bridge['lp']['solves']
                    count['allocator_s']+=bridge['host_allocation_wall_s']
            times(exp,p,blocks[p],src+'jobs.json')
            for tier,v in levels.items():push(exp,p,'initial_Q%d_mean_JCT'%tier,st.mean(v),'min',src+'jobs.json + levels')
            if detail:
                ref=actions[sc,p]
                for k,m in [('reconfigurations','slot_reconfigs'),('reconfiguration_s','slot_reconfig_s'),('GPU','slot_gpu_rounds')]:
                    check(count[k]==int(ref[m]),(p,k,count[k],ref[m]))
                    push(exp,p,k,count[k],{'GPU':'GPU-rounds','reconfiguration_s':'s'}.get(k,'events'),src+'slots.jsonl.gz + rounds.jsonl.gz')
                for k,cap in [('GPU',128),('CPU',768),('cache',8000)]:
                    push(exp,p,k+'_allocated',100*count[k]/(cap*count['available_rounds']),'% of capacity-time',src+'rounds.jsonl.gz')
                for k,v in [('mean_decision_s',st.mean(latency)),('p95_decision_s',p95(latency))]:
                    check(math.isclose(v*1000,float(ref[k[:-1]+'ms'])),k)
                    push(exp,p,k,v,'s per event',src+'schedule.json + slots.jsonl.gz')
                if p.startswith('joint'):
                    for k in 'first_proposals first_accepted fit_multiple fit_changed pair_trials pair_commits pair_swap pair_grow pair_htc solves allocator_s'.split():
                        push(exp,p,k,count[k],'s' if k=='allocator_s' else 'events',src+'bridge.json')
        for (g,p,q),data in truth.items():
            if g==sc:comparison(exp,p,q,blocks,prefix+p+'/jobs.json | '+prefix+q+'/jobs.json',data)
    old=read(A/'audit.json'); hist={}; sources={}
    for p in ('share','priority','no_cpu','no_cache','no_preview','no_cross','no_transfer','resource'):
        path={'priority':'task4_3/runs/m30_l3_c6','share':'task4_3/holdout/runs/m30_l3_c6_free'}.get(p,'task4_4/runs/m30_l3_c6')
        src='results/'+path+'_s{seed}_'+p
        hist[p]=[ledgers(ROOT/src.format(seed=s),old,s)[0] for s in seeds]
        sources[p]=src+'/jobs.json';times('task4_4',p,hist[p],sources[p])
    for q in hist:
        if q!='priority': comparison('task4_4','priority',q,hist,sources['priority']+' | '+sources[q])
    comparison('task4_4','resource','share',hist,sources['resource']+' | '+sources['share'])
    rows.extend(be.compute());rows.extend(be.exposure())
    with (OUT/'arena_resource_aware_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Checked',len(sigs),'input windows and wrote',len(rows),'metrics')
if __name__=='__main__':main()
