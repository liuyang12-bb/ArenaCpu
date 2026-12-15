"""Explain actual launch order, promotions and the difference from the original FIFO attempt order."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from task2_8_prepare import digest,read_json,write_json
from task3_1_audit import require
from task3_3_load import write_csv
import task4_5_matrix as m
from task4_3_audit import expected
from task4_2_audit import CATALOG,ORACLE


def example(base):
    """First event with both a successful same-level backfill and a lower-level stop."""
    c=m.Cell("balanced",4601,"joint_backfill")
    path=m.folder(base,c)
    labels=m.levels(base,c)
    jobs={r["job"]:r for r in read_json(path/"jobs.json")}
    rates,catalog=read_json(ORACLE/"gpu_rates.json"),read_json(CATALOG)
    def minutes(j):
        r=jobs[j]
        return expected(r,r["input_iter"]*r["batch"],rates,catalog,{},0)/60
    for event in read_json(path/"queues.json"):
        if event["stop"]!="blocked":
            continue
        attempts=event["attempts"]
        failed=next(i for i,(_,ok) in enumerate(attempts) if not ok)
        later=next((j for j,ok in attempts[failed+1:] if ok),None)
        if later is None:
            continue
        t=event["round"]
        levels=dict(zip(event["ready"],event["levels"],strict=True))
        head=attempts[failed][0]
        lower=min((j for j in levels if levels[j]>levels[head]),key=minutes)
        require(levels[later]==levels[head] and lower not in {j for j,_ in attempts},"Illegal backfill")
        roles={"first_failed":head,"same_level_start":later,"fastest_excluded":lower}
        return dict(run=path.name,round=t,first_attempts=attempts[:failed+2],
                    ready=len(levels),attempt_count=len(attempts),stop=event["stop"],
                    jobs=[dict(role=role,job=j,initial=labels[j],effective=levels[j],
                               arrival=jobs[j]["arrive_round"],start=jobs[j]["start_time_s"]//300-1,
                               model=jobs[j]["model_key"],estimated_minutes=minutes(j))
                          for role,j in roles.items()])
    raise ValueError("No example found in the pinned window")


def cases(event,labels):
    bands=defaultdict(list)
    for j,k in zip(event["ready"],event["levels"],strict=True):
        bands[k].append(j)
    count=Counter(events=1,eligible_events=int(bool(bands)),multi_level_events=int(len(bands)>1),
                  changed_events=0,first_changed_events=0,branch_events=0,changed_after_failure=0,
                  early_launches=0,backfill_starts=0,promoted=0,initial_lower_ahead=0,starts=0,
                  levels_2_to_1=0,levels_3_to_2=0,levels_3_to_1=0,level1_from_promotions=0)
    seen=set()
    blocked=False
    for j,ok in event["attempts"]:
        band=min(k for k,group in bands.items() if group)
        group=bands[band]
        require(j in group and j not in seen,"Cross-tier attempt")
        out_of_order=group[0]!=j
        if out_of_order:
            count["changed_events"]=1
            count["first_changed_events"]|=int(not seen)
            count["changed_after_failure"]|=int(blocked)
        if blocked and len(group)>1:
            count["branch_events"]=1
        if ok:
            count["starts"]+=1
            count["early_launches"]+=out_of_order
            count["backfill_starts"]+=blocked
            if band<labels[j]:
                count["promoted"]+=1
                count[f"levels_{labels[j]}_to_{band}"]+=1
                count["level1_from_promotions"]+=int(band==1)
            if any(labels[other]<labels[j] for other in group):
                count["initial_lower_ahead"]+=1
        else:
            blocked=True
        group.remove(j)
        seen.add(j)
    return count


def main(base):
    audit=read_json(base/"audit.json")
    plan=read_json(base/"freeze.json")
    require(audit["complete_matrix"] and audit["freeze_sha256"]==digest(base/"freeze.json"),"Missing audit")
    rows=[]
    for g in plan["scenarios"]:
        for p in plan["policies"]:
            total=Counter()
            for s in plan["seeds"]:
                c=m.Cell(g,s,p)
                path=m.folder(base,c)
                labels=m.levels(base,c)
                require(digest(path/"queues.json")==audit["files"][path.name]["queues.json"] and
                        digest(m.level_path(base,c))==plan["levels"][m.level_path(base,c).name],"Changed events")
                for event in read_json(path/"queues.json"):
                    total.update(cases(event,labels))
            require(total["starts"]==2560 and total["promoted"]==total["levels_2_to_1"]+
                total["levels_3_to_2"]+total["levels_3_to_1"],"Incomplete promotion counts")
            if p.endswith("fifo"):
                require(total["changed_events"]==0,"Reordered FIFO")
            if p.endswith("backfill"):
                require(total["changed_events"]==total["changed_after_failure"] and
                        total["first_changed_events"]==0,"Reordered head")
            rows.append(dict(scenario=g,policy=p,**total))
    write_csv(base/"paths.csv",rows)
    write_json(base/"example.json",example(base))
    write_json(base/"paths.json",dict(audit_sha256=digest(base/"audit.json"),
               script_sha256=digest(Path(__file__)),paths_sha256=digest(base/"paths.csv"),
               example_sha256=digest(base/"example.json"),
               changed_events="At least one attempt bypassed an untried older same-level candidate.",
               early_launches="Such an attempt succeeded. This does not assert a counterfactual speedup.",
               branch_events="After a failed attempt there were at least two untried candidates of that level at the next attempt.",
               initial_lower_ahead="Original label is numerically larger than an untried label at the SAME current level."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=m.BASE)
    main(parser.parse_args().base.resolve())
