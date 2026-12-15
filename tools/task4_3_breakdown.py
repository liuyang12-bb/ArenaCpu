"""Display the three matched strategies and the change in average JCT from the additional donor step."""
import argparse
import csv
from pathlib import Path
from math import isclose
from task2_8_prepare import digest,read_json
from task3_1_audit import require
from task3_7_plot import canvas,clean,style,finish,NAVY,MUTED,TEAL,RUST,BLUE,GOLD,LIGHT
from task4_3_matrix import BASE


def rows(base):
    directory=base/"order_only"
    a=read_json(directory/"analysis.json")
    cases=read_json(base/"case_check.json")
    require(a["main_audit_sha256"]==digest(base/"audit.json") and
            a["audit_sha256"]==digest(directory/"audit.json") and
            cases["verification_sha256"]==digest(base/"verification.json") and
            cases["file_sha256"]==digest(base/"release_cases.csv"),"Changed report sources")
    with (base/"release_cases.csv").open(encoding="utf8") as stream:
        shifts={r["seed"]:int(r["all_jct_s_added"])/int(r["all_jobs"]) for r in csv.DictReader(stream)}
    samples={}
    for table in ("pairs.csv","summary.csv"):
        require(a["output_sha256"][table]==digest(directory/table),"Changed paired report")
        with (directory/table).open(encoding="utf8") as stream:
            for r in csv.DictReader(stream):
                samples.setdefault(r.get("seed","all"),{})[r["policy"],r["control"]]=float(r["gain_pct"])
                if r["policy"]=="release" and r["control"]=="priority":
                    seed=r.get("seed","all")
                    if seed=="all":
                        shifts[seed]=cases["total_added_s"]/int(r["jobs"])
                    require(isclose(shifts[seed],-float(r["mean_jct_saved_s"]),abs_tol=1e-8),
                            "Changed window pairing")
    require(set(samples)==set(shifts) and len(samples)==9,"Missing windows")
    return [(key,*(samples[key][pol,"share"] for pol in ("order_only","priority","release")),shifts[key])
            for key in sorted(shifts)]


def plot(base):
    data=rows(base)
    style()
    fig=canvas("重启排序能缩短 JCT，新增缩卡没有带来额外收益",
               "左侧为各窗口平均 JCT 相对 Arena-Share 的降幅。右侧单列 Release 相对上一版 Priority 每作业多用的秒数。",
               "Task 4.3    /    连续负载",
               "8 个新生成窗口，每窗 320 个作业。合计按全部作业秒数计算。虚线标出 25% 目标。两次替换都没有提前启动等待作业。",7.1)
    ax=fig.add_axes([.11,.155,.463,.56])
    clean(ax,"",True)
    ax.set_ylim(8.55,-.55)
    ax.set_xlim(0,32)
    ax.set_xticks([0,5,10,15,20,25,30],[f"{i}%" for i in range(0,31,5)])
    ax.set_yticks(range(len(data)),["全部" if k=="all" else k for k,*_ in data])
    ax.axvline(25,ls="--",c=GOLD,lw=1.2)
    table=fig.add_axes([.597,.155,.366,.56])
    table.set_xlim(-.5,3.65)
    table.set_ylim(ax.get_ylim())
    table.set_axis_off()
    for i,header in enumerate(("只改排序","Priority","Release","增加秒数")):
        table.text(i+.18*(i==3),-1.05,header,color=NAVY,ha="center",va="center",weight="bold",fontsize=10.5)
    colors=[BLUE,TEAL,GOLD]
    for i,(key,order,priority,release,diff) in enumerate(data):
        for panel in (ax,table):
            if key=="all":
                panel.axhspan(i-.48,i+.48,color="#e6f4f1",zorder=-2)
            elif diff:
                panel.axhspan(i-.48,i+.48,color="#fff4ea",zorder=-2)
            panel.axhline(i+.5,color=LIGHT,lw=.8)
        ax.plot([order,priority],[i,i],color="#bccbd0",lw=2,zorder=1)
        for j,(value,mark,label,delta) in enumerate(zip((order,priority,release),("o","s","D"),
                ("只改排序","Priority","Release"),(0,-.125,.125),strict=True)):
            ax.scatter([value],[i+delta],s=48,color=colors[j],marker=mark,edgecolors="white",linewidths=.9,
                       zorder=3,label=label if not i else None)
            table.text(j,i,f"{value:.2f}%",ha="center",va="center",color=colors[j],fontsize=10.45,
                       weight="bold" if key=="all" else "normal")
        table.text(3.18,i,f"+{diff:.2f}" if diff else "0",ha="center",va="center",
                   color=RUST if diff else MUTED,weight="bold" if diff else "normal",fontsize=10.8)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.025),frameon=False,ncol=3,fontsize=10.5)
    finish(fig,base,"breakdown")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=BASE)
    plot(p.parse_args().base.resolve())
