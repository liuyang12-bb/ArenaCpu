"""Visualize Task 3.9 paired intervals, window variation and distribution of job delays."""
import argparse
import csv
from pathlib import Path

from task2_8_prepare import read_json, digest
from task3_1_audit import require
from task3_7_plot import canvas, clean, style, finish, NAVY, MUTED, BLUE, RUST, TEAL, GOLD, LIGHT
from task3_9_matrix import BASE


def table(base,name):
    f=base/(name+".csv")
    require(digest(f)==read_json(base/"analysis.json")["output_sha256"][f.name],"Stale table")
    with f.open(encoding="utf8") as stream:
        return [row for row in csv.DictReader(stream) if row["control"]=="share" and row["mix"]=="90"]


def compare(base):
    fig=canvas("同样的迁移限制下，平均 JCT 降幅未达到 20%",
               "90% 单卡请求，每组 8 窗、1,280 个作业。点为全体作业的合并结果，横线为按窗口配对重采样的 95% 区间。",
               "Task 3.9    /    相对 Arena-Share",
               "正值表示改善。金色虚线标记 20% 目标。首次试配允许新作业多试一种配置。自由重排沿用 3.8，未受原生迁移约束。",6.55)
    metrics=(("mean_jct_gain_pct","平均 JCT 缩短（%）"),("p95_jct_gain_pct","P95 JCT 缩短（%）"),
             ("mean_queue_reduction_s","平均排队节省（秒）"))
    rows=[]
    for d,label in ((base,"新窗口"),(base/"recheck","旧窗口")):
        results={r["policy"]:r for r in table(d,"summary") if r["scope"]=="all"}
        for k,desc,c in (("native","原生候选",TEAL),("target","首次试配",BLUE),("free","自由重排",MUTED)):
            rows.append((label+"  ·  "+desc,results[k],c))
    for i,(key,label) in enumerate(metrics):
        ax=fig.add_axes([.176+.271*i,.164,.189,.56])
        clean(ax,label,True)
        ax.set_ylim(-.55,len(rows)-.45)
        ax.set_yticks(range(len(rows)),[r[0] if not i else "" for r in reversed(rows)])
        ax.axvline(0,color=MUTED,lw=.9)
        ax.axhline(2.5,color=LIGHT,lw=1.2)
        values=[0]
        if not i:
            ax.axvline(20,color=GOLD,ls="--",lw=1.4)
            values.append(20)
        for j,(_,r,c) in enumerate(reversed(rows)):
            value,lo,hi=(float(r[key+s]) for s in ("","_lo95","_hi95"))
            if r["policy"]=="native":
                ax.axhspan(j-.48,j+.48,color="#eaf5f1",zorder=-5)
            if value<0:
                c=RUST
            ax.plot([lo,hi],[j,j],color=c,lw=2.35,solid_capstyle="round")
            ax.scatter([value],[j],s=75,color=c,edgecolor="white",linewidth=.9,zorder=4)
            ax.text(1.035,j,f"{value:+.2f}",va="center",weight="bold",color=c,
                    fontsize=9.4,transform=ax.get_yaxis_transform())
            values.extend([value,lo,hi])
        margin=.08*(max(values)-min(values))
        ax.set_xlim(min(values)-margin,max(values)+margin)
    finish(fig,base,"comparison")


def fairness(base):
    windows=[r for r in table(base,"pairs") if r["scope"]=="all" and r["policy"]=="native"]
    group={r["scope"]:r for r in table(base,"summary") if r["policy"]=="native"}
    fig=canvas("八窗均有改善，作业之间的收益分布不均",
               "新窗口，90% 单卡请求。左图按窗口比较整批 JCT，右图按同一作业相对基线的 JCT 增幅统计受损比例。",
               "Task 3.9    /    原生候选",
               "右图分母为各模型族全部作业，括号内为作业数。三档互斥，合计为 JCT 增加超过 10% 的作业占比。",6.3)
    ax=fig.add_axes([.064,.17,.406,.545])
    clean(ax,"逐窗 JCT 缩短率（%）")
    ax.axhline(20,color=GOLD,ls="--",lw=1.3)
    for off,key,c,text in ((-.18,"mean_jct_gain_pct",TEAL,"平均"),(.18,"p95_jct_gain_pct",BLUE,"P95")):
        ax.bar([i+off for i in range(len(windows))],[float(r[key]) for r in windows],width=.33,
               color=c,label=text)
    ax.set_ylim(0,30)
    ax.set_xticks(range(len(windows)),[r["seed"] for r in windows])
    ax.legend(loc="upper left",ncol=2,frameon=False,fontsize=10)
    ax=fig.add_axes([.603,.17,.331,.545])
    clean(ax,"JCT 延长超过 10% 的作业占比（%）",True)
    names=(("wide_resnet","WRN"),("bert","BERT"),("moe","MoE"),("all","整批"))
    ax.set_xlim(0,36)
    ax.set_ylim(-.7,4.)
    ax.set_yticks(range(4),[f"{label} ({group[k]['jobs']})" for k,label in names])
    for i,(k,_) in enumerate(names):
        row=group[k]
        a,b,c=[float(row[f"share_slower_over_{n}pct"]) for n in (10,50,100)]
        left=0.
        for x,col,desc in ((a-b,"#d8b880","(10%, 50%]"),(b-c,"#cb7040","(50%, 100%]"),(c,"#883d31","超过 100%")):
            ax.barh(i,x,height=.5,left=left,color=col,label=desc if i==0 else None)
            left+=x
        ax.text(a+.6,i,f"{a:.1f}%",va="center",color=NAVY,weight="bold",fontsize=10)
    ax.legend(loc="upper left",ncol=3,frameon=False,fontsize=8.7,columnspacing=.8,handlelength=1.)
    finish(fig,base,"fairness")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=BASE)
    a=p.parse_args()
    style()
    compare(a.base)
    fairness(a.base)
