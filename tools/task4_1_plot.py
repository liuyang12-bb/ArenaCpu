"""Task 4.1. Whole-window resampling intervals and decomposition by phase and job size."""
import argparse
import csv
from pathlib import Path
from task2_8_prepare import digest, read_json
from task3_1_audit import require
from task3_7_plot import canvas,clean,style,finish,NAVY,MUTED,BLUE,RUST,TEAL,GOLD,LIGHT
from task4_1_matrix import BASE


def rows(base,name,control='share'):
    meta="analysis" if name in ("summary","pairs") else "diagnostics"
    path=base/(name+".csv")
    require(digest(path)==read_json(base/(meta+".json"))["output_sha256"][path.name],"Changed "+name)
    with path.open(encoding="utf8") as f:
        return [r for r in csv.DictReader(f) if r["control"]==control]


def compare(base):
    info=read_json(base/"analysis.json")
    best=info["primary"]["policy"]
    data={(r["mix"],r["policy"]):r for r in rows(base,"summary")}
    fig=canvas("独立窗口中，哪些调整缩短了平均 JCT？",
               "每种配比各 8 窗、1,280 个作业。横线为整窗配对重采样的 95% 区间，底色标出在开发组预先选定的方案。",
               "Task 4.1    /    相对 Arena-Share",
               "正值表示平均 JCT 缩短。金色虚线为 25% 目标。两种配比复用同一组来源作业，不能把它们合并为两个独立样本。",6.35)
    names=[("compact","Compact  ·  上一版"),("density","Density  ·  剩余量评分"),
           ("reclaim","Reclaim  ·  同型回收"),("transfer","Transfer  ·  跨型调配")]
    lo=min(0,min(float(r["mean_jct_gain_pct_lo95"]) for r in data.values()))-1
    hi=max(27,max(float(r["mean_jct_gain_pct_hi95"]) for r in data.values()))+1
    for i,mix in enumerate(("30","90")):
        ax=fig.add_axes([.208+.397*i,.17,.286,.54])
        clean(ax,mix+"% 初始请求单卡    /    降幅（%）",True)
        ax.set_yticks(range(len(names)),[v if not i else "" for k,v in reversed(names)])
        ax.set_ylim(-.55,len(names)-.45)
        ax.set_xlim(lo,hi)
        ax.axvline(25,color=GOLD,lw=1.4,ls="--")
        ax.axvline(0,color=LIGHT,lw=1.)
        for j,(k,label) in enumerate(reversed(names)):
            if k==best:
                ax.axhspan(j-.46,j+.46,color="#e9f6f3",zorder=-3)
            row=data[mix,k]
            x,a,b=[float(row["mean_jct_gain_pct"+tag]) for tag in ("","_lo95","_hi95")]
            color=TEAL if k==best else MUTED if k=="compact" else BLUE
            ax.plot([a,b],[j,j],color=color,lw=2.5,solid_capstyle="round")
            ax.scatter([x],[j],s=89,edgecolor="white",color=color,zorder=5)
            ax.text(1.03,j,f"{x:.2f}%",transform=ax.get_yaxis_transform(),va="center",
                    color=color,weight="bold",fontsize=10)
    finish(fig,base,"comparison")


def detail(base):
    p=read_json(base/"analysis.json")["primary"]["policy"]
    fig=canvas("平均 JCT 的改善来自哪里？",
               "按同一批作业的基线 JCT 总和计算贡献，单位为百分点。各阶段相加、或四个作业组相加，均为整批平均 JCT 降幅。",
               "Task 4.1    /    "+p.title()+" 相对 Arena-Share",
               "作业按提交时预测的单卡时长在窗内等分。连续到达组将 30% 场景两窗拼接后均匀提交，仅作同源诊断。",6.45)
    labels=["30% 单卡","90% 单卡","连续到达"]
    phases=[]
    sizes=[]
    for d,mix in [(base,"30"),(base,"90"),(base/"stream","30")]:
        r,=[r for r in rows(d,"summary") if r["policy"]==p and r["mix"]==mix]
        phases.append([float(r[k+"_pp"]) for k in ("submission","drain")])
        sizes.append([float(r["contribution_pp"]) for r in rows(d,"sizes") if r["mix"]==mix])
    for i,(title,keys,series,colors) in enumerate((
            ("按时间阶段拆分",["持续提交期间","停止提交后"],phases,[TEAL,BLUE]),
            ("按预计作业时长拆分",["最短 25%","第二组","第三组","最长 25%"],sizes,[TEAL,BLUE,GOLD,NAVY]))):
        ax=fig.add_axes([.068+i*.48,.162,.398,.55])
        clean(ax,title)
        values=sum(series,[])
        hi=max(values+[1.])
        lo=min(values+[0.])
        gap=hi-lo
        ax.set_ylim(lo-.12*gap,hi+.31*gap)
        ax.axhline(0,color=MUTED,lw=.8)
        width=.78/len(keys)
        for j,key in enumerate(keys):
            xs=[a+width*(j-(len(keys)-1)/2) for a in range(3)]
            ys=[row[j] for row in series]
            ax.bar(xs,ys,width=.9*width,color=colors[j],label=key)
            for x,y in zip(xs,ys):
                ax.text(x,y+(.025 if y>=0 else -.026)*gap,f"{y:.1f}",ha="center",
                        va="bottom" if y>=0 else "top",fontsize=8.7,color=colors[j],weight="bold")
        ax.set_xticks(range(3),labels)
        ax.legend(loc="upper left",ncol=len(keys),frameon=False,fontsize=8.8,handlelength=1.2,columnspacing=1)
    finish(fig,base,"contributions")



def incremental(base):
    best=read_json(base/"analysis.json")["primary"]["policy"]
    fig=canvas("与上一版 Compact 相比，哪些窗口获益？",
               "各条表示同一输入窗口的平均 JCT 降幅（%）。青色为缩短，橙色为增加。各图标题标出全体作业合并后的降幅。",
               "Task 4.1    /    "+best.title()+" 相对 Compact",
               "分母是各自的 Compact 完成时间。连续到达组来自 30% 单卡的相邻两窗。整组降幅按总 JCT 计算，各窗权重可能不同。",6.5)
    sets=[]
    for folder,mix,label in ((base,"30","30% 初始单卡"),(base,"90","90% 初始单卡"),
                             (base/"stream","30","连续到达")):
        def values(table):
            return [row for row in rows(folder,table,"compact") if row["policy"]==best and row["mix"]==mix]
        group,=values("summary")
        items=values("pairs")
        sets.append((label,items,float(group["mean_jct_gain_pct"])))
    values_all=[float(i["mean_jct_gain_pct"]) for _,items,_ in sets for i in items]
    hi=max(max(values_all),0)
    lo=min(min(values_all),0)
    pad=.17*max(1.,hi-lo)
    for i,(title,items,average) in enumerate(sets):
        ax=fig.add_axes([.079+i*.315,.163,.238,.535])
        clean(ax,title+f"    {average:+.2f}%",True)
        ax.set_xlim(lo-pad,hi+pad)
        ax.axvline(0,color=NAVY,lw=.9)
        ax.set_yticks(range(len(items)),[j["seed"] for j in reversed(items)])
        for y,j in enumerate(reversed(items)):
            val=float(j["mean_jct_gain_pct"])
            color=TEAL if val>=0 else RUST
            ax.barh(y,val,height=.56,color=color)
            ax.text(val+(.07 if val>=0 else -.07)*pad,y,f"{val:+.1f}%",color=color,
                    va="center",ha="left" if val>=0 else "right",fontsize=9,weight="bold")
    finish(fig,base,"incremental")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=BASE)
    b=parser.parse_args().base.resolve()
    style()
    compare(b)
    detail(b)
    incremental(b)
