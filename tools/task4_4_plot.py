"""Figures from the audited contrasts. Times on a common axis, each percent uses its stated control."""
import argparse
import csv
from pathlib import Path
from matplotlib.ticker import FuncFormatter
from task2_8_prepare import digest, read_json
from task3_1_audit import require
from task3_1_plot import plt
from task3_4_plot import style
import task4_4_matrix as m

INK="#162F46"
MUTED="#52667D"
FAINT="#DAE4EB"
BLUE="#38679D"
TEAL="#057B70"
RUST="#9C542D"


def load(base):
    data={}
    for directory,manifest in ((base,"analysis.json"),(base/"cross_pair","audit.json")):
        audit=read_json(directory/manifest)
        pins=audit["hashes"] if directory!=base else audit["output_sha256"]
        require(digest(directory/"summary.csv")==pins["summary.csv"],"Unexpected summary")
        with (directory/"summary.csv").open(encoding="utf8") as f:
            rows=list(csv.DictReader(f))
        for r in rows:
            key=(r["policy"],r["control"])
            require(key not in data,"Duplicate comparison")
            data[key]=r
    return data


def paper(title,deck,tag,foot):
    fig=plt.figure(figsize=(12.6,6.5),dpi=145,facecolor="white")
    fig.text(.042,.942,"ArenaCpu     /     "+tag,color=TEAL,fontsize=11,weight="bold")
    fig.text(.96,.942,"8 个配对窗口     ·     2,560 个作业     ·     128 张 GPU",color=MUTED,fontsize=10,ha="right")
    fig.text(.042,.85,title,color=INK,weight="bold",fontsize=20)
    fig.text(.042,.788,deck,color=MUTED,fontsize=11)
    fig.text(.042,.046,foot,color=MUTED,fontsize=10)
    return fig


def axes(fig,left,width,lower,upper,ticks,unit):
    ax=fig.add_axes([left,.17,width,.49])
    ax.set_xlim(lower,upper)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,i:f"{x:g}{unit}"))
    ax.grid(axis="x",lw=.8,color=FAINT)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both",length=0,pad=9,labelsize=10,labelcolor=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def paired(base,table):
    pairs=[("resource","share"),("resource_arrival","arrival"),
           ("resource_restart","order_only"),("priority","both")]
    labels=["沿用两处原始顺序","仅排新作业","仅排等待作业","两处都排序"]
    first=table[pairs[0]]
    fig=paper("保留原始启动顺序，联合资源调度仍使平均 JCT 降低 %.2f%%"%float(first["gain_pct"]),
              "同一行的两种策略采用相同排序规则。横轴为平均 JCT，越靠左完成越快。",
              "Task 4.4 A     启动顺序与资源调度",
              "降幅以同行的按卡共享方案为分母。区间来自 5,000 次整窗配对重抽。原始顺序指公开模拟器的执行路径。")
    ax=axes(fig,.196,.522,249,369,[260,280,300,320,340,360],"")
    ax.set_ylim(-.5,3.5)
    ax.set_yticks([3,2,1,0],labels)
    ax.tick_params(axis="y",labelsize=11,labelcolor=INK,pad=20)
    fig.text(.042,.704,"启动顺序",fontsize=11,color=MUTED,weight="bold")
    fig.text(.204,.704,"●   联合资源调度",fontsize=11,color=TEAL,weight="bold")
    fig.text(.391,.704,"●   原生 GPU 决策与按卡共享",fontsize=11,color=BLUE,weight="bold")
    fig.text(.835,.704,"JCT 降幅及 95% 区间",fontsize=11,color=MUTED,weight="bold",ha="center")
    for i,pair in enumerate(pairs):
        r=table[pair]
        a,b=[float(r[k])/60 for k in ("mean_jct_s","control_mean_jct_s")]
        y=3-i
        ax.plot([a,b],[y,y],color="#B7CDDA",lw=3,zorder=2)
        for x,color in ((a,TEAL),(b,BLUE)):
            ax.scatter(x,y,s=92,color=color,edgecolor="white",linewidth=1.2,zorder=3)
            ax.text(x,y+.16,f"{x:.2f}",fontsize=11,color=color,ha="center",weight="bold")
        ax.text(1.055,y,"%.2f%%"%float(r["gain_pct"]),color=TEAL,weight="bold",fontsize=13,
                va="center",transform=ax.get_yaxis_transform())
        ax.text(1.205,y,"[%.2f, %.2f]%%"%(float(r["lo95"]),float(r["hi95"])),color=MUTED,fontsize=10,
                va="center",transform=ax.get_yaxis_transform())
    ax.set_xlabel("平均 JCT（分钟）",color=MUTED,fontsize=10,labelpad=5)
    fig.savefig(base/"factorial.png")
    plt.close(fig)


def components(base,table):
    cases=[("no_cpu","主动分配 CPU"),("no_cache","主动分配主机缓存"),("no_host","同时主动分配 CPU 和缓存"),
           ("no_preview","按节点试算共置影响"),("no_transfer","新增的全部 GPU 配对"),
           ("no_cross_pair","其中的跨型号配对 *")]
    fig=paper("主动分配 CPU 的收益更稳定，缓存的单独增益接近零",
              "每行比较完整 Priority 和移除该项的版本。右侧为平均 JCT 降幅，横线表示 95% 配对重抽区间。",
              "Task 4.4 B     逐项消融",
              "* 补充实验仅关闭新增的跨型号配对，保留 Arena 原生换卡。各行分母不同，效果不能相加。")
    ax=axes(fig,.292,.411,-.62,4.6,[0,1,2,3,4],"%")
    ax.set_ylim(-.55,len(cases)-.45)
    ax.set_yticks(range(len(cases)-1,-1,-1),[label for _,label in cases])
    ax.tick_params(axis="y",labelsize=11,labelcolor=INK,pad=15)
    ax.axvline(0,color="#8FA7B6",lw=1.25)
    fig.text(.042,.70,"考察的机制",color=MUTED,weight="bold",fontsize=11)
    fig.text(.49,.70,"相对移除版的平均 JCT 降幅",color=MUTED,weight="bold",fontsize=11,ha="center")
    fig.text(.83,.70,"点估计及 95% 区间",color=MUTED,weight="bold",fontsize=11,ha="center")
    for i,(arm,label) in enumerate(cases):
        row=table["priority",arm]
        gain,lo,hi=[float(row[k]) for k in ("gain_pct","lo95","hi95")]
        color=TEAL if lo>0 else RUST
        y=len(cases)-1-i
        ax.plot([lo,hi],[y,y],color=color,lw=2.6,solid_capstyle="round")
        ax.scatter(gain,y,s=82,color=color,edgecolor="white",linewidth=1.2,zorder=5)
        ax.text(1.075,y,f"{gain:.2f}%",color=color,va="center",weight="bold",fontsize=12,transform=ax.get_yaxis_transform())
        ax.text(1.245,y,f"[{lo:.2f}, {hi:.2f}]%",color=MUTED,va="center",fontsize=10,transform=ax.get_yaxis_transform())
    fig.savefig(base/"components.png")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=m.BASE)
    root=p.parse_args().base.resolve()
    style()
    data=load(root)
    paired(root,data)
    components(root,data)
