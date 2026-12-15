"""Plot pooled all-job estimates and the effect of promotion time on initial tiers."""
import argparse
import csv
from pathlib import Path
import numpy as np
from matplotlib.ticker import FuncFormatter
from task2_8_prepare import digest, read_json
from task3_1_audit import require
from task3_1_plot import plt
from task3_4_plot import style
from task4_5_matrix import BASE,SCENARIOS

NAVY="#162F46"
MUTED="#516780"
TEAL="#06756E"
BLUE="#306797"
RUST="#AC552D"
FAINT="#DFE7EF"
SHADES=[BLUE,RUST,TEAL]
PRIMARY=SCENARIOS[:3]
SPEEDS=("fast","balanced","slow")
NAMES=("均衡","普通优先级为主","高优先级较多")
ARMS=("joint_fifo","joint_backfill","joint_short")
MODES=("同级 FIFO","阻塞后短作业优先","同级短作业优先")


def read(base,name):
    manifest=read_json(base/"analysis.json")
    path=base/(name+".csv")
    require(digest(path)==manifest["output_sha256"][path.name],"Changed plotted data")
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def frame(tag,title,deck,footer):
    fig=plt.figure(figsize=(12.8,7.15),dpi=135,facecolor="white")
    fig.text(.04,.939,"ArenaCpu    /    Task 4.5    /    "+tag,color=TEAL,fontsize=11,weight="bold")
    fig.text(.96,.939,"8 个配对窗口     ·     2,560 个作业     ·     128 张 GPU",ha="right",fontsize=10,color=MUTED)
    fig.text(.04,.852,title,fontsize=19.5,color=NAVY,weight="bold")
    fig.text(.04,.793,deck,fontsize=11,color=MUTED)
    fig.text(.04,.043,footer,fontsize=10,color=MUTED)
    return fig


def tidy(ax):
    ax.tick_params(axis="both",length=0,pad=8,colors=MUTED,labelsize=10)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=FAINT,lw=.7)


def overview(base,summary):
    fig=frame("三级队列","同样的三级优先权下，联合资源调度能缩短多少平均 JCT？",
        "各行均与相同场景的 Share-FIFO 比较。圆点为全体作业的降幅，横线为整窗重抽的 95% 区间。",
        "每等待 60 分钟升一级。虚线是 20% 和 25% 参考线，三组复用相同作业，仅改变初始等级配比。")
    ax=fig.add_axes([.345,.157,.40,.55])
    tidy(ax)
    ax.set_xlim(9.5,30.5)
    ax.set_ylim(-.7,10.7)
    ax.set_yticks([])
    ax.set_xticks([10,15,20,25,30])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,i:f"{x:.0f}%"))
    for x in (20,25):
        ax.axvline(x,color="#8EA5BB",lw=1.1,ls="--")
    for index,(x,lab) in enumerate(((.04,"初始等级分布"),(.174,"同级启动规则"),(.477,"平均 JCT 降幅"),(.77,"点估计与 95% 区间"))):
        fig.text(x,.735,lab,color=MUTED,fontsize=10.5,weight="bold")
    limits=[10,30]
    for i,g in enumerate(PRIMARY):
        mid=9-4*i
        transform=ax.get_yaxis_transform()
        ax.text(-.763,mid+.23,NAMES[i],color=NAVY,fontsize=11,weight="bold",va="center",transform=transform)
        ax.text(-.763,mid-.45,("106 / 108 / 106","32 / 224 / 64","128 / 128 / 64")[i],
                fontsize=9.5,color=MUTED,va="center",transform=transform)
        if i<2:
            ax.plot([-.763,1.53],[mid-2]*2,transform=transform,lw=.8,color=FAINT,clip_on=False)
        for k,p in enumerate(ARMS):
            r=summary[g,p,"share_fifo"]
            y=mid+1-k
            gain,lo,hi=(float(r[t]) for t in ("gain_pct","lo95","hi95"))
            limits.extend([lo,hi])
            color=SHADES[k]
            ax.text(-.428,y,MODES[k],fontsize=10.6,va="center",color=color,transform=transform)
            ax.plot([lo,hi],[y,y],lw=2.6,color=color,solid_capstyle="round")
            ax.scatter(gain,y,color=color,s=82,zorder=4,edgecolor="white",linewidth=1)
            ax.text(1.06,y,f"{gain:.2f}%",color=color,va="center",weight="bold",fontsize=11.5,transform=transform)
            ax.text(1.245,y,f"[{lo:.2f}, {hi:.2f}]%",color=MUTED,va="center",fontsize=9.8,transform=transform)
    ax.set_xlim(min(limits)-.5,max(limits)+.5)
    fig.savefig(base/"mq_main.png")
    plt.close(fig)


def sensitivity(base,summary,tiers):
    fig=frame("等待晋级","晋级速度与作业初始等级如何影响结果？",
              "均衡配比下复用同一份等级标签。各项降幅以同一晋级周期、同一作业集合的 Share-FIFO 为分母。",
              "左图比较全体作业。右图只看联合资源调度加同级短作业优先，按作业最初的业务等级分组，避免按晋级结果分组。")
    ax=fig.add_axes([.09,.203,.355,.438])
    tidy(ax)
    ax.grid(False,axis="x")
    ax.grid(axis="y",color=FAINT,lw=.7)
    ax.set_title("全体作业平均 JCT 降幅",fontsize=12,color=NAVY,weight="bold",pad=22)
    allvals=[20,25]
    for i,p in enumerate(ARMS):
        y=[float(summary[g,p,"share_fifo"]["gain_pct"]) for g in SPEEDS]
        allvals.extend(y)
        ax.plot(range(3),y,color=SHADES[i],lw=2,marker=("o","s","D")[i],ms=6,
                label=MODES[i],markeredgecolor="white")
    ax.set_ylim(min(allvals)-1,max(allvals)+1)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,i:f"{x:g}%"))
    ax.set_xlim(-.20,2.20)
    ax.set_xticks([0,1,2],["30 分钟","60 分钟","120 分钟"])
    ax.legend(frameon=False,fontsize=8.7,ncol=3,loc="upper center",bbox_to_anchor=(.5,-.13),
              handlelength=1.45,columnspacing=1.2)
    data=[]
    for q in (1,2,3):
        line=[]
        for g in SPEEDS:
            a,b=[float(tiers[g,p,q]["mean_jct_s"]) for p in ("joint_short","share_fifo")]
            line.append(100*(1-a/b))
        data.append(line)
    ax=fig.add_axes([.563,.203,.39,.438])
    ax.set_title("按初始等级计算的平均 JCT 降幅",fontsize=12,color=NAVY,weight="bold",pad=22)
    colors=plt.matplotlib.colors.LinearSegmentedColormap.from_list("custom",["#F1F6F9","#98D1C9","#035E57"])
    mtx=ax.imshow(np.array(data),aspect="auto",cmap=colors)
    for q,line in enumerate(data):
        for col,v in enumerate(line):
            ax.text(col,q,f"{v:.2f}%",ha="center",va="center",fontsize=12,weight="bold",
                    color="white" if mtx.norm(v)>.73 else NAVY)
    ax.set_yticks(range(3),["高","中","低"])
    ax.set_xticks([0,1,2],["30 分钟","60 分钟","120 分钟"])
    ax.tick_params(length=0,pad=9,colors=MUTED,labelsize=10)
    for k in (.5,1.5):
        ax.axhline(k,lw=3,color="white")
        ax.axvline(k,lw=3,color="white")
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.savefig(base/"mq_promotion.png")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=BASE)
    base=parser.parse_args().base.resolve()
    style()
    table={(r["scenario"],r["policy"],r["control"]):r for r in read(base,"summary")}
    tiers={(r["scenario"],r["policy"],int(r["level"])):r for r in read(base,"tiers")}
    require(len(table)==50 and len(tiers)==90,"Incomplete plots")
    overview(base,table)
    sensitivity(base,table,tiers)
