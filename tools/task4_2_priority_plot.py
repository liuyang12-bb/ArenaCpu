"""Show mean gains vs Share and incremental costs vs Balance in the same order."""
import argparse
from pathlib import Path

from task3_7_plot import canvas,clean,style,finish,NAVY,MUTED,TEAL,RUST,BLUE,GOLD,LIGHT
from task4_2_matrix import BASE
from task4_2_priority_effect import report,CASES


def plot(base,rows):
    style()
    fig=canvas("持续到达时，调整重启顺序能减少排队",
               "左侧比较相对 Arena-Share 的平均 JCT 降幅。右侧给出 Priority 相对 Balance 的额外变化，按分钟计算。",
               "Task 4.2    /    探索性复测",
               "连续组均为 30% 初始单卡。标准组每窗 160 个作业。新长窗与新标准同源，4.1 连续组与旧标准同源，各行不可相加。",7.4)
    ax=fig.add_axes([.168,.158,.363,.555])
    clean(ax,"",True)
    ax.set_xlim(0,38)
    ax.set_ylim(6.55,-.55)
    ax.set_xticks([0,10,20,25,30,35],["0","10%","20%","25%","30%","35%"])
    ax.set_yticks(range(len(rows)),[c[2] for c in CASES])
    ax.axvline(25,color=GOLD,linestyle="--",lw=1.25)
    ax.axhspan(-.5,2.5,color="#edf7f5",zorder=-3)
    ax.axhline(2.5,color=LIGHT)
    labels=[("Balance",BLUE,"s",-.17,"balance_gain_vs_share_pct"),
            ("Priority",TEAL,"o",.17,"mean_jct_gain_vs_share_pct")]
    for name,color,mark,offset,key in labels:
        y=[i+offset for i in range(len(rows))]
        x=[r[key] for r in rows]
        ax.hlines(y,0,x,color=color,alpha=.45,lw=2)
        ax.scatter(x,y,color=color,marker=mark,s=46,edgecolors="white",zorder=3,label=name)
        for yi,xi in zip(y,x):
            ax.text(xi+.85,yi,f"{xi:.2f}",color=color,weight="bold",va="center",fontsize=9.5,
                    bbox=dict(facecolor="#edf7f5" if yi<2.5 else "white",edgecolor="none",pad=.4))
    ax.legend(loc="lower center",bbox_to_anchor=(.49,1.02),ncol=2,frameon=False,fontsize=11)
    table=fig.add_axes([.565,.158,.399,.555])
    table.set_ylim(ax.get_ylim())
    table.set_xlim(-.5,3.5)
    table.set_axis_off()
    table.axhspan(-.5,2.5,color="#edf7f5",zorder=-3)
    fields=[("平均少排队","mean_queue_saved"),("平均少运行","run_saved"),
            ("平均早完成","mean_jct_saved"),("P95 增加","p95_jct_saved")]
    for x,(title,field) in enumerate(fields):
        table.text(x,-1.045,title,color=NAVY,weight="bold",ha="center",va="center",fontsize=10.4)
        for y,row in enumerate(rows):
            value=row[field+"_vs_balance_s"]/60
            color=TEAL if value>0 else RUST if value<0 else MUTED
            value=value if x!=3 else -value
            table.text(x,y,f"{value:+.2f}" if value else "0",color=color,ha="center",va="center",
                       weight="bold" if x==2 else "normal",fontsize=11)
    for y in range(7):
        table.axhline(y+.5,color=LIGHT,lw=.85)
    finish(fig,base,"priority_effect")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=BASE)
    base=p.parse_args().base.resolve()
    plot(base,report(base))
