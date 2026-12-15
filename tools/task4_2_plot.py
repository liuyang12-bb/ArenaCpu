"""Show the locked comparison and the signed submission/drain decomposition."""
import argparse
import csv
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from task2_8_prepare import digest, read_json
from task3_1_audit import require
from task3_7_plot import canvas,clean,style,finish,NAVY,MUTED,BLUE,RUST,TEAL,GOLD,LIGHT
from task4_2_matrix import BASE,ARMS,selection


def cases(base):
    return [(base,"30","新窗 30%"),(base,"90","新窗 90%"),(base/"stream","30","新长窗"),
            (base/"recheck","30","复测 30%"),(base/"recheck","90","复测 90%"),
            (base/"pressure","30","复测连续组")]


def lookup(path,mix):
    meta=read_json(path/"analysis.json")
    require(digest(path/"summary.csv")==meta["output_sha256"]["summary.csv"],"Summary changed")
    with (path/"summary.csv").open(encoding="utf8") as f:
        return {(r["policy"],r["control"]):r for r in csv.DictReader(f) if r["mix"]==mix}


def compare(base,winner,series):
    fig=canvas("换卡、回收和首次分配对平均 JCT 的影响",
               "每个数字为全部作业相对 Arena-Share 的平均 JCT 降幅。正值表示缩短，色块深浅按同一尺度绘制。",
               "Task 4.2    /    预选 "+winner.title(),
               "前 3 列复用同一批 480 个新作业，后 3 列复用此前的 1,280 个作业。连续组均为 30% 初始单卡，中途不重置集群。",6.5)
    ax=fig.add_axes([.178,.155,.77,.535])
    ax.set_xlim(-.55,5.55)
    ax.set_ylim(5.5,-.5)
    ax.set_axis_off()
    ax.text(1,-1.44,"新留出   /   三个标准窗或一个长窗",color=NAVY,fontsize=11.6,
            weight="bold",ha="center",va="center")
    ax.text(4,-1.44,"旧负载复测   /   八个标准窗或四个连续窗",color=NAVY,
            fontsize=11.6,weight="bold",ha="center",va="center")
    colormap=LinearSegmentedColormap.from_list("gain",["#f0f5f7","#c1e3e5","#56b3af","#00655f"])
    for i,(label,rows) in enumerate(series):
        ax.text(i,-.83,label,color=MUTED,ha="center",va="center",fontsize=10)
        for j,key in enumerate(("compact","transfer",*ARMS)):
            if not i:
                ax.text(-.64,j,("预选   " if key==winner else "")+key.title(),ha="right",
                        va="center",color=TEAL if key==winner else NAVY,weight="bold",fontsize=11.4)
            v=float(rows[key,"share"]["mean_jct_gain_pct"])
            shade=min(1,max(0,v/27.))
            color=colormap(shade) if v>=0 else "#f9e3d9"
            ax.add_patch(Rectangle((i-.48,j-.46),.96,.92,facecolor=color,linewidth=0))
            ax.text(i,j,f"{v:.2f}%",color=("white" if shade>.78 else NAVY),
                    weight="bold" if key==winner else "normal",ha="center",va="center",fontsize=12)
    ax.axvline(2.5,color="white",lw=11)
    ax.axhline(1.5,color="white",lw=6)
    finish(fig,base,"comparison")


def phases(base,winner,series):
    fig=canvas("持续提交时省下的时间，能否保留到作业全部结束？",
               "按每作业节省秒数分解。正值为节省，负值为增加。两阶段相加就是该组平均 JCT 的变化。",
               "Task 4.2    /    "+winner.title(),
               "阶段以各窗口预先固定的提交截止时刻划分。该图给出相同负载的配对结果，各组的原始平均 JCT 不同。",6.8)
    for i,control in enumerate(("compact","transfer")):
        ax=fig.add_axes([.126+.47*i,.158,.332,.54])
        clean(ax,"相对 "+control.title()+"   /   秒",True)
        ax.set_yticks(range(6),[v[0] for v in series[::-1]] if i==0 else [""]*6)
        ax.set_ylim(-.58,5.7)
        ax.axhline(2.5,color=LIGHT,lw=1.1)
        ax.axvline(0,color=MUTED,lw=1)
        for z,(label,key,color) in enumerate((("提交期","submission_reduction_s",TEAL),
                                              ("排空期","drain_reduction_s",BLUE))):
            ys=[a+(.17 if not z else -.17) for a in range(6)]
            vals=[float(v[winner,control][key]) for _,v in series[::-1]]
            ax.barh(ys,vals,height=.30,color=color,label=label)
            for y,n in zip(ys,vals):
                ax.annotate(f"{n:+.0f}",(n,y),xytext=(4 if n>=0 else -4,0),
                            textcoords="offset points",ha="left" if n>=0 else "right",
                            va="center",fontsize=8.8,color=color,weight="bold")
        ax.margins(x=.185)
    fig.legend(*ax.get_legend_handles_labels(),ncol=2,frameon=False,loc="center",
               bbox_to_anchor=(.50,.745),fontsize=9.5)
    finish(fig,base,"phases")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=BASE)
    b=parser.parse_args().base.resolve()
    selected=selection(b/"dev")["winner"]
    data=[(label,lookup(d,mix)) for d,mix,label in cases(b)]
    style()
    compare(b,selected,data)
    phases(b,selected,data)
