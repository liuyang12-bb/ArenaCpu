"""Render the original and holdout comparisons and the limits of static service estimates."""
import csv
from task3_7_plot import canvas, clean, style, finish, NAVY, MUTED, BLUE, RUST, TEAL, GOLD, LIGHT
from task3_8_matrix import BASE


def data(path):
    with (BASE/path).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def results(path):
    return {(int(r["mix"]),int(r["load"]),int(r["cpu"]),r["policy"]):r for r in data(path)
            if r["scope"]=="all" and r["control"]=="share"}


def compare(name, title, subtitle, tag, foot, rows, intervals=True):
    fig=canvas(title,subtitle,tag,foot,height=6.55)
    metrics=(("mean_jct_gain_pct","平均 JCT 缩短（%）"),
             ("p95_jct_gain_pct","P95 JCT 缩短（%）"),("mean_queue_reduction_s","平均排队节省（秒）"))
    for i,(k,label) in enumerate(metrics):
        ax=fig.add_axes([.163+i*.275,.165,.19,.565])
        clean(ax,label,True)
        ax.set_ylim(-.60,len(rows)-.40)
        ax.set_yticks(range(len(rows)),[r[0] if i==0 else "" for r in reversed(rows)])
        if not i:
            ax.axvline(20,ls="--",color=GOLD,lw=1.25)
        ax.axvline(0,color=MUTED,lw=.9)
        values=[]
        for j,(_,r,color) in enumerate(reversed(rows)):
            x=float(r[k])
            if x<0:
                color=RUST
            if intervals:
                a,b=float(r[k+"_lo95"]),float(r[k+"_hi95"])
                ax.plot([a,b],[j,j],lw=2.4,color=color,solid_capstyle="round")
                values.extend([a,b])
            else:
                ax.plot([0,x],[j,j],lw=2.,color=color,alpha=.7)
            values.append(x)
            ax.scatter([x],[j],s=74,color=color,edgecolor="white",lw=1,zorder=4)
            ax.text(1.03,j,f"{x:+.2f}" if i!=2 else f"{x:+.1f}",color=color,weight="bold",
                    fontsize=9.2,transform=ax.get_yaxis_transform(),va="center")
            if j%2==0:
                ax.axhspan(j-.48,j+.48,color="#f3f7f9",zorder=-5)
        lo,hi=min(*values,0),max(*values,0)
        ax.set_xlim(lo-(hi-lo)*.06,hi+(hi-lo)*.06)
    finish(fig,BASE,name)


def main():
    style()
    original=results("summary.csv")
    old=results("recheck/summary.csv")
    hold=results("holdout/probes/summary.csv")
    lines=[]
    for key,title,color in (("preview","Preview",MUTED),("gpu","仅 GPU 预测",BLUE),
                             ("joint","Joint",NAVY),("shared","Shared",BLUE),
                             ("staged_cpu","Staged-CPU",TEAL),("staged","Staged",TEAL)):
        lines.append((title,hold[90,3,6,key],color))
    compare("validation","独立留出作业上的整批改善","90% 初始请求单卡，3 倍名义负载，每卡 6 核。每个点汇总相同的 1,280 个作业，线段为 95% 配对窗口区间。",
            "Task 3.8    /    相对 Arena-Share",
            "正值表示改善。金色虚线为 20% 目标。Staged 与 Staged-CPU 仅在缓存是否主动调配上不同。",lines)
    lines=[]
    for s in ((90,3,6),(30,3,6),(90,3,3),(90,6,6)):
        label=f"{s[0]}%   {s[1]}倍   {s[2]}核"
        lines.extend([(label+"   Joint",original[(*s,"joint")],NAVY),
                      (label+"   Staged",old[(*s,"staged")],TEAL)])
    compare("scenarios","原四组负载上的两种决策顺序",
            "行标题依次为单卡请求占比、名义负载和每卡 CPU 核数。Joint 同时决定配额，Staged 在选定布局后再分配配额。",
            "Task 3.8    /    相对 Arena-Share",
            "原窗口共 1,280 个作业。Staged 为事后复查，独立检验另见留出组。线段为 95% 配对窗口区间，金色虚线为 20% 目标。",lines)
    win=data("holdout/probes/pairs.csv")
    lines=[("窗口  "+r["seed"],r,TEAL) for r in win if r["mix"]=="90" and r["scope"]=="all"
           and r["policy"]=="staged" and r["control"]=="share"]
    compare("windows","8 个窗口中，平均 JCT 与 P95 均缩短",
            "Staged 对比 Arena-Share。90% 单卡请求，每窗 160 个作业。4 个窗口平均排队增加，最大增幅为每作业 26.25 秒。",
            "Task 3.8    /    留出窗口",
            "正值表示改善，橙红色表示等待变长。金色虚线标记平均 JCT 缩短 20% 的目标。",lines,False)


if __name__=="__main__":
    main()
