"""Figures for the paired trace experiments and the controlled loader sweep."""
import argparse
from pathlib import Path
from math import ceil,floor
from matplotlib.ticker import PercentFormatter
from task4_14_plot import label
from task4_14_stats import rows,digest,load,require
from task4_5_plot import plt,style,TEAL,NAVY,MUTED,BLUE,RUST,FAINT

BASE=Path(__file__).resolve().parents[1]/"results"
DST=BASE/"task4_21"
AB=BASE/"task4_21_stats"
C=BASE/"task4_21c"
RANK=BASE/"task4_21_rank"
NAMES=("S0","Gavel-TP","Sia-MIP","AFS-L","AFS-Host","Fixed")


def data(file):
    if file.parent==AB:
        require(digest(file)==load(AB/"audit.json")["uncompressed_sha256"][file.name],"Stats drift")
    if file.parent==RANK:
        require(digest(file)==load(RANK/"audit.json")["outputs"][file.name],"Rank drift")
    return list(rows(file))


def frame(tag,title,sub,foot):
    f=plt.figure(figsize=(13.8,7.45),dpi=135,facecolor="white")
    label(f,.043,.936,"ArenaCpu    /    Task 4.21"+tag,11,TEAL,True)
    label(f,.957,.936,"128 张 GPU     ·     8 个配对窗口     ·     每组每策略 2,560 个作业",10,MUTED,ha="right")
    label(f,.041,.850,title,19,NAVY,True)
    label(f,.043,.78,sub,10.6,MUTED)
    for y,s in zip((.091,.044),foot,strict=True):
        label(f,.043,y,s,10,MUTED)
    return f


def clean(ax,axis):
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(axis="both",length=0,pad=6,labelsize=10,colors=MUTED)
    ax.grid(axis=axis,color=FAINT,lw=.75)
    ax.set_axisbelow(True)


def baseline():
    rows_=[r for r in data(AB/"comparisons.csv") if r["group"]=="B"]
    tab={(r["family"],r["control"]):r for r in rows_}
    f=frame("A    /    多基线对比","Philly 日志回放中，Joint 相对各对照策略的时间降幅",
            "每行上方为原始提交间隔，下方为调整间隔。圆点为合并作业的平均 JCT 降幅，横线为配对整窗重抽 5,000 次的 95% 区间。",
            ("正值表示 Joint 耗时更短，负值表示 Joint 耗时更长。P95 为每个条件合并所有作业后的第 95 百分位。排队包含首次启动和恢复等待。",
             "Sia-MIP、Gavel-TP、AFS-L 使用项目适配实现。AFS-Host 共用主机和并行计划服务。Fixed 是保留 GPU 首选并行计划的内部对照。"))
    ax=f.add_axes([.221,.194,.41,.49])
    lo=min(float(r["mean_jct_ci025"]) for r in rows_)
    hi=max(float(r["mean_jct_ci975"]) for r in rows_)
    clean(ax,"x")
    ax.set(xlim=(floor((lo-2)/10)*10,ceil((hi+2)/10)*10),ylim=(-.5,5.5),yticks=[])
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.axvline(0,c=NAVY,lw=1)
    for x,t,ha in ((.043,"对照策略","left"),(.18,"间隔","center"),(.42,"平均 JCT 降幅及区间","center"),
                   (.728,"平均 JCT","right"),(.836,"P95 JCT","right"),(.952,"平均排队","right")):
        label(f,x,.713,t,10.5,MUTED,True,ha)
    for i,a in enumerate(NAMES):
        y=5-i
        label(f,.043,.194+.49*(y+.5)/6,"Arena S0" if a=="S0" else a,11,NAVY,True)
        for fam,dy,color,t in (("raw",.182,TEAL,"原始"),("norm",-.182,BLUE,"调整")):
            r=tab[fam,a]
            p=float(r["mean_jct_drop_pct"])
            v=.194+.49*(y+.5+dy)/6
            label(f,.18,v,t,9.6,color,False,"center")
            ax.plot([float(r["mean_jct_ci025"]),float(r["mean_jct_ci975"])],[y+dy]*2,lw=2.0,c=color)
            ax.scatter(p,y+dy,s=37,c=color,zorder=3)
            for x,k in ((.728,"mean_jct"),(.836,"p95_jct"),(.952,"mean_queue")):
                num=float(r[k+"_drop_pct"])
                label(f,x,v,f"{num:.2f}%",10.4,RUST if num<0 else color,k=="mean_jct","right")
    f.savefig(DST/"baselines.png")
    plt.close(f)


def direct():
    f=frame("B    /    直接查表验证","限制可用 GPU 布局后，两个策略各自的完成时间如何变化？",
            "每行均在相同的布局约束下比较。蓝色为 Arena S0，绿色为 Joint。右侧三列给出 Joint 相对本行 Arena 的时间降幅。",
            ("B 允许 Arena 执行时回退，D 仅允许直接命中官方性能表的 GPU 布局。两组的初始请求配置全部有直接值。",
             "D 组限制可行配置集合。显式 AP 之间仍按 Arena 估计值的比例折算，CPU 输入供给与主机响应沿用同一模型。"))
    tab={(r["family"],r["group"]):r for r in data(AB/"comparisons.csv") if r["control"]=="S0"}
    ax=f.add_axes([.221,.203,.402,.46])
    clean(ax,"x")
    ax.set(xlim=(0,1.20*max(float(r["control_mean_jct_s"])/60 for r in tab.values())),ylim=(-.5,3.5),yticks=[])
    for x,t,ha in ((.043,"提交间隔","left"),(.186,"布局组","center"),(.423,"平均 JCT（分钟）","center"),
                   (.731,"平均 JCT","right"),(.837,"P95 JCT","right"),(.949,"平均排队","right")):
        label(f,x,.706,t,10.5,MUTED,True,ha)
    for i,(fam,g) in enumerate((("raw","B"),("raw","D"),("norm","B"),("norm","D"))):
        r=tab[fam,g]
        y=3-i
        v=.203+.46*(y+.5)/4
        label(f,.043,v,"原始间隔" if fam=="raw" else "调整间隔",10.8,NAVY,True)
        label(f,.186,v,g,11,NAVY,True,"center")
        for k,d,c in (("control",.165,BLUE),("joint",-.165,TEAL)):
            x=float(r[k+"_mean_jct_s"])/60
            ax.barh(y+d,x,height=.235,color=c)
            ax.text(x+1.2,y+d,f"{x:.2f}",va="center",color=c,size=10.2,weight="bold")
        for x,k in ((.731,"mean_jct"),(.837,"p95_jct"),(.949,"mean_queue")):
            p=float(r[k+"_drop_pct"])
            label(f,x,v,f"{p:.2f}%",11,RUST if p<0 else TEAL if k=="mean_jct" else NAVY,k=="mean_jct","right")
    f.savefig(DST/"direct.png")
    plt.close(f)


def example():
    """Within-state evaluation at an observed pair of AP alternatives, with no fitted parameters."""
    from task4_13_verify import BudgetRates
    import json
    def example_row(r):
        return (r["scene"],r["seed"],r["job"],r["tick"])==("quad","53101","job_034","11")
    sample,=[r for r in data(RANK/"states.csv.gz") if example_row(r)]
    points={float(r["beta"]):r for r in data(RANK/"decisions.csv.gz") if example_row(r)}
    base=BASE/"task4_13/confirm/w90-quad-125"
    one,two=load(base/"freeze.json")["dp_service"]["augmix"]
    quotas=tuple(map(tuple,json.loads(sample["quotas"])))
    require(quotas==((2,12,125),) and sample["gpu"]=="a10" and sample["direct"]=="1","Wrong placement")
    plans=[(2,1,1),(1,2,1)]
    caps={}
    for b,r in points.items():
        rates=BudgetRates(base,b)
        *_,frac,pipe,opts=rates.scores("ends",sample["model"],sample["template"],"a10",quotas)
        require(pipe=="augmix" and len(opts)==3 and next(iter(opts))==plans[0],"Candidate drift")
        for p in plans:
            caps[p]=opts[p][1]*frac
            require(abs(caps[p]-float(points[.25]["gpu_fraction"])*opts[p][1])<1e-8,"GPU score changed")
        require(abs(max(v[0] for v in opts.values())-float(r["selected_rate"]))<1e-8,"Rank mismatch")
    def speed(p,b):
        v=2*b
        supply=one*v if v<=1 else one+(two-one)*(v-1)
        return min(caps[p],supply/p[0])
    peak=caps[plans[1]]/one
    require(.25<peak<.375 and caps[plans[1]]<caps[plans[0]],"No crossing")
    for b,r in points.items():
        require(abs(speed(plans[0],b)-float(r["fixed_rate"]))<1e-8 and
                abs(max(speed(p,b) for p in plans)-float(r["selected_rate"]))<1e-8,"Curve drift")
    f=plt.figure(figsize=(13.8,6.95),dpi=130,facecolor="white")
    label(f,.043,.933,"ArenaCpu    /    Task 4.21C    /    固定状态分析",11,TEAL,True)
    label(f,.957,.933,"Wide-ResNet 500M    ·    2 张 A10    ·    12 核    ·    125 GB 缓存",10,MUTED,ha="right")
    label(f,.042,.839,"同一放置下，为什么 CPU 预算能改变两个并行计划的排序？",18.7,NAVY,True)
    label(f,.043,.765,"曲线按冻结的供给模型计算，标记对应五个实验档位。左图的加载预算从紧到松，表格给出两种计划的有效训练吞吐。",10.6,MUTED)
    ax=f.add_axes([.084,.266,.458,.365])
    clean(ax,"y")
    axis=[i/1000 for i in range(125,1001)]
    for p,s,c,m in zip(plans,("两阶段流水线","单阶段数据并行"),(BLUE,TEAL),("o","s")):
        ax.plot(axis,[speed(p,b) for b in axis],lw=2.5,c=c,label=s)
        ax.scatter(list(points),[speed(p,b) for b in points],s=44,color=c,marker=m,zorder=4)
    ax.axvline(peak,c=RUST,lw=1.1,ls="--")
    ax.text(peak+.017,5.4,f"交点 β ≈ {peak:.2f}",size=10.5,color=RUST)
    ax.set(ylim=(3,14),xlim=(.09,1.04),yticks=[4,6,8,10,12,14],
           xticks=[.125,.25,.375,.5,1],xticklabels=["1/8","1/4","3/8","1/2","1"])
    ax.set_ylabel("有效吞吐（样本/秒）",size=10.5,color=MUTED)
    ax.set_xlabel("名义加载预算 β",size=10.5,color=MUTED,labelpad=7)
    ax.legend(frameon=False,ncol=2,loc="lower left",bbox_to_anchor=(0,1.016),fontsize=10.6)
    for x,t in ((.627,"预算"),(.731,"两阶段"),(.815,"单阶段"),(.923,"较快计划")):
        label(f,x,.658,t,10.4,MUTED,True,"center")
    for i,(b,t) in enumerate(zip(sorted(points),("1/8","1/4","3/8","1/2","1"))):
        y=.584-.075*i
        a,z=[speed(p,b) for p in plans]
        label(f,.627,y,t,11,NAVY,False,"center")
        label(f,.731,y,f"{a:.2f}",11,BLUE,a>z,"center")
        label(f,.815,y,f"{z:.2f}",11,TEAL,z>a,"center")
        label(f,.923,y,"两阶段" if a>z else "单阶段",10.6,BLUE if a>z else TEAL,True,"center")
    label(f,.042,.101,"两阶段流水线首末段各处理一次完整输入。单阶段数据并行按样本分片，两张卡共处理一次完整输入。",10,MUTED)
    label(f,.042,.053,"取自四卡请求组 Fixed 轨迹，窗口 53101，作业 job_034，第 11 轮。仅展示该状态下两个竞争方案，交点不能外推到其他放置或输入机制。",10,MUTED)
    f.savefig(DST/"example.png")
    plt.close(f)


def competition():
    table={(r["workload"],float(r["beta"])):r for r in data(C/"summary.csv")}
    ranks={(r["scene"],float(r["beta"])):r for r in data(RANK/"summary.csv")}
    f=frame("C    /    CPU 竞争与并行计划","加载器预算收紧时，并行计划选择能带来多少额外收益？",
            "横轴从左至右表示竞争增强。绿色为四卡强竞争构造负载，蓝色为常规混合负载。前两图阴影为配对整窗重抽 95% 区间。",
            ("左图对比 Arena，中央图对比保留 GPU 首选计划的 Fixed。两者使用不同分母。右图固定历史布局与 CPU 配额，重算同一组可选计划的排序。",
             "加载预算为作业分到 6 核时的名义 CPU 当量，实际供给仍受读取通道数限制。右图是模型诊断，未改变回放决策，不代表额外集群加速。"))
    levels=[1,.5,.375,.25,.125]
    for i,(k,t) in enumerate((("jct","相对 Arena 的平均 JCT 降幅"),("ap","相对 Fixed 的平均 JCT 降幅"),
                              ("alternate","同一状态下 GPU 首选计划被替代的比例"))):
        x=.067+.321*i
        label(f,x+.117,.693,t,10.5,NAVY,True,"center")
        ax=f.add_axes([x,.239,.236,.394])
        clean(ax,"y")
        ax.set(xticks=range(5),xticklabels=["1","1/2","3/8","1/4","1/8"],xlim=(-.24,4.24))
        ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        ax.set_xlabel("加载预算 β",size=10,color=MUTED,labelpad=8)
        for group,key,c,s in (("w60-normal","normal",BLUE,"o"),("w90-quad","quad",TEAL,"s")):
            series=[table[group,b] if i<2 else ranks[key,b] for b in levels]
            points=[float(r[k+"_pct"]) for r in series]
            if i<2:
                band=lambda tail:[float(r[k+"_"+tail]) for r in series]
                ax.fill_between(range(5),band("lo"),band("hi"),color=c,alpha=.13,lw=0)
            ax.plot(range(5),points,c=c,lw=2.1,marker=s,markersize=6)
        ax.axhline(20 if i==0 else 0,color=RUST if i==0 else MUTED,lw=.9,ls="--")
        if i==1:
            ax.set_yticks(range(0,19,3))
    f.savefig(DST/"competition.png")
    plt.close(f)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--trace-only",action="store_true")
    args=p.parse_args()
    DST.mkdir(exist_ok=True)
    style()
    baseline()
    direct()
    example()
    if not args.trace_only:
        competition()
