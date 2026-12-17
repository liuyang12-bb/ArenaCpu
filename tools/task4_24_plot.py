"""Paper figures for frozen A/B/D tables. No simulation is run."""
import argparse
import csv
from math import floor,ceil
from pathlib import Path
from matplotlib.ticker import PercentFormatter
from task4_21_plot import label,clean,style,plt,TEAL,BLUE,NAVY,MUTED,RUST,FAINT

BASE=Path(__file__).resolve().parents[1]/"results"
OUT=BASE/"task4_24"
DESC={"W1":"四卡  ·  1/4","W2":"四卡  ·  1/8","W3":"混合卡数","W4":"Philly 原时钟","W5":"Philly 调整"}
METRICS=["mean_jct","p95_jct","mean_queue"]


def read(stage,file="summary.csv"):
    with (BASE/("task4_24"+stage)/file).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def frame(stage,title,note,info):
    f=plt.figure(figsize=(13.1,8.0),dpi=150,facecolor="white")
    label(f,.043,.944,"ArenaCpu     /     Task 4.24"+stage,11,TEAL,True)
    label(f,.957,.944,info,10,MUTED,ha="right")
    label(f,.041,.864,title,19,NAVY,True)
    label(f,.043,.794,note,10.5,MUTED)
    return f


def footer(f,a,b):
    label(f,.043,.078,a,9.8,MUTED)
    label(f,.043,.036,b,9.8,MUTED)


def export(f,stem):
    OUT.mkdir(exist_ok=True)
    f.savefig(OUT/(stem+".png"),dpi=160)
    f.savefig(OUT/(stem+".pdf"),metadata={"CreationDate":None})
    plt.close(f)


def forest(f,groups):
    n=sum(len(x) for _,x in groups)+.45*(len(groups)-1)
    numbers=[r for _,x in groups for _,r,_ in x]
    lo=min([0]+[float(r["mean_jct_ci025"]) for r in numbers])
    hi=max([0]+[float(r["mean_jct_ci975"]) for r in numbers])
    a=f.add_axes([.312,.178,.328,.503])
    clean(a,"x")
    a.set(xlim=(floor((lo-1)/5)*5,ceil((hi+1)/5)*5),ylim=(0,n),yticks=[])
    a.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    a.axvline(0,color=MUTED,lw=.9)
    for x,s,ha in ((.043,"负载","left"),(.185,"对照策略","left"),(.474,"平均 JCT 降幅及 95% 区间","center"),
                   (.743,"平均 JCT","right"),(.848,"P95 JCT","right"),(.955,"平均排队","right")):
        label(f,x,.72,s,10,MUTED,True,ha)
    def yy(v):
        return .178+.503*v/n
    y=n-.5
    for i,(scene,block) in enumerate(groups):
        mid=yy(y-(len(block)-1)*.5)
        if i:
            f.add_artist(plt.Line2D([.042,.957],[yy(y+.725)]*2,transform=f.transFigure,color=FAINT,lw=.8))
        label(f,.043,mid,scene,11,NAVY,True)
        for ctl,r,col in block:
            label(f,.185,yy(y),ctl,10,col,True)
            low,high,mean=[float(r["mean_jct_"+k]) for k in ("ci025","ci975","drop_pct")]
            a.plot([low,high],[y,y],color=col,lw=1.7,solid_capstyle="round")
            a.scatter(mean,y,s=28,color=col,edgecolors="white",lw=.55,zorder=4)
            for x,m in zip((.743,.848,.955),METRICS):
                v=float(r[m+"_drop_pct"])
                label(f,x,yy(y),f"{v:.2f}%",10.2,RUST if v<0 else NAVY,m=="mean_jct","right")
            y-=1
        y-=.45


def main():
    f=frame("A     /     主实验","Joint 在五种负载下的完成时间和排队时间变化",
        "按相同作业比较 Joint 与三种对照。正值表示 Joint 耗时较短。每组 8 个配对窗口，每个窗口 320 个作业。",
        "128 张异构 GPU    ·    每策略每组 2,560 个作业")
    data={(r["workload"],r["control"]):r for r in read("a")}
    assert len(data)==30
    groups=[]
    for w,desc in DESC.items():
        groups.append((w+"  "+desc,[(name,data[w,ctl],col) for name,ctl,col in (
            ("Arena S0","S0",TEAL),("SRTF-Tune","SRTF-Tune",BLUE),("Sia-MIP","Sia-MIP",NAVY))]))
    forest(f,groups)
    footer(f,"SRTF-Tune 为 Synergy 的异构适配。W1、W2 使用相同四卡作业，改变数据加载预算。W4、W5 使用相同的 Philly 窗口，改变到达间隔。",
        "横线为配对整窗重抽 5,000 次的百分位区间。P95 从全部作业计算，排队时间包括恢复等待。完整六组对照和三项指标区间见主实验数据表。")
    export(f,"main")


def confirm():
    f=frame("D     /     四卡验证","两种加载预算下的新窗口复验",
        "每种预算分别保留 8 个新窗口。两种预算的作业逐一配对，对照顺序固定。正值表示 Joint 耗时较短。",
        "新种子 62401–62408    ·    128 张异构 GPU")
    data={(r["scene"],r["control"]):r for r in read("d","comparisons.csv")}
    assert len(data)==14
    groups=[]
    for i,sc in enumerate(("w90-quad-250","w90-quad-125"),1):
        batch=[]
        for ctl,color in (("S0",TEAL),("SRTF-Tune",BLUE),("Sia-MIP",NAVY),("Gavel-TP",NAVY),
                          ("AFS-L",NAVY),("AFS-Host",NAVY),("Fixed",RUST)):
            r=data[sc,ctl]
            r.update(mean_jct_ci025=r["mean_jct_lo"],mean_jct_ci975=r["mean_jct_hi"])
            batch.append(("Arena S0" if ctl=="S0" else ctl,r,color))
        groups.append(("W"+str(i)+"  "+DESC["W"+str(i)],batch))
    forest(f,groups)
    footer(f,"Fixed 仅关闭根据主机数据供给改变并行计划的能力。SRTF-Tune 采用 Task 4.22 的异构适配实现。其他基线沿用主实验的配置。",
        "横线为配对整窗重抽 5,000 次的百分位区间。新窗口与主实验来自同一生成分布，检验该场景内的重复性。")
    export(f,"confirm")


def cpu():
    d=read("b")
    assert len(d)==24
    f=frame("B     /     CPU 实测","多个读取进程竞争同一逻辑处理器时的单进程吞吐",
        "纵轴为实测吞吐除以预测吞吐。1 代表完全符合按份额线性缩放的预测。点为三轮中位数，竖线为三轮最小值至最大值。",
        "4 条数据管线    ·    6 档并发    ·    3 轮随机顺序")
    fields=("ratio_model","ratio_local")
    lo=min(.8,min(float(r[k+"_min"]) for r in d for k in fields))
    hi=max(1.2,max(float(r[k+"_max"]) for r in d for k in fields))
    for i,(pipe,name) in enumerate((("augmix","图像增强   AugMix"),("online","在线分词   Online"),
                                    ("tokens","预分词   Tokens"),("standard","常规图像   Standard"))):
        x=.087+.469*(i%2)
        y=.487-.303*(i//2)
        ax=f.add_axes([x,y,.374,.20])
        clean(ax,"y")
        label(f,x,y+.233,name,11.2,NAVY,True)
        ax.axhline(1,color=MUTED,ls="--",lw=1)
        rows=sorted([r for r in d if r["pipe"]==pipe],key=lambda t:int(t["k"]))
        for dx,c,k,sym in zip((-.062,.062),(BLUE,TEAL),fields,("o","s")):
            xs=[int(t["k"])+dx for t in rows]
            ys=[float(t[k]) for t in rows]
            rng=[[abs(m-float(t[k+z])) for m,t in zip(ys,rows)] for z in ("_min","_max")]
            ax.errorbar(xs,ys,yerr=rng,color=c,marker=sym,ms=4.3,lw=1.3,capsize=3)
        ax.set(ylim=(max(0,lo-.06),hi+.06),xlim=(.6,8.4),xticks=[1,2,3,4,6,8])
        if i>=2:
            ax.set_xlabel("竞争进程数",fontsize=10,color=MUTED)
    label(f,.088,.061,"圆点   历史单核标定值 / k",10,BLUE,True)
    label(f,.36,.061,"方点   同轮单进程速率 / k",10,TEAL,True)
    label(f,.94,.061,"常规图像仅作补充对照。全部测量均在本地 CPU 上完成。",9.6,MUTED,ha="right")
    export(f,"cpu")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--figure",choices=("all","main","cpu","confirm"),default="all")
    args=p.parse_args()
    style()
    plt.rcParams["pdf.fonttype"]=42
    for func in (main,cpu,confirm):
        if args.figure in ("all",func.__name__):
            func()
