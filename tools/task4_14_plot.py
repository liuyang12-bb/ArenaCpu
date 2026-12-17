"""Generate Task 4.14 comparison figures from the checked portable tables."""
import argparse
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from task4_14_stats import BASE, load, rows, digest, require
from task4_5_plot import plt,style,TEAL,NAVY,MUTED,BLUE,RUST,FAINT

NAMES = {"Joint":"Joint","S0":"Arena S0","Gavel-TP":"Gavel-TP","Sia-MIP":"Sia-MIP",
         "AFS-L":"AFS-L","AFS-Host":"AFS-Host","Fixed":"Fixed","FCFS":"FCFS"}
ORDER = ["Joint","AFS-Host","Fixed","AFS-L","Sia-MIP","S0","Gavel-TP"]
PALETTE = ["#A45B31","#E6AA63","#3E7397"]


def label(f,x,y,s,size=10,c=NAVY,bold=False,ha="left"):
    f.text(x,y,s,fontsize=size,color=c,weight="bold" if bold else "normal",ha=ha,va="center")


def canvas(tag,title,deck):
    f = plt.figure(figsize=(13.6,7.45),dpi=145,facecolor="white")
    label(f,.047,.928,"ArenaCpu    /    Task 4.14    /    "+tag,11,TEAL,True)
    label(f,.955,.928,"128 张 GPU    ·    8 个配对窗口    ·    每组 2,560 个作业",10,MUTED,ha="right")
    label(f,.045,.844,title,19,NAVY,True)
    label(f,.047,.773,deck,10.6,MUTED)
    return f


def get(base,k):
    p = base/(k+".csv")
    require(digest(p)==load(base/"audit.json")["uncompressed_sha256"][p.name],p.name)
    return list(rows(p))


def primary(base):
    data = {r["arm"]:r for r in get(base,"arms") if r["scene"]=="w90-quad-125" and r["group"]=="B"}
    fig = canvas("主场景 B","平均完成时间缩短在哪里？",
                "每条横柱表示平均 JCT，分成首次启动前等待、暂停后等待和实际占卡时间。右侧单独列出 P95，单位为分钟。")
    for x,name,c in zip([.163,.302,.443],["首次启动前等待","暂停后等待","占卡时间"],PALETTE):
        fig.add_artist(Rectangle((x,.688),.014,.018,transform=fig.transFigure,color=c,lw=0))
        label(fig,x+.021,.697,name,10,MUTED)
    for x,title in [(.772,"平均 JCT"),(.855,"累计等待"),(.935,"P95 JCT")]:
        label(fig,x,.697,title,10.2,MUTED,True,"center")
    ax = fig.add_axes([.163,.192,.545,.453])
    ax.set(xlim=(0,1120),ylim=(-.5,len(ORDER)-.5))
    ax.set_xticks([0,200,400,600,800,1000])
    ax.set_yticks([])
    ax.tick_params(colors=MUTED,length=0,pad=6,labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="x",lw=.7,color=FAINT)
    for edge in ax.spines.values():
        edge.set_visible(False)
    for i,arm in enumerate(ORDER):
        r = data[arm]
        y = .192+.453*(1-(i+.5)/7)
        c = TEAL if arm=="Joint" else NAVY
        label(fig,.048,y,NAMES[arm],11.3,c,True)
        left = 0
        for k,col in zip(["mean_initial_wait_s","mean_resume_wait_s","mean_run_s"],PALETTE):
            w = float(r[k])/60
            ax.barh(6-i,w,height=.55,left=left,color=col,lw=0)
            left += w
        for x,k in zip([.772,.855,.935],["mean_jct_s","mean_queue_s","p95_jct_s"]):
            label(fig,x,y,format(float(r[k])/60,",.2f" if k!="p95_jct_s" else ",.0f"),
                  10.7,c,arm=="Joint","center")
    label(fig,.047,.094,"FCFS 按请求固定机型，95% 的作业集中于 A10。其平均 JCT 为 "
          +format(float(data["FCFS"]["mean_jct_s"])/60,",.2f")+" 分钟，单列以保留横轴可读性。",10,MUTED)
    label(fig,.047,.047,"Gavel-TP、Sia-MIP 和 AFS-L 均为适配版。AFS-Host 为共享 Joint 主机模型、CPU 分配和 AP 选择的加强对照。",9.7,MUTED)
    fig.savefig(base/"times.png")
    plt.close(fig)


def paired(base):
    fig = canvas("逐窗对照","主场景中，Joint 相对各基线的平均 JCT 降幅",
                 "小圆点代表单个 320 作业窗口。深色菱形代表合并降幅，粗线为按窗口配对重抽得到的 95% 区间。")
    def subset(k):
        return [x for x in get(base,k) if x["scene"]=="w90-quad-125" and x["group"]=="B"]
    raw = subset("pairs")
    points = {r["control"]:r for r in subset("comparisons")}
    ax = fig.add_axes([.171,.193,.505,.474])
    ax.set(ylim=(-.5,5.5),xlim=(0,45))
    ax.set_yticks([])
    ax.set_xticks([0,10,20,30,40],["0%","10%","20%","30%","40%"])
    ax.tick_params(length=0,labelsize=10,colors=MUTED,pad=8)
    ax.grid(axis="x",color=FAINT,lw=.8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for x,h in ((.747,"合并降幅"),(.876,"95% 区间")):
        label(fig,x,.696,h,10.3,MUTED,True,"center")
    for i,arm in enumerate(["S0","Gavel-TP","Sia-MIP","AFS-L","AFS-Host","Fixed"]):
        point = points[arm]
        y = .193+.474*(1-(i+.5)/6)
        col = TEAL if arm in ("AFS-L","AFS-Host") else BLUE
        label(fig,.047,y,NAMES[arm],11,NAVY,True)
        v,lo,hi = [float(point[k]) for k in ("mean_jct_drop_pct","mean_jct_lo","mean_jct_hi")]
        for t,r in enumerate(x for x in raw if x["control"]==arm):
            ax.scatter(float(r["mean_jct_drop_pct"]),5-i+(1 if t%2 else -1)*(.16+.02*(t//2)),
                       s=19,color=col,alpha=.57,lw=0)
        ax.plot([lo,hi],[5-i]*2,c=col,lw=3.1,solid_capstyle="round")
        ax.plot(v,5-i,marker="D",ms=7.5,mfc=col,mec="white",mew=.9)
        label(fig,.747,y,f"{v:.2f}%",11.5,col,True,"center")
        label(fig,.876,y,f"{lo:.2f}% – {hi:.2f}%",10.5,NAVY,False,"center")
    label(fig,.047,.093,"降幅采用各行对照为分母，正值表示 Joint 的时间更短。每组区间依据 5,000 次配对重抽计算。",10,MUTED)
    label(fig,.047,.048,"固定机型的 FCFS 单列于正文。主场景为 90% Wide-ResNet、全四卡请求、每卡 0.125 个加载核当量。",9.8,MUTED)
    fig.savefig(base/"paired.png")
    plt.close(fig)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=type(BASE),default=BASE)
    base = p.parse_args().base
    style()
    primary(base)
    paired(base)
