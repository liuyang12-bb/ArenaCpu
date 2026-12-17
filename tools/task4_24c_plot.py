"""Draw the seven conditional contrasts from the verified statistics as portable SVG."""
import argparse
import csv
from hashlib import sha256
import json
from math import ceil,floor
from pathlib import Path
from xml.etree import ElementTree as ET

BASE=Path(__file__).resolve().parents[1]/"results/task4_24c"
LABELS=(("C","主动分配 CPU"),("H","主机供给参与 GPU 评分"),("A","并行计划选择"),
        ("Q","同级短作业优先"),("G+H","GPU 决策与主机评分"),
        ("H+C+A","主机评分、CPU 与并行计划"),("G|H=0","关闭主机评分时加入 G"))
PANELS=(("W1","全四卡请求  ·  β = 0.25"),("W2","全四卡请求  ·  β = 0.125"),("W3","混合卡数  ·  β = 0.25"))
INK="#112b46"
MUTED="#53677a"
GOOD="#006d62"
BAD="#ad461b"
CROSS="#536a8b"


def plot():
    path=BASE/"summary.csv"
    cert=json.loads((BASE/"stats.json").read_bytes())
    if not cert["verified"] or cert["tables"]["summary.csv"]!=sha256(path.read_bytes()).hexdigest():
        raise ValueError("Unsigned summary")
    with path.open(encoding="utf8",newline="") as f:
        items={(r["workload"],r["contrast"]):r for r in csv.DictReader(f)}
    if len(items)!=21:
        raise ValueError("Incomplete summary")
    svg=ET.Element("svg",xmlns="http://www.w3.org/2000/svg",width="1380",height="780",
                   viewBox="0 0 1380 780",role="img",**{"aria-labelledby":"title desc"})
    ET.SubElement(svg,"title",id="title").text="七项调度对照的平均 JCT 降幅"
    ET.SubElement(svg,"desc",id="desc").text="三种工作负载，点为合并平均 JCT 降幅，线为配对重采样 95% 区间。正值表示启用后作业完成更快。"
    def add(tag,**kw):
        return ET.SubElement(svg,tag,{k.replace("_","-"):str(v) for k,v in kw.items()})
    def label(x,y,text,size=17,fill=INK,weight=400,anchor="start"):
        el=add("text",x=x,y=y,font_size=size,font_weight=weight,text_anchor=anchor,fill=fill,
               font_family="Arial, Microsoft YaHei, Noto Sans CJK SC, sans-serif")
        el.text=text
    def line(x,y,z,v,color="#dde5ed",width=1):
        add("line",x1=x,y1=y,x2=z,y2=v,stroke=color,stroke_width=width)
    add("rect",width=1380,height=780,fill="#ffffff")
    label(32,48,"不同调度决策对平均 JCT 的影响",30,INK,700)
    label(32,83,"启用该项后的平均 JCT 降幅（%）     点为合并估计，横线为配对 95% 区间。",18,MUTED)
    for pos,(color,name) in enumerate(((GOOD,"下降"),(CROSS,"区间含零"),(BAD,"增加"))):
        x=970+pos*130
        add("circle",cx=x,cy=63,r=6,fill=color)
        label(x+14,69,name,17,color,600)
    add("rect",x=22,y=113,width=1336,height=100,fill="#eef4f8",rx=6)
    label(39,152,"加入的调度决策",19,INK,700)
    label(39,189,"每项均与对应的关闭配置比较",15,MUTED)
    low=5*min(-1,floor(min(float(r["mean_jct_ci025"]) for r in items.values())/5))
    high=5*max(1,ceil(max(float(r["mean_jct_ci975"]) for r in items.values())/5))
    ticks=5 if high-low<=35 else 10
    for i,(key,name) in enumerate(LABELS):
        y=249+64*i
        if i%2:
            add("rect",x=22,y=y-32,width=1336,height=64,fill="#f8fafc")
        label(38,y+6,"G" if key=="G|H=0" else key,17,"#285b87",700)
        label(112,y+6,name,16,INK,500)
        line(26,y+32,1353,y+32)
    for k,(w,name) in enumerate(PANELS):
        x0=365+335*k
        line(x0-20,122,x0-20,665)
        label(x0,150,w,20,INK,700)
        label(x0+48,150,name,16,MUTED,500)
        axis=lambda v: round(x0+10+215*(v-low)/(high-low),2)
        for tick in range(low,high+1,5):
            if tick%ticks and tick not in (low,high):
                continue
            x=axis(tick)
            line(x,215,x,664,"#7f92a6" if tick==0 else "#dee6ef",1.8 if tick==0 else 1)
            label(x,191,str(tick),15,INK if tick==0 else MUTED,600 if tick==0 else 400,"middle")
        for i,(key,_) in enumerate(LABELS):
            r=items[w,key]
            est,lo,hi=(float(r["mean_jct_"+j]) for j in ("drop_pct","ci025","ci975"))
            y=249+64*i
            col=GOOD if lo>0 else BAD if hi<0 else CROSS
            group=add("g")
            ET.SubElement(group,"title").text=f'{w} {r["arm"]} / {r["control"]}  {est:+.2f}% [{lo:.2f}, {hi:.2f}]'
            for x in (axis(lo),axis(hi)):
                line(x,y-6,x,y+6,col,2)
            line(axis(lo),y,axis(hi),y,col,3)
            ET.SubElement(group,"circle",cx=str(axis(est)),cy=str(y),r="6.5",fill=col,stroke="#fff",
                          **{"stroke-width":"1.5"})
            label(x0+300,y+6,f"{est:+.2f}",18,col,700,"end")
    label(35,707,"前六行以完整策略 Joint 为终点。末行比较 GQCA 与 QCA，固定关闭主机评分 H，单独考察 GPU 决策 G。",17,INK,500)
    label(35,746,"每种负载每组 8 个窗口、2,560 个作业。按窗口配对重采样 5,000 次。各项对照的参照组不同，降幅不能相加。",16,MUTED)
    ET.indent(svg)
    raw=ET.tostring(svg,encoding="utf-8",xml_declaration=True)
    ET.fromstring(raw)
    return raw


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    dest=BASE/"ablation.svg"
    data=plot()
    if args.check:
        if dest.read_bytes()!=data:
            raise ValueError("Chart drift")
    else:
        dest.write_bytes(data)
