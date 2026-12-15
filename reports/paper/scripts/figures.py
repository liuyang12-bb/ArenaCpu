"""Generate the report figures with embedded Chinese fonts. Python 3.13, ReportLab + PyMuPDF."""
from pathlib import Path
from io import BytesIO
import csv,math,os
import fitz
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.colors import HexColor
OUT=Path(__file__).resolve().parents[1]; AS=OUT/'assets'
FONTROOT=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
for face,f in [('R','msyh.ttc'),('Song','simsun.ttc'),('T','times.ttf'),('TB','timesbd.ttf'),('Z','STZHONGS.TTF'),('B','msyhbd.ttc'),('N','consola.ttf')]:
    pdfmetrics.registerFont(TTFont(face,str(FONTROOT/f),subfontIndex=0))
navy='#162B3B'; text='#192631'; mid='#416176'; grey='#526D7F'; rule='#C9D9DF'
teal='#006A67'; deep='#005D51'; pale='#E8F3F2'; slate='#315D87'; blue='#E9F0F8'
orange='#9C501E'; peach='#FFF0E3'; bg='#F4F7F8'; white='#FFFFFF'
with (OUT/'arena_resource_aware_results.csv').open(encoding='utf-8-sig') as f:
    data={(r['experiment'],r['config'],r['metric']):r for r in csv.DictReader(f)}
def val(sc,p,k):return float(data['task4_5_'+sc,p,k]['value'])
class Pen:
    def __init__(self,c,h):self.c=c;self.h=h
    def box(self,x,y,w,h,col,r=3):
        c=self.c;c.setFillColor(HexColor(col));c.roundRect(x,self.h-y-h,w,h,r,stroke=0,fill=1)
    def t(self,x,y,s,size=10,color=text,b=False,align='l',mw=None):
        c=self.c;f='B' if b else 'R'
        width=pdfmetrics.stringWidth(s,f,size)
        if mw and width>mw:raise ValueError((s,width,mw))
        x-=width*dict(l=0,c=.5,r=1)[align]
        if x<-.3 or x+width>500.3:raise ValueError(('outside',s,x,width))
        c.setFillColor(HexColor(color));c.setFont(f,size);c.drawString(x,self.h-y-size*.36,s)
    def line(self,x,y,a,b,col=rule,width=.8,dash=False):
        c=self.c;c.setStrokeColor(HexColor(col));c.setLineWidth(width);c.setDash([3,2] if dash else [])
        c.line(x,self.h-y,a,self.h-b);c.setDash([])
    def edge(self,pts,col=grey,dash=False):
        for (x,y),(a,b) in zip(pts,pts[1:]):self.line(x,y,a,b,col,1,dash)
        t=math.atan2(b-y,a-x)
        for theta in (t+.47,t-.47):self.line(a,b,a-5*math.cos(theta),b-5*math.sin(theta),col,1.1)
    def dot(self,x,y,col,r=3):
        self.c.setFillColor(HexColor(col));self.c.circle(x,self.h-y,r,fill=1,stroke=0)

def profiling(d):
    def cell(x,y,w,a,b,c=navy,col=blue):
        d.box(x,y,w,39,col,1)
        d.t(x+w/2,y+11,a,10,c,True,'c')
        d.t(x+w/2,y+27,b,8.8,mid,False,'c',w-6)
    cell(0,25,101,'固定一个 Grid','卡型、卡数、级数')
    cell(117,25,103,'选择代理计划','负载偏差与通信量')
    cell(246,1,130,'计算核实测','按分片形状去重后计时',teal,pale)
    cell(246,49,130,'通信时间插值','按网络、原语及消息大小',teal,pale)
    cell(402,25,98,'流水线建模','估计迭代时间')
    d.edge([(101,44),(117,44)])
    for y in (20,68):
        d.edge([(220,44),(233,44),(233,y),(246,y)])
        d.edge([(376,y),(389,y),(389,44),(402,44)])
def comparison(d):
    d.box(15,0,220,23,navy,1);d.box(265,0,220,23,teal,1)
    d.t(125,11,'Arena 论文调度流程',11.2,white,True,'c')
    d.t(375,11,'本文实现的调度流程',11.2,white,True,'c')
    steps=[
      ('提交训练作业','记录模型、全局批量与资源请求','提交训练作业','另记录主机响应类别和业务等级'),
      ('生成代理计划并解耦剖析','获取各卡型和卡数下的 AP 速率','读取 GPU 性能与主机曲线','取计算和数据供给速率的较小值'),
      ('按业务优先级尝试启动','同级先到先试，受阻时同级回填','配置推荐与同级排序','线性松弛及贪心装箱，保留级间优先'),
      ('搜索可行的物理放置','比较迁移、缩卡和换型的吞吐增量','生成可行位置并试算节点配额','二维背包分配 CPU 和缓存，比较全表进度'),
      ('利用剩余资源升级','逐次选择有利的扩卡或换型动作','比较单作业升级与两作业配对','校验物理位置、进度增益与预计完成时间'),
      ('运行时并行计划搜索与执行','剪枝后确定并行策略，执行训练','提交布局并按最终配额推进','计入槽位重配开销，按有效速率扣减工作量'),
      ('完成并释放资源','提交下一批任务或发生完成事件时重调度','完成并释放资源','其余作业按更新后的剩余量参加下一轮')]
    for i,step in enumerate(steps):
        y=33+45*i
        for col,x in enumerate((15,265)):
            title,sub=step[col*2:col*2+2]
            changed=col and i!=6
            co=teal if changed else navy
            d.box(x,y,220,35,pale if changed else bg,1);d.box(x,y,2.3,35,co,0)
            d.t(x+110,y+10.5,title,9.85,co,True,'c',213)
            d.t(x+110,y+25.5,sub,8.5,mid,False,'c',213)
            if i<6:d.edge([(x+110,y+35),(x+110,y+45)],co)
        d.line(238,y+17,262,y+17,rule,.8,True)
    d.edge([(15,320),(3,320),(3,140),(15,140)],mid)
    d.edge([(485,320),(497,320),(497,95),(485,95)],teal)
def effects(d):
    modes=[('joint_fifo vs share_fifo','同为 FIFO',slate),
           ('joint_short vs share_short','同为短作业优先',teal),
           ('joint_short vs share_fifo','完整方法相对基线',orange)]
    d.t(0,9,'平均 JCT 降幅（%）',9.2,navy,True)
    X=lambda x:97+(x-15)*29.5
    for n,(p,lab,col) in enumerate(modes):
        x=(111,211,345)[n]
        d.line(x,9,x+16,9,col,1.5);d.dot(x+8,9,col,2.5)
        d.t(x+22,9,lab,8.7,col,True)
    for x in range(16,28,2):
        d.line(X(x),26,X(x),175,rule,.6)
        d.t(X(x),186,str(x),8.7,mid,False,'c')
    for i,(sc,name) in enumerate([('balanced','优先级均衡'),('ordinary','普通作业为主'),('high','高优作业较多')]):
        y=48+i*51
        if i:d.line(0,y-25,500,y-25,rule,.6)
        d.t(1,y,name,9.6,navy,True)
        for a,(p,lab,col) in enumerate(modes):
            h=y+(a-1)*14
            r=data['task4_5_'+sc,p,'mean_JCT_reduction']
            lo,mu,hi=(float(r[k]) for k in ['lo95','value','hi95'])
            d.line(X(lo),h,X(hi),h,col,1.4)
            d.dot(X(mu),h,col,2.7)
            for end in [lo,hi]:d.line(X(end),h-2.8,X(end),h+2.8,col,1.2)
            d.t(X(hi)+6,h,f'{mu:.2f}',9,col,True)
def resident(d):
    with (OUT/'unfinished.csv').open(encoding='utf-8-sig') as f:r=list(csv.DictReader(f))
    d.t(1,8,'未完成作业数（个）',9.5,navy,True)
    l=35;rr=491
    X=lambda t:l+(t+250)*(rr-l)/2120
    Y=lambda v:135-105*v/250
    d.box(l,24,X(0)-l,111,bg,0)
    for v in [0,50,100,150,200,250]:
        d.line(l,Y(v),rr,Y(v),rule,.5);d.t(l-6,Y(v),str(v),8.1,mid,False,'r')
    d.line(X(0),24,X(0),135,grey,1,True)
    for t in [-250,0,300,600,900,1200,1500,1800]:
        d.line(X(t),135,X(t),138,mid,.6);d.t(X(t),145,str(t),8,mid,False,'c')
    for k,(p,lab,col) in enumerate([('share_fifo','按卡共享与 FIFO',slate),('joint_short','本文完整方法',teal)]):
        x=253+132*k
        d.line(x,8,x+21,8,col,1.8);d.t(x+26,8,lab,9,col,True)
        c=d.c;path=c.beginPath()
        for i,row in enumerate(r):
            x=X(int(row['minutes_relative_to_cutoff']));y=d.h-Y(float(row[p]))
            if not i:path.moveTo(x,y)
            else:path.lineTo(x,prev);path.lineTo(x,y)
            prev=y
        c.setStrokeColor(HexColor(col));c.setLineWidth(1.25);c.drawPath(path,stroke=1,fill=0)
    d.t(111,24,'停止提交',8.4,grey)
    d.t(257,161,'相对提交截止时刻（分钟）',9,mid,False,'c')
figs={'profiling':(profiling,89),'comparison':(comparison,342),'effects':(effects,195),'resident':(resident,168)}
def draw(c,name,x,y,width):
    fn,h=figs[name];c.saveState();c.translate(x,y);c.scale(width/500,width/500)
    fn(Pen(c,h));c.restoreState()
if __name__=='__main__':
    AS.mkdir(exist_ok=True)
    for name,(fn,h) in figs.items():
        buf=BytesIO();c=Canvas(buf,pagesize=(500,h));draw(c,name,0,0,500);c.showPage();c.save()
        doc=fitz.open(stream=buf.getvalue(),filetype='pdf')
        doc[0].get_pixmap(matrix=fitz.Matrix(3.5,3.5)).save(AS/(name+'.png'))
        print(name,h)
