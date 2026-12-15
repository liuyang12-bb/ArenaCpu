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
for face,f in [('R','msyh.ttc'),('B','msyhbd.ttc'),('N','consola.ttf')]:
    pdfmetrics.registerFont(TTFont(face,str(FONTROOT/f),subfontIndex=0))
navy='#112E45'; text='#1C3445'; mid='#416176'; grey='#526D7F'; rule='#C9D9DF'
teal='#007865'; deep='#005D51'; pale='#E3F4EF'; slate='#315D87'; blue='#E9F0F8'
orange='#9C501E'; peach='#FFF0E3'; bg='#F4F7F8'; white='#FFFFFF'
import json
records=json.loads((OUT/'evidence.json').read_bytes())
case=records['case']
def val(sc,p,k):return records['stats'][sc+'_'+p][dict(mean_queue='queue',mean_run='run',mean_JCT='jct')[k]]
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
def duration(d):
    d.t(0,9,'均衡组每个作业的平均完成时间',11.5,navy,True)
    for x,k,color in [(302,'等待',slate),(361,'运行',teal)]:
        d.box(x,5,11,9,color,1);d.t(x+16,9,k,9.2,mid)
    d.t(498,9,'单位  分钟',9.1,mid,False,'r')
    x0=86; scale=346/360
    for t in range(0,361,60):
        x=x0+t*scale;d.line(x,27,x,129);d.t(x,140,str(t),8.2,grey,False,'c')
    for i,p in enumerate(['share_fifo','joint_fifo','joint_short']):
        label=('按卡均分','只改资源','再改同级顺序')[i]; y=44+i*34
        d.t(0,y,label,10,navy,True)
        x=x0
        for k,col in [('mean_queue',slate),('mean_run',teal)]:
            a=val('balanced',p,k);w=a*scale;d.box(x,y-10,w,20,col,0)
            d.t(x+w/2,y,f'{a:.2f}',9.2,white,True,'c');x+=w
        d.t(x+6,y,f"{val('balanced',p,'mean_JCT'):.2f}",10,navy,True)
def profile(d):
    for i,(label,sub) in enumerate([('按配置分组','卡型、卡数、流水级数'),('每组选代表','平衡各段，减少通信'),('得到迭代用时','比较哪种配置更快')]):
        x=i*174
        d.box(x,3,152,50,blue if i!=2 else pale)
        d.t(x+76,18,label,11,navy if i!=2 else deep,True,'c')
        d.t(x+76,38,sub,9.5,mid,False,'c')
        if i<2:d.edge([(x+154,28),(x+171,28)],slate)
    d.box(0,73,219,48,bg);d.box(281,73,204,48,bg)
    for x,title,sub in [(109,'计算用时','相同形状的计算只测一次'),(390,'通信用时','按消息大小查表、插值')]:
        d.t(x,88,title,10.5,navy,True,'c');d.t(x,106,sub,9.2,mid,False,'c')
    d.edge([(244,53),(244,62),(109,62),(109,73)],slate)
    d.edge([(256,53),(256,62),(354,62),(354,73)],slate)
    d.edge([(219,97),(250,97),(250,136)],teal);d.line(281,97,250,97,teal,1)
    d.box(133,136,234,27,teal);d.t(250,149,'按执行顺序合成，扣除重叠时间',10,white,True,'c')
    d.edge([(367,149),(494,149),(494,62),(436,62),(436,54)],teal)
def dispatch(d):
    d.t(0,8,'一次调度事件中，Arena 要回答三个问题',11.6,navy,True)
    for i,(a,b,c) in enumerate([('启动顺序','现在轮到谁？','按优先级和到达次序尝试'),('资源调整','卡不够或有空余怎么办？','用性能表比较缩卡、换型与扩卡'),('物理放置','具体在哪些机器上跑？','检查节点、卡槽与通信局部性')]):
        y=29+i*47
        d.box(0,y,478,34,blue if i!=1 else pale)
        d.t(11,y+17,a,10.3,slate if i!=1 else deep,True)
        d.t(95,y+17,b,10.2,navy,True);d.t(284,y+17,c,9.6,mid)
        d.edge([(237,y+34),(237,y+46)],slate)
    d.box(0,170,478,34,navy);d.t(239,187,'细化并行方案，执行训练，完成后释放资源',10.7,white,True,'c')
    d.edge([(478,187),(495,187),(495,46),(478,46)],teal)
    d.t(240,221,'下一次有作业到达或完成时，重新检查分配。',9.6,teal,True,'c')
def swap(d):
    d.t(0,10,'同一模型，两种数据供给速度',11.5,navy,True);d.t(497,10,'单位  样本/秒',9.3,mid,False,'r')
    for x,lab in [(0,'第 17 轮  ·  换卡前'),(303,'第 18 轮  ·  换卡后')]:
        d.t(x+98,34,lab,10,mid,True,'c')
    for i,g in enumerate(['A100','A10']):
        y=49+68*i
        for step,x in [(17,0),(18,303)]:
            job,=[j for j in ['025','112'] if case[f'{step}_{j}']['gpu']==g]
            row=case[f'{step}_{job}']
            co=teal if job=='025' else slate
            d.box(x,y,197,57,pale if job=='025' else blue)
            d.t(x+11,y+15,'作业 '+job,10.5,co,True);d.t(x+187,y+15,g+'   /   '+str(int(row['cpu']))+' 核',9.2,mid,False,'r')
            d.t(x+11,y+39,f"{row['effective']:.2f}",14,navy,True)
            d.box(x+70,y+34,116,9,white,1)
            d.box(x+70,y+34,116*row['effective']/67.923,9,co,1)
    d.edge([(200,76),(300,146)],slate)
    d.line(201,146,299,76,white,5)
    d.edge([(200,146),(300,76)],teal)
    d.t(250,64,'025 换上快卡',9,teal,True,'c')
    d.t(250,161,'112 换到 A10',9,slate,True,'c')
    d.t(250,191,'色条表示实际模拟速率，满格为单张 A100 的 GPU 上限 67.92 样本/秒。',9,mid,False,'c')
def cores(d):
    d.t(0,9,'两张 A10 共用 12 个 CPU 核',11.3,navy,True)
    for x,job,col in [(313,'046',slate),(410,'112',teal)]:
        d.box(x,4,10,10,col,1);d.t(x+16,9,'作业 '+job,9.7,col,True)
    for i,title in enumerate(('按卡均分','按供给分配')):
        y=31+i*75
        d.t(0,y+14,title,10.2,navy,True);d.t(0,y+34,['固定布局反算','调度日志记录'][i],8.8,mid)
        x=87
        for j,col in [('046',slate),('112',teal)]:
            rec=case['18_'+j];c=6 if not i else int(rec['cpu'])
            rate=rec['effective'] if i else rec['fixed_six_core_rate']
            for k in range(c): d.box(x+k*34.4,y,32,25,col,1)
            d.box(x+34.4*c/2-17,y+3,34,19,col,0);d.t(x+34.4*c/2,y+12.5,str(c)+' 核',10.4,white,True,'c')
            d.t(x+34.4*c/2,y+42,f'{rate:.2f} 样本/秒',9.5,col,True,'c')
            x+=34.4*c
        if not i:d.line(0,93,500,93)
    d.t(250,179,'每个色块代表一核。GPU 数量和主机缓存均保持不变。',9,mid,False,'c')
figs={'profile':(profile,168),'dispatch':(dispatch,232),'swap':(swap,201),'cores':(cores,190),'duration':(duration,151)}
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
