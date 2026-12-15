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
def duration(d):
    d.t(0,9,'均衡组每个作业的平均完成时间',11.5,navy,True)
    for x,k,color in [(302,'等待',slate),(361,'运行',teal)]:
        d.box(x,5,11,9,color,1);d.t(x+16,9,k,9.2,mid)
    d.t(498,9,'单位  分钟',9.1,mid,False,'r')
    x0=86; scale=346/360
    for t in range(0,361,60):
        x=x0+t*scale;d.line(x,27,x,129);d.t(x,140,str(t),8.2,grey,False,'c')
    for i,p in enumerate(['share_fifo','joint_fifo','joint_short']):
        label=('Share-FIFO','Joint-FIFO','Joint-Short')[i]; y=44+i*34
        d.t(0,y,label,10,navy,True)
        x=x0
        for k,col in [('mean_queue',slate),('mean_run',teal)]:
            a=val('balanced',p,k);w=a*scale;d.box(x,y-10,w,20,col,0)
            d.t(x+w/2,y,f'{a:.2f}',9.2,white,True,'c');x+=w
        d.t(x+6,y,f"{val('balanced',p,'mean_JCT'):.2f}",10,navy,True)
def arena(d):
    d.t(0,9,'Arena 论文流程',11,navy,True);d.t(253,9,'当前离线模拟中的处理',11,navy,True)
    rows=[
      ('作业提交及排队','模型、全局批量、资源请求','修改','增加业务等级、等待晋级与级内排序'),
      ('Grid 与代理计划','固定卡型、卡数和流水级数','离线','保留官方性能表，不生成新的代理'),
      ('解耦画像与跨格比较','计算核计时与通信代价合成','新增','用主机供给限制 GPU 可实现速率'),
      ('调度分配与物理放置','选择卡型、规模和节点槽位','修改','主机配额预演影响 GPU 候选排序'),
      ('运行时 AP 剪枝与训练','搜索或采用代理，执行训练','离线','读取优选迭代时间，按样本推进'),
      ('重调度与完成','迁移、扩缩和释放资源','修改','加入作业配对，保留原生放置校验')]
    for i,(title,sub,tag,desc) in enumerate(rows):
        y=25+i*37
        d.box(0,y,228,29,blue)
        d.t(9,y+14.5,title,9.3,navy,True,mw=105);d.t(223,y+14.5,sub,8.1,mid,False,'r',117)
        if i!=5:d.edge([(112,y+29),(112,y+36)],slate)
        d.edge([(231,y+14),(249,y+14)],mid)
        co,fg={'新增':(pale,teal),'修改':(peach,orange),'离线':(bg,grey)}[tag]
        d.box(253,y,247,29,co);d.t(263,y+14,tag,9.0,fg,True);d.t(295,y+14,desc,9.1,text,mw=200)
def loop(d):
    def step(x,y,w,n,title,sub,color=slate,fill=blue):
        d.box(x,y,w,40,fill,4);d.box(x,y,3,40,color,1)
        d.t(x+10,y+11,n,8.4,color,True)
        d.t(x+45,y+11,title,9.6,navy,True,mw=w-48)
        d.t(x+10,y+28,sub,8.55,text,mw=w-12)
    step(20,3,301,'沿用','结算上轮并登记事件','到达或完成触发资源决策，静默轮沿用上次配置')
    step(20,55,301,'新增','先求卡型和卡数建议，再释放已完成槽位','枚举有效速率，连续松弛后装箱。建议没有占用实卡',teal,pale)
    step(20,107,301,'修改','合并新旧队列，按有效等级尝试','计算晋级和同级顺序，对新作业检查首配建议',orange,peach)
    step(20,159,301,'修改','Arena 搜索可行槽位，候选共址试算','空槽、迁移、缩卡或换型。可行布局按全表进度比较',orange,peach)
    step(20,211,301,'新增','队列扫描结束后比较单作业升级与配对','核验双方位置、进度与预计完工时间，至多使用 10 步',teal,pale)
    step(20,263,301,'新增','确定节点配额并推进 300 秒','按新占槽位计费，取 GPU 与数据供给较小者扣减工作量',teal,pale)
    for i in range(5): d.edge([(165,43+52*i),(165,55+52*i)])
    d.edge([(20,283),(4,283),(4,23),(20,23)],slate)
    d.box(346,3,154,40,navy);d.t(423,15,'全部提交且全部完成',9.4,white,True,'c')
    d.t(423,30,'停止，记录全体作业 JCT',8.6,white,False,'c')
    d.edge([(321,23),(346,23)],slate)
    d.box(346,107,154,92,bg);d.t(356,120,'每个作业本次只试一次',9,navy,True)
    for i,line in enumerate(['成功则保留布局并继续。','失败者留队，只能再试同级。','名额用尽或无候选时结束。']):d.t(356,141+i*19,line,8.6,text)
    d.edge([(321,179),(346,179)],orange);d.edge([(346,127),(321,127)],orange)
    d.box(346,229,154,74,pale)
    d.t(356,241,'节点内资源不足时',9.5,deep,True)
    for i,line in enumerate(['淘汰超过容量的配额。','无净增益或含跨节点作业，','回到按实占卡数分配。']):d.t(356,258+i*16,line,8.6,text)
    d.edge([(346,283),(321,283)],teal)
    d.t(423,67,'无到达、无完成',9.1,slate,True,'c')
    d.t(423,83,'直接执行原配置',8.7,mid,False,'c')
def means(d):
    d.t(0,9,'相对同场景 Share-FIFO 的平均 JCT 降幅',11.3,navy,True)
    d.t(498,9,'点为合并估计，线为 95% 区间',8.8,grey,False,'r')
    for i,(lab,col) in enumerate(zip(['Joint-FIFO','Joint-Backfill','Joint-Short'],[slate,orange,teal])):
        x=8+i*112;d.line(x,31,x+18,31,col,1.5);d.dot(x+9,31,col);d.t(x+23,31,lab,9.1,col,True)
    d.t(498,31,'每组 8 窗  /  2,560 作业',8.3,grey,False,'r')
    X=lambda v:92+(v-16)*24
    for i,t in enumerate(['均衡','普通为主','高优较多']):
        y=76+i*60; d.box(0,y-28,500,56,bg if i!=1 else white)
        d.t(7,y,t,9.4,navy,True)
    for x in [16,18,20,22,24,26]:
        d.line(X(x),48,X(x),224,teal if x==20 else rule,.8,x==20);d.t(X(x),236,str(x)+'%',8.7,mid,False,'c')
    for i,sc in enumerate(['balanced','ordinary','high']):
        for j,p in enumerate(['joint_fifo','joint_backfill','joint_short']):
            v=data[('task4_5_'+sc,p+' vs share_fifo','mean_JCT_reduction')]
            a,m,b=[float(v[k]) for k in ('lo95','value','hi95')]
            col=[slate,orange,teal][j];y=60+i*60+j*16
            d.line(X(a),y,X(b),y,col,1.35);d.dot(X(m),y,col,3.1)
            for end in [a,b]:d.line(X(end),y-3,X(end),y+3,col,1.2)
            d.t(493,y,f'{m:.2f}   [{a:.2f}, {b:.2f}]',8.9,col,j==2,'r')
    d.t(493,236,'降幅及区间（%）',8.2,grey,False,'r')
def sensitivity(d):
    d.t(0,9,'均衡组不同晋级周期的逐窗表现',11.1,navy,True)
    d.t(498,9,'相对 Share-FIFO 的平均 JCT 降幅（%）',8.7,mid,False,'r')
    x=lambda i:47+50*i
    y=lambda p:166-(p-17)*9.6
    for p in (18,20,22,25,28,30):
        d.line(33,y(p),415,y(p),mid if p in [20,25] else rule,.65,p in [20,25])
        d.t(25,y(p),str(p),8.5,mid,False,'r')
    for i in range(8):d.t(x(i),175,str(4601+i),8.4,mid,False,'c')
    for j,(sc,col) in enumerate([('fast',teal),('balanced',slate),('slow',orange)]):
        p='joint_short vs share_fifo';z=[val(sc,p,'JCT_reduction_s'+str(4601+i)) for i in range(8)]
        assert max(z)<31 and min(z)>17
        for i,a in enumerate(z):
            if i:d.line(x(i-1),y(z[i-1]),x(i),y(a),col,1.2)
            d.dot(x(i),y(a),col,2.7)
        d.t(429,55+j*39,['30 分钟','60 分钟','120 分钟'][j],9,col,True)
        d.t(429,69+j*39,f"{val(sc,p,'mean_JCT_reduction'):.2f}%",9,col)
    d.t(221,192,'窗口种子（同一列使用相同作业）',8.5,grey,False,'c')
    d.t(429,33,'合并降幅',8.4,grey)
figs={'time':(duration,151),'arena':(arena,244),'loop':(loop,306),'means':(means,246),'period':(sensitivity,200)}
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
