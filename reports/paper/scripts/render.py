"""PDF typesetting for the research report, using vector paths for STIX mathematics."""
import os,re,math,fitz
from pathlib import Path
from functools import lru_cache
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from figures import OUT,navy,text,mid,teal,rule,draw,figs
import matplotlib
from matplotlib.textpath import TextPath
from matplotlib.path import Path as MPath
matplotlib.rcParams['mathtext.fontset']='stix'
BASE='arena_resource_aware_report'
pdf=OUT/(BASE+'.pdf')
pages=(OUT/(BASE+'.md')).read_text(encoding='utf8').split('<!-- page -->')
page_labels=['Arena 的性能剖析与调度原理']*2+['主机供给约束下的调度方法']*3+['调度器的整体比较']+['实验设计与结果']*3+['调度伪代码与运行记录']
W,H=A4
L=48
w=W-2*L
ink='#15202A'
missing=set()
@lru_cache(maxsize=2000)
def expr(s):
    path=TextPath((0,0),'$'+s+'$',size=12,usetex=False)
    b=path.get_extents()
    return path,b
def mathdraw(c,s,x,y,size,center=False,col=ink):
    path,b=expr(s);factor=size/12
    c.saveState();c.setFillColor(HexColor(col))
    c.translate(x,H-y);c.scale(factor,factor);c.translate(-b.x0,-(b.y0+b.y1)/2 if center else 0)
    p=c.beginPath()
    for q,cmd in path.iter_segments(curves=True,simplify=False):
        if cmd==MPath.MOVETO:p.moveTo(*q);x,y=q
        elif cmd==MPath.LINETO:p.lineTo(*q);x,y=q
        elif cmd==MPath.CURVE3:
            a,bj,tx,ty=q;p.curveTo((x+2*a)/3,(y+2*bj)/3,(tx+2*a)/3,(ty+2*bj)/3,tx,ty);x,y=tx,ty
        elif cmd==MPath.CURVE4:p.curveTo(*q);x,y=q[-2:]
        elif cmd==MPath.CLOSEPOLY:p.close()
    c.drawPath(p,fill=1,stroke=0,fillMode=1);c.restoreState()
@lru_cache(maxsize=16000)
def measure(t,f):
    return expr(t)[1].width/12+.145 if f=='math' else fm.stringWidth(t,f,1)
def txt(c,x,y,s,f='R',size=10,col=ink,align=0):
    n=measure(s,f)*size
    if c:
        c.setFillColor(HexColor(col));c.setFont(f,size);c.drawString(x-n*align,H-y,s)
    return n
def ruleline(c,x,y,x2,col=rule,weight=.55):
    if c:
        c.setLineWidth(weight);c.setStrokeColor(HexColor(col));c.line(x,H-y,x2,H-y)
@lru_cache(maxsize=900)
def tokenize(s,face):
    tokens=[]
    for part in re.split(r'(\$[^\n$]+\$|\*\*.*?\*\*|\[[^\]]+\]\(.*?\))',s):
        if not part:continue
        link=None;f=face
        if part.startswith('$'):
            tokens.append((part[1:-1],'math',None));continue
        if part.startswith('**'):f='B';part=part[2:-2]
        if '](' in part:
            part,link=part[1:-1].split('](',1)
        for ch in part:
            af=f
            if ord(ch)<127 and f in ('Song','Z'):
                af='T'
            if ord(ch) not in fm.getFont(af).face.charWidths:
                af='R'
            if ord(ch) not in fm.getFont(af).face.charWidths:missing.add(ch)
            tokens.append((ch,af,link))
    return tokens
def wrap(s,face,z,avail,first):
    atoms=tokenize(s,face);n=len(atoms)
    i=0;out=[]
    while i<n:
        a=0;j=i;last_break=0
        limit=avail-(first if not out else 0)
        while j<n:
            ch,f,_=atoms[j];inc=measure(ch,f)*z
            if a+inc>limit:break
            a+=inc;j+=1
            if j==n:break
            nxt=atoms[j][0]
            if nxt in '。，；：、！？）》”’〕〉】％,.;%)]' or ch in '（“‘【《([':continue
            if len(ch)==len(nxt)==1 and ord(ch)<128 and ord(nxt)<128 and ch not in ' /,-' and nxt!=' ':continue
            last_break=j
        if j<n and last_break>i+1:j=last_break
        if j==i:raise ValueError(('wrap',i,s))
        line=atoms[i:j]
        while line and line[-1][0]==' ':line=line[:-1]
        out.append(line);i=j
        while i<n and atoms[i][0]==' ':i+=1
    return out
def typeset(c,tokens,x,y,z,col,limit,justify=False,align=0):
    sizes=[measure(t,f)*z for t,f,_ in tokens];total=sum(sizes)
    start=x+align*(limit-total)
    extra=(limit-total)/max(len(sizes)-1,1) if justify else 0
    if extra>z*.135:extra=0
    if start+total>W-L+1:raise ValueError(('text overflow',start+total,y))
    if not c:return
    x=start
    link=None
    for (ch,f,url),wi in zip(tokens,sizes):
        if url!=link:
            if link:c.linkURL(link,(left,H-y-1,x,H-y+z),relative=0,thickness=0)
            left,link=x,url
        if f=='math':
            mathdraw(c,ch,x+.07*z,y,z)
        else:
            txt(c,x,y,ch,f,z,teal if url else col)
        x+=wi+extra
    if link:c.linkURL(link,(left,H-y-1,x,H-y+z),relative=0,thickness=0)
def unit(c,p,scale,spacing):
    y=54;z=11.35*scale;u=scale*spacing
    for k,para in enumerate(pages[p-1].strip().split('\n\n')):
        s=para.strip()
        if not s:continue
        if s.startswith('# '):
            txt(c,W/2,y+22,s[2:],'B',20.2,navy,.5);y+=40
        elif s.startswith('## ') or s.startswith('### '):
            sub=s.startswith('### ')
            size=(13.15 if sub else 16.1) if k else (14.1 if sub else 16.1)
            if k:y+=(4 if sub else 8)*u
            head=s.split(' ',1)[1]
            if c:
                c.bookmarkPage(head);c.addOutlineEntry(head,head,1 if sub else 0)
            txt(c,L,y+size,head,'B',size,navy)
            y+=size+8*u
        elif s.startswith('$$'):
            tag=re.search(r'\\tag\{(\d+)\}',s)[1]
            eq=s[2:s.index(r'\tag')].replace('\n',' ').strip()
            b=expr(eq)[1]
            size=min(13.3*scale,12*(w-49)/b.width)
            h=b.height*size/12
            y+=4*u
            if c:
                mathdraw(c,eq,L+(w-b.width*size/12)/2,y+h/2,size,True)
                txt(c,W-L-4,y+h/2+3.2,'('+tag+')','T',11,ink,1)
            y+=h+10*u
        elif s.startswith('!['):
            fig=re.search(r'assets/(\w+).png',s)[1]
            height=figs[fig][1]*w/500
            if c:draw(c,fig,L,H-y-height,w)
            y+=height+5
        elif s.startswith('```'):
            code=s.splitlines()[1:-1]
            fs=z*.86; step=fs*1.44*spacing
            ruleline(c,L,y,W-L,mid,.7)
            y+=5*u
            for nm,line in enumerate(code,1):
                v=line.lstrip()
                indent=(len(line)-len(v))//4
                txt(c,L+17,y+fs,str(nm).rjust(2,'0'),'T',fs*.92,mid,1)
                col=navy if indent<=1 else ink
                xx=L+26+indent*13
                if xx+txt(c,xx,y+fs,v,'R',fs,col)>W-L:raise ValueError(v)
                y+=step
            ruleline(c,L,y+1,W-L,mid,.7)
            y+=9*u
        elif s.startswith('|'):
            dims={7:[22,78],8:[23,19,15,14,14,15],10:[16,25,29,30]}[p]
            sizes=[w*t/100 for t in dims]
            fs=10.1*scale;step=fs*1.43*spacing
            ruleline(c,L,y,W-L,navy,1.05)
            for i,line in enumerate([s.splitlines()[0]]+s.splitlines()[2:]):
                row=[t.strip() for t in line.strip('|').split('|')]
                assert len(row)==len(dims)
                lines=[wrap(t,'B' if not i else 'Song',fs,w0-10,0) for t,w0 in zip(row,sizes)]
                rh=max(map(len,lines))*step+7*u;x=L
                for j,(block,wd) in enumerate(zip(lines,sizes)):
                    h=y+(rh-len(block)*step)*.5+fs
                    for ln in block:
                        typeset(c,ln,x+5,h,fs,navy if i==0 else ink,wd-10,False,.5 if p==8 and j>1 else 0)
                        h+=step
                    x+=wd
                y+=rh
                if i==0:ruleline(c,L,y,W-L,mid,.62)
                if p==8 and i==2:ruleline(c,L,y,W-L,rule,.5)
            ruleline(c,L,y,W-L,navy,.95);y+=9*u
        elif s.startswith('1. '):
            for j,t in enumerate(s.splitlines()):
                label='（%d）'%(j+1)
                fs=z*.96;off=fs*3.1
                lines=wrap(t[3:],'Song',fs,w-off,0)
                txt(c,L,y+fs,label,'Song',fs,navy)
                for n,ln in enumerate(lines):
                    typeset(c,ln,L+off,y+fs,fs,ink,w-off,n<len(lines)-1)
                    y+=fs*1.55*spacing
                y+=3*u
        else:
            iscap=s.startswith('*') and not s.startswith('**')
            ref=s.startswith('[')
            abstract=s.startswith('**摘')
            if iscap:s=s.strip('*')
            font='R' if iscap else 'Song'
            fs=(9.2 if iscap else 9.4 if ref else 10.5 if abstract else 11.35)*scale
            step=fs*(1.44 if ref or iscap else 1.62)*spacing
            inset=9 if abstract else 0
            off=0 if ref or iscap or s.startswith('**') else 2*fs
            block=wrap(s,font,fs,w-2*inset,off)
            for i,ln in enumerate(block):
                shift=0 if i else off
                typeset(c,ln,L+inset+shift,y+fs,fs,mid if iscap else ink,w-2*inset-shift,
                       i!=len(block)-1,.5 if iscap and len(block)==1 else 0)
                y+=step
            if abstract:
                y+=3;ruleline(c,L,y,W-L);y+=2
            y+=(4.2 if ref else 6.5 if iscap else 5.6)*u
    return y
def main():
    c=Canvas(str(pdf),pagesize=A4,pageCompression=1)
    c.setTitle('考虑主机数据供给的异构 GPU 集群调度');c.setAuthor('ArenaCpu')
    for p,title in enumerate(page_labels,1):
        txt(c,L,32,'异构 GPU 集群调度研究','R',8.8,mid)
        txt(c,W-L,32,title,'R',8.8,mid,1)
        ruleline(c,L,42,W-L,mid,.55)
        z=1.04
        while z>.81 and unit(None,p,z,1)>784:z-=.01
        sp=1.
        while sp<1.18 and unit(None,p,z,sp+.01)<778:sp+=.01
        y=unit(c,p,z,sp)
        print('page',p,'body',round(z*11.35,2),'spacing',round(sp,2),'end',int(y))
        assert y<788
        ruleline(c,L,798,W-L)
        txt(c,L,814,'ArenaCpu   ·   研究进展报告','R',8.4,mid)
        txt(c,W-L,814,f'{p}  /  {len(page_labels)}','T',10,mid,1)
        c.showPage()
    c.save()
    if missing:raise ValueError(missing)
    doc=fitz.open(pdf)
    assert len(doc)==len(pages)==10
    for p in doc:
        assert '\ufffd' not in p.get_text()
        assert all(b[0]>40 and b[2]<W-39 for b in p.get_text('blocks')),(p.number,p.get_text('blocks'))
    print('pages',len(doc),'references',sum(len(p.get_links()) for p in doc))
if __name__=='__main__':main()
