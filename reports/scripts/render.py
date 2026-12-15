"""Render the Markdown source into a print PDF. All figures are redrawn as vectors."""
import re, math, os
from hashlib import sha256
import fitz
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from figures import OUT,AS,draw,figs,navy,text,grey,rule,mid,teal,deep,pale,slate,blue,orange,peach,bg,white
from functools import lru_cache
WIDTH,HEIGHT=A4; LEFT=42; W=WIDTH-2*LEFT
PDF=OUT/'arena_resource_aware_report.pdf'
src=(OUT/'arena_resource_aware_report.md').read_text(encoding='utf8')
pages=[s.strip() for s in src.split('<!-- page -->')]
sections=['研究摘要','原版机制','问题定位','资源决策','资源决策','调度流程','调度流程','实验设计','实验设计','实验结果','代价与归因','结论与边界','实现索引','证据索引']
widths=[[22,32,23,23],[21,16,17,16,15,15],[23,77],[20,25,36,19],[18,43,39],[17,21,14,15,20,13],[34,22,21,23],[31,23,23,23],[29,21,23,13.5,13.5],[16,40,44],[25,75]]
def elements(chunk,tab):
    out=[]
    for x in chunk.split('\n\n'):
        x=x.strip()
        if not x:continue
        if x.startswith('|'):
            cells=[[c.strip() for c in line.strip('|').split('|')] for line in x.splitlines()]
            assert all(len(row)==len(widths[tab]) for row in cells),(tab,cells)
            out.append(('table',([cells[0]]+cells[2:],widths[tab])));tab+=1
        elif x.startswith('!['):out.append(('figure',re.search(r'assets/(\w+).png',x)[1]))
        elif x.startswith('# '):out.append(('title',x[2:]))
        elif x.startswith('## '):out.append(('h2',x[3:]))
        elif x.startswith('### '):out.append(('h3',x[4:]))
        elif x.startswith('> '):out.append(('quote',x.replace('> ','').replace('<br>','')))
        elif x.startswith('*') and not x.startswith('**'):out.append(('caption',x.strip('*')))
        elif x.startswith(chr(96)*3):out.append(('code','\n'.join(x.splitlines()[1:-1])))
        elif x.startswith('1. '):
            for item in x.splitlines():out.append(('item',item))
        else:out.append(('para',x))
    if out[0][0]=='h3':out[0]=('top',out[0][1])
    return out,tab
@lru_cache(maxsize=20000)
def width(s,f,size):return fm.stringWidth(s,f,size)
missing=set()
def glyphs(raw,face):
    out=[]
    for part in re.split(r'(\*\*.*?\*\*|\[[^\]]+\]\(.*?\))',raw):
        if not part:continue
        url=None;co=None;f=face
        if part.startswith('**'):
            part=part[2:-2];f='B'
        elif part.startswith('[') and '](' in part:
            part,url=part[1:-1].split('](',1)
            if not url.startswith('https://'):url=None
            co=deep
        part=part.replace(chr(96),'')
        for ch in part:
            actual=f if not (face=='N' and ord(ch)>127) else 'R'
            if ch!='\n' and ord(ch) not in fm.getFont(actual).face.charWidths:missing.add((ch,actual))
            out.append((ch,actual,co,url))
    return out
def wrap(raw,face,size,avail):
    atoms=glyphs(raw,face);n=len(atoms);i=0;out=[]
    while i<n:
        t=i;s=0;cut=None
        while t<n and atoms[t][0]!='\n':
            ch,f,_,_=atoms[t];w=width(ch,f,size)
            if s+w>avail:break
            s+=w;t+=1
            if t>=n:break
            nxt=atoms[t][0]
            if nxt in '。，、）】；：？！％%）〕”’.,?!)]、' or ch in '《【（“‘[(':continue
            if (ord(ch)<128 and ord(nxt)<128 and ch not in ' /-,' and nxt not in ' '):continue
            cut=t
        if t<n and atoms[t][0]!='\n' and cut and cut>i+min(6,(t-i)*.45):t=cut
        if t==i and atoms[t][0]!='\n':raise ValueError(raw)
        line=atoms[i:t]
        while line and line[-1][0]==' ':line.pop()
        out.append(line)
        if t<n and atoms[t][0]=='\n':t+=1
        else:
            while t<n and atoms[t][0]==' ':t+=1
        i=t
    return out
def line_at(c,x,y,atoms,size,color,align=0):
    runs=[]
    for ch,f,co,url in atoms:
        key=f,co or color,url
        if not runs or runs[-1][0]!=key:runs.append([key,''])
        runs[-1][1]+=ch
    w=sum(width(t,info[0],size) for info,t in runs)
    x-=align*w
    for (f,co,url),t in runs:
        nw=width(t,f,size)
        assert x>=LEFT-1.5 and x+nw<=WIDTH-LEFT+1.5,(x,t,nw)
        c.setFillColor(HexColor(co));c.setFont(f,size);c.drawString(x,HEIGHT-y,t)
        if url:c.linkURL(url,(x,HEIGHT-y-2,x+nw,HEIGHT-y+size),relative=0,thickness=0)
        x+=nw
def label(c,x,y,t,z,col=navy,f='R',a=0):line_at(c,x,y,glyphs(t,f),z,col,a)
def rect(c,x,y,w,h,color):
    c.setFillColor(HexColor(color));c.rect(x,HEIGHT-y-h,w,h,stroke=0,fill=1)
def render(c,items,p,scale,space=1.0):
    Y=59; pad=scale*space
    def block(lines,x,top,sz,lead,col,align=0):
        if c:
            for i,line in enumerate(lines):line_at(c,x,top+sz+i*lead,line,sz,col,align)
        return len(lines)*lead
    for ix,(kind,s) in enumerate(items):
        if kind in ('h2','top','title','h3'):
            if kind=='title':
                if c:label(c,LEFT,Y+23,s,23.2,navy,'B')
                Y+=37*space
            elif kind=='h2' or kind=='top':
                size=18.4 if kind=='h2' else 16.3
                if p==1:size=12
                if c:
                    if '　' in s:
                        number,name=s.split('　',1)
                        label(c,LEFT,Y+size,number,size-1,teal,'B')
                        label(c,LEFT+width(number,'B',size-1)+12,Y+size,name,size,navy,'B')
                    else:label(c,LEFT,Y+size,s,size,navy,'B')
                Y+=(size+13)*space
            else:
                Y+=5*pad
                if c:label(c,LEFT,Y+12,s,12.3,deep,'B')
                Y+=22*pad
        elif kind in ('para','caption','item','quote','code'):
            if kind=='code':
                fs=(9.35 if p==6 else 9.1)*scale
                ln=wrap(s,'N',fs,W-24)
                step=fs*(1.58 if p==6 else 1.47)*space
                if c:rect(c,LEFT,Y,W,len(ln)*step+15,blue)
                Y+=block(ln,LEFT+11,Y+6,fs,step,navy)+15+8*pad
            elif kind=='quote':
                fs=10.8*scale;ln=wrap(s,'R',fs,W-26)
                step=fs*1.56*space
                if c:
                    rect(c,LEFT,Y,W,len(ln)*step+15,pale);rect(c,LEFT,Y,3,len(ln)*step+15,teal)
                Y+=block(ln,LEFT+12,Y+6,fs,step,deep)+15+9*pad
            elif kind=='item':
                fs=10.55*scale;ln=wrap(s[3:],'R',fs,W-22)
                if c:label(c,LEFT,Y+fs,'0'+s[0],fs,teal,'B')
                Y+=block(ln,LEFT+21,Y,fs,fs*1.48*space,text)+4*pad
            else:
                note=kind=='caption'
                fs=(8.75 if note else (10.85 if p<13 else 10.2))*scale
                Y+=block(wrap(s,'R',fs,W),LEFT,Y,fs,fs*(1.46 if note else 1.59)*space,grey if note else text)
                Y+=(10 if note else 7.7)*pad
        elif kind=='figure':
            w=W
            h=w*figs[s][1]/500
            if c:draw(c,s,LEFT,HEIGHT-Y-h,w)
            Y+=h+5*pad
        elif kind=='table':
            tab,ws=s
            fs=(9.35 if p<=12 else 8.95)*scale
            ww=[W*w/100 for w in ws];px=5.2*scale
            lead=fs*1.42*space
            for ri,row in enumerate(tab):
                content=[wrap(cell,'B' if ri==0 else 'R',fs,w-2*px) for w,cell in zip(ww,row)]
                rh=max(len(ln) for ln in content)*lead+9*pad
                if c:
                    rect(c,LEFT,Y,W,rh,navy if ri==0 else (bg if ri%2 else '#FFFFFF'))
                    x=LEFT
                    for ci,(ln,w) in enumerate(zip(content,ww)):
                        use_num=len(row)>3 and ci>0 and p in (7,10,11,12)
                        tx=x+w-px if use_num else x+px
                        block(ln,tx,Y+(rh-len(ln)*lead)*.5-.3,fs,lead,white if not ri else (deep if not ci else text),int(use_num))
                        x+=w
                Y+=rh
            if c:rect(c,LEFT,Y,W,.6,rule)
            Y+=6*pad
    return Y
def book():
    assert len(pages)==len(sections)
    c=Canvas(str(PDF),pagesize=A4,pageCompression=1)
    c.setTitle('面向异构 GPU 集群的主机资源感知调度');c.setAuthor('ArenaCpu')
    tab=0
    for p,s in enumerate(pages,1):
        items,tab=elements(s,tab)
        title=items[0][1];c.bookmarkPage('pg'+str(p));c.addOutlineEntry(title,'pg'+str(p))
        rect(c,LEFT,23,4,11,teal)
        label(c,LEFT+10,32,'ArenaCpu',10,navy,'B')
        label(c,LEFT+71,32,'研究进展    /    异构 GPU 集群调度',8.5,grey)
        label(c,WIDTH-LEFT,32,sections[p-1],8.8,teal,'B',1)
        rect(c,LEFT,43,W,.6,rule)
        z=1.04
        while z>.79 and render(None,items,p,z)>784:z-=.01
        sp=1.
        while sp<1.12 and render(None,items,p,z,sp+.01)<773:sp+=.01
        y=render(c,items,p,z,sp)
        print(p,'font',round((10.85 if p<13 else 10.2)*z,2),'space',round(sp,2),'end',int(y))
        if y>789:raise RuntimeError(('overflow',p,y))
        rect(c,LEFT,796,W,.65,rule)
        label(c,LEFT,815,'2026.12.15     /     三级优先队列与资源分配实验',8.2,grey)
        label(c,WIDTH-LEFT,815,f'{p:02d}   /   {len(pages):02d}',8.7,navy,'B',1)
        c.showPage()
    assert tab==len(widths)
    c.save()
    if missing:raise ValueError(missing)
    doc=fitz.open(PDF)
    print('links',sum(len(p.get_links()) for p in doc))
    for i,page in enumerate(doc):
        extracted=page.get_text()
        assert sections[i] in extracted and '\ufffd' not in extracted and len(extracted)>350,(i,extracted[:80])
        assert all(v[0]>=LEFT-2 and v[2]<=WIDTH-LEFT+3 for v in page.get_text('blocks')),i
    print(len(doc),'pages. SHA-256',sha256(PDF.read_bytes()).hexdigest())
if __name__=='__main__':book()
