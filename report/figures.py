"""Draw the data figures of the final report from report/numbers/ into report/figures/.

    python report/figures.py

Needs NumPy and ReportLab. Uses the Lato fonts of the report if they are installed, otherwise DejaVu Sans from
matplotlib. The report's photo panels are not drawn here, because they contain Imagenette images.
"""
import math
from pathlib import Path
import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from analyse import DATA,HERE,read,js,write

OUT = HERE/'figures'
OUT.mkdir(exist_ok=True,parents=True)
REG,BOLD,ITALIC='Lato','LatoB','LatoI'
LATO=Path('/usr/share/fonts/truetype/lato')
for tag,n,other in [(REG,'Regular',''),(BOLD,'Bold','-Bold'),(ITALIC,'Italic','-Oblique')]:
    if LATO.exists():
        font=LATO/('Lato-'+n+'.ttf')
    else:
        import matplotlib
        font=Path(matplotlib.get_data_path())/'fonts/ttf'/('DejaVuSans'+other+'.ttf')
    pdfmetrics.registerFont(TTFont(tag,str(font)))
NAVY='#163856'; BLUE='#245CA0'; TEAL='#007368'; RED='#B3481D'; SLATE='#4B6175'
GRID='#D3DEE5'; WHITE='#FFFFFF'; LIGHT='#EFF5F8'; BLACK='#132C41'; AMBER='#ECA558'; PURPLE='#754C8B'
PW=495
CW=238
STEPS=[1,2,4,8,16,32,64,128]
def fmt(t):
    return str(t).replace('-','−')
def fig(name,w,h):
    global c
    c=Canvas(str(OUT/(name+'.pdf')),pagesize=(w,h),invariant=True,pageCompression=1,initialFontName=REG)
    c.setAuthor('Naicheng Jiang and Oguzhan Oguz')
    c.setTitle('EQ2445 / '+name)
    c.setLineCap(1);c.setLineJoin(1)
def line(x,y,r,s,col=SLATE,w=.65,dash=None):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.setDash(dash or [])
    c.line(x,y,r,s);c.setDash([])
def rect(x,y,w,h,fill,edge=None,lw=.5):
    c.setFillColor(HexColor(fill))
    if edge: c.setStrokeColor(HexColor(edge));c.setLineWidth(lw)
    c.rect(x,y,w,h,fill=1,stroke=int(bool(edge)))
def label(x,y,t,col=BLACK,size=8,f=REG,align='center',rot=0):
    c.saveState();c.translate(x,y);c.rotate(rot);c.setFillColor(HexColor(col));c.setFont(f,size)
    {'center':c.drawCentredString,'left':c.drawString,'right':c.drawRightString}[align](0,-size*.33,str(t))
    c.restoreState()
def marker(x,y,color,shape='o',r=2.15,hollow=False):
    c.setStrokeColor(HexColor(color));c.setLineWidth(1)
    c.setFillColor(HexColor(WHITE if hollow else color))
    if shape=='o': c.circle(x,y,r,stroke=1,fill=1)
    elif shape=='s': c.rect(x-r,y-r,2*r,2*r,stroke=1,fill=1)
    elif shape in ('+','x'):
        a=r*1.25
        if shape=='+':
            line(x-a,y,x+a,y,color,1.3);line(x,y-a,x,y+a,color,1.3)
        else:
            line(x-a,y-a,x+a,y+a,color,1.3);line(x-a,y+a,x+a,y-a,color,1.3)
    else:
        p=c.beginPath()
        if shape=='^':
            p.moveTo(x,y+r*1.4);p.lineTo(x-r*1.3,y-r);p.lineTo(x+r*1.3,y-r)
        elif shape=='d':
            p.moveTo(x,y+r*1.4);p.lineTo(x-r*1.38,y);p.lineTo(x,y-r*1.4);p.lineTo(x+r*1.38,y)
        p.close();c.drawPath(p,stroke=1,fill=1)
def curve(x,y,points,col,shape='o',w=1.5,dash=None,r=1.95,hollow=False):
    points=[(x(a),y(b)) for a,b in points]
    for (a,b),(d,e) in zip(points,points[1:]):line(a,b,d,e,col,w,dash)
    if shape:
        for a,b in points:marker(a,b,col,shape,r,hollow)
def key(x,y,t,color,shape='o',dash=None,r=1.75,hollow=False):
    line(x,y,x+14,y,color,1.4,dash)
    if shape:marker(x+7,y,color,shape,r,hollow)
    label(x+18,y,t,color,8,BOLD,'left')
def axes(box,xrange,yrange,xticks,yticks,xtitle='',ytitle='',zero=False,sy=7.6):
    l,b,w,h=box
    x=lambda a:l+w*(a-xrange[0])/(xrange[1]-xrange[0])
    y=lambda a:b+h*(a-yrange[0])/(yrange[1]-yrange[0])
    for a,t in yticks:
        line(l,y(a),l+w,y(a),SLATE if zero and a==0 else GRID,.8 if zero and a==0 else .45)
        label(l-5,y(a),t,SLATE,sy,REG,'right')
    line(l,b,l+w,b)
    for a,t in xticks:
        line(x(a),b,x(a),b-2.7)
        label(x(a),b-9,t,SLATE,sy)
    if xtitle:label(l+w/2,b-21,xtitle,NAVY,8.3,BOLD)
    if ytitle:label(l-26,b+h/2,ytitle,NAVY,8.3,BOLD,rot=90)
    return x,y
def tag(x,y,letter,title):
    label(x,y,letter+'.',TEAL,9.3,BOLD,'left')
    label(x+13,y,title,NAVY,9.3,BOLD,'left')
def power(n):
    return '10'+str(n).translate(str.maketrans('-0123456789','⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))
def gaussian():
    fig('gaussian',CW,145)
    x,y=axes((32,28,200,94),(-.15,7.15),(0,1.055),list(enumerate(STEPS)),[(i/4,['0','0.25','0.50','0.75','1'][i]) for i in range(5)],'Euler steps per draw','Variance / target variance')
    s=.06
    ref=[]
    for tau,col,shape,dash in [(1.,BLUE,'o',None),(.1,TEAL,'s',[4,2])]:
        pts=[]
        for i,n in enumerate(STEPS):
            w=tau
            for j in range(n):
                t=j/n
                beta=(t*s**2-(1-t)*tau**2)/((1-t)**2*tau**2+t*t*s*s)
                w*=1+beta/n
            pts.append((i,(w/s)**2));ref.append(dict(source_sd=tau,posterior_sd=s,n=n,fraction=(w/s)**2))
        curve(x,y,pts,col,shape,dash=dash,hollow=(tau==.1))
    line(x(-.15),y(1),x(7.15),y(1),SLATE,.75,[2,2])
    key(10,137,'M1   τ = 1',BLUE)
    key(87,137,'M2   τ = 0.1',TEAL,'s',[4,2],hollow=True)
    key(176,137,'Exact',SLATE,None,[2,2])
    c.save();write('gaussian.csv',ref)

def inversion():
    fig('inversion',PW,167)
    rows=read(DATA/'roundtrip.csv')
    a={(r['method'],int(r['encode']),int(r['decode'])):float(r['mse']) for r in rows if r['job']=='grid_A_128'}
    tag(1,159,'A','Equal steps in both directions')
    tag(259,159,'B','Midpoint accuracy,  −log₁₀(MSE)')
    x,y=axes((37,28,195,102),(-.15,7.15),(-6.5,.15),list(enumerate(STEPS)),[(j,power(j)) for j in [0,-1,-2,-3,-4,-5,-6]],'Steps in each direction','Mean squared error')
    for m,col,shape,dash in [('euler',RED,'s',[4,2]),('midpoint',TEAL,'o',None)]:
        curve(x,y,[(j,math.log10(a[m,n,n])) for j,n in enumerate(STEPS)],col,shape,dash=dash,hollow=(m=='euler'))
    key(48,142,'Euler',RED,'s',[4,2],hollow=True);key(126,142,'Midpoint',TEAL)
    # Each entry is -log10(mean MSE), not the mean of log errors.
    l,b,cw,ch=294,32,19.5,13.95
    def shade(t):
        stops=[(0,(246,248,250)),(.39,(169,217,212)),(.72,(34,130,131)),(1,(15,51,83))]
        for (u,p),(v,q) in zip(stops,stops[1:]):
            if u<=t<=v:
                return '#%02x%02x%02x'%tuple(round(a+(t-u)/(v-u)*(z-a)) for a,z in zip(p,q))
        return '#0F3353'
    for i,e in enumerate(STEPS):
        label(l-5,b+(7.5-i)*ch,e,SLATE,7.7,REG,'right')
        label(l+(i+.5)*cw,b-8,e,SLATE,7.7)
        for j,d in enumerate(STEPS):
            val=math.log10(a['midpoint',e,d])
            xx=l+j*cw;yy=b+(7-i)*ch
            rect(xx,yy,cw-.55,ch-.55,shade(max(0,min(1,-val/6.2))))
            if e==d or (e,d) in [(128,8),(8,128),(64,128),(128,64)]:
                label(xx+cw/2,yy+ch/2,'%.1f'%(-val),WHITE if val<-3.9 else NAVY,7.4,BOLD if e==d else REG)
    label(l+4*cw,b-21,'Decoder steps',NAVY,8.3,BOLD)
    label(l-26,b+4*ch,'Encoder steps',NAVY,8.3,BOLD,rot=90)
    for i in range(140):
        rect(461,b+8*ch*i/140,6,8*ch/140+.15,shade(i/139))
    for j in range(7):
        label(471,b+8*ch*j/6.2,j,SLATE,7.6,REG,'left')
    c.save()

def noise():
    fig('noise',PW,150)
    core=read(DATA/'core.csv');ct=read(DATA/'contrasts.csv')
    sig=[.05,.10,.20,.30,.40]
    ticks=[(s*10,t) for s,t in zip(sig,['.05','.10','.20','.30','.40'])]
    tag(1,143,'A','Output PSNR (dB)')
    tag(169,143,'B','Change in LPIPS (×1000)')
    tag(336,143,'C','Change in DISTS (×1000)')
    x,y=axes((18,28,135,88),(.30,4.20),(13.5,40.5),ticks,[(n,str(n))for n in (15,20,25,30,35,40)],'Noise level σ')
    for m,v,col,shape,dash in [('in','obs',SLATE,'^',[2,2]),('m3','direct',NAVY,'o',None),('m2j','e32_mean1',TEAL,'s',[4,2])]:
        a={float(r['sigma']):float(r['psnr']) for r in core if r['model']==m and r['variant']==v}
        curve(x,y,[(10*sg,a[sg]) for sg in sig],col,shape,w=1.4,dash=dash,r=1.8,hollow=(col!=NAVY))
    for a,t,cl,sh,d in [(10,'Input',SLATE,'^',[2,2]),(57,'M3',NAVY,'o',None),(96,'M2, 32',TEAL,'s',[4,2])]:
        key(a,128,t,cl,sh,d,hollow=(cl!=NAVY))
    for no,left,lim,tck in [('3',187,(-12.15,1.95),[-12,-9,-6,-3,0]),('4',354,(-5.4,18.3),[-5,0,5,10,15])]:
        x,y=axes((left,28,136,88),(.24,4.24),lim,ticks,[(n,fmt(n)) for n in tck],'Noise level σ',zero=True)
        for j,(seed,cl,sh) in enumerate([('2445',BLUE,'o'),('2446',RED,'s'),('2447',PURPLE,'^')]):
            a={float(r['sigma']):r for r in ct if r['no']==no and r['seed']==seed}
            for i,sg in enumerate(sig):
                r=a[sg];xx=x(10*sg+(j-1)*.138)
                lo,hi,mid=[y(1000*float(r[k])) for k in ('lo','hi','delta')]
                line(xx,lo,xx,hi,cl,.88)
                for yy in (lo,hi):line(xx-1.6,yy,xx+1.6,yy,cl,.77)
                marker(xx,mid,cl,sh,1.46,sh=='s')
            if no=='3':
                xx=290+j*55
                marker(xx,128,cl,sh,1.8,sh=='s')
                label(xx+6,128,seed,cl,7.8,BOLD,'left')
    label(204,128,'Training seed',SLATE,8,BOLD,'left')
    c.save()

def spread():
    fig('spread',PW,156)
    rows=read(DATA/'decomposition.csv')
    ns=['1','2','4','8','16','32','64','RK4']
    marks=[(j,k) for j,k in enumerate(ns)]
    e={m:{r['n']:r for r in rows if r['model']==m and r['sigma']=='0.2'} for m in ['m1','m2j']}
    for no,m in enumerate(['m1','m2j']):
        off=no*163
        tag(off+1,148,'AB'[no],['M1, Gaussian start','M2, observation start'][no])
        x,y=axes((off+19,27,135,94),(-.58,7.63),(0,2.18),marks,[(k/2,'%g'%(k/2)) for k in range(5)],'Euler steps or RK4',sy=7.1)
        for i,k in enumerate(ns):
            u,v=[float(e[m][k][name]) for name in ('centre','single')]
            rect(x(i)-5.9,y(0),11.8,y(u)-y(0),NAVY)
            rect(x(i)-5.9,y(u),11.8,y(v)-y(u),AMBER)
        for t in (1,2):line(x(-.57),y(t),x(7.6),y(t),SLATE,.65,[2,2])
    rect(23,130,8,6,NAVY)
    label(35,133,'Error of the model mean',NAVY,8,BOLD,'left')
    rect(169,130,8,6,AMBER)
    label(181,133,'Variance across draws',NAVY,8,BOLD,'left')
    tag(328,148,'C','MSE relative to the RK4 output')
    x,y=axes((355,27,135,94),(-.12,6.12),(-5.65,-2.16),marks[:-1],[(i,power(i)) for i in [-5,-4,-3]],'Euler steps',sy=7.2)
    for m,col,shape,dash in [('m1',BLUE,'o',None),('m2j',TEAL,'s',[4,2])]:
        curve(x,y,[(j,math.log10(float(e[m][k]['solver_mse']))) for j,k in marks[:-1]],col,shape,dash=dash,hollow=(m=='m2j'))
    key(365,133,'M1',BLUE)
    key(430,133,'M2',TEAL,'s',[4,2],hollow=True)
    c.save()

def learning():
    fig('learning',CW,166)
    rows=read(DATA/'field.csv')
    x,y=axes((33,28,199,97),(.048,.118),(25.7,30.85),[(i/100,'%.2f'%(i/100)) for i in range(5,12)],[(i,str(i)) for i in range(26,31)],'Validation velocity loss','PSNR (dB)')
    fit=js(DATA/'summary.json')['field_fit']
    u,v=min(float(q['loss']) for q in rows),max(float(q['loss']) for q in rows)
    line(x(u),y(fit['slope']*u+fit['intercept']),x(v),y(fit['slope']*v+fit['intercept']),SLATE,1,[3,2])
    spec={'s2445':(BLUE,'o','Full data'),'b32_s2445':(RED,'s','Half width'),'d2k_s2445':(TEAL,'^','2,000 images'),'other':(PURPLE,'x','Other seeds'),'ema':(BLACK,'d','EMA')}
    for r in rows:
        k='ema' if r['weight']=='ema' else r['model'] if r['model'] in spec else 'other'
        col,sh,name=spec[k]
        marker(x(float(r['loss'])),y(float(r['psnr'])),col,sh,2.2,sh in ['s','^'])
    for j,(k,(col,sh,name)) in enumerate(spec.items()):
        xx=11+[0,77,153][j%3]; yy=158-14*(j//3)
        marker(xx,yy,col,sh,2.1,sh in ['s','^'])
        label(xx+7,yy,name,NAVY,7.8,REG,'left')
    key(158,144,'Linear fit',SLATE,None,[3,2])
    c.save()

def arrow(x1,y1,x2,y2,col=SLATE,w=.8):
    a=math.atan2(y2-y1,x2-x1)
    line(x1,y1,x2,y2,col,w)
    for d in (-.53,.53):line(x2,y2,x2-3.6*math.cos(a+d),y2-3.6*math.sin(a+d),col,w)
def prototype():
    fig('prototype',PW,133)
    # Native vector schematic. Both heads shown below use the same architecture and separate weights.
    label(3,123,'Inputs',NAVY,9.3,BOLD,'left')
    label(86,123,'Encoder',NAVY,9.3,BOLD,'left')
    label(225,123,'Skip connections',TEAL,8.5,BOLD)
    label(354,123,'Decoder',NAVY,9.3,BOLD,'right')
    label(402,123,'Output',NAVY,9.3,BOLD,'left')
    line(3,115,PW-3,115,GRID,.5)
    rect(4,73,55,33,LIGHT,GRID)
    label(31.5,97,'State u',NAVY,8,BOLD)
    label(31.5,83,'Image y',NAVY,8,BOLD)
    line(5,90,58,90,GRID)
    arrow(59,89.5,84,89.5)
    label(71,99,'3×3',SLATE,7.2)
    cx=[108,145,182,222,262,299,336]
    cy=[90,66,42,18,42,66,90]
    for j in range(3):
        a,b=cx[j]+22,cx[6-j]-22
        yy=cy[j]
        line(a,yy,b-8,yy,TEAL,.9,[3,2])
        arrow(b-8,yy,b,yy,TEAL)
    for i,(u,v,n) in enumerate(zip(cx,cy,[64,128,256,256,256,128,64])):
        rect(u-21,v-10,42,20,NAVY if i==3 else LIGHT if i>3 else '#DDEBF6',None if i==3 else '#B6CCD9')
        label(u,v+3.7,'%d ch'%n,WHITE if i==3 else NAVY,8,BOLD)
        label(u,v-5,'{} × {}'.format(*([128//2**min(i,6-i)]*2)),WHITE if i==3 else SLATE,7.0)
        if i<6:
            v2=cy[i+1]; u2=cx[i+1]
            t=(u+u2)/2
            if i<3:
                arrow(t-6,v-10.5,t+6,v2+10.5)
            else:
                arrow(t-6,v+10.5,t+6,v2-10.5)
    arrow(357,90,398,90)
    label(378,99,'3×3',SLATE,7.4)
    rect(400,73,92,34,'#E5F4F0','#B9D9CF')
    label(446,97,'Velocity  (M1, M2)',TEAL,8.1,BOLD)
    label(446,83,'Residual  (M3)',TEAL,8.1,BOLD)
    line(401,90,491,90,'#B9D9CF')
    label(4,50,'Time t and noise level σ',NAVY,8.4,BOLD,'left')
    label(4,36,'Fourier features → MLP',SLATE,8.1,REG,'left')
    label(4,23,'Added in each residual block',SLATE,8.1,REG,'left')
    label(355,50,'Changes of scale',NAVY,8.4,BOLD,'left')
    label(355,36,'Down   4×4 convolution, stride 2',SLATE,8.1,REG,'left')
    label(355,23,'Up        Nearest neighbour, then join',SLATE,8.1,REG,'left')
    c.save()

if __name__=='__main__':
    gaussian();inversion();noise();spread();learning();prototype()
