"""Print-sized vector graphics. Curves are evaluated from the equations, without image assets."""
from pathlib import Path
import os,sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
from math import atan2, cos, sin
from reportlab import __file__ as lib
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor as color
import numpy as np
from episode import rows,save,layout,attenuation

PAPER=Path(__file__).resolve().parents[1]/"paper"
sys.path.insert(0,str(PAPER.parent/"review"))
from astra_monitor import moments
for name,f in (("Body","Vera.ttf"),("Strong","VeraBd.ttf")):
    pdfmetrics.registerFont(TTFont(name,str(Path(lib).parent/"fonts"/f)))

INK="#172C40"
BLUE="#1D55A0"
TEAL="#00705F"
RED="#A2401C"
GRID="#CFD9DF"
MUTED="#4D6171"
PAPER_WHITE="#FFFFFF"
PALE="#EAF2FA"
MINT="#E5F3EE"
PEACH="#FCEEE3"
STYLES=((BLUE,()),(RED,(4,2)),(TEAL,(1,2)),(INK,(5,2,1,2)))


def page(name,width=256,height=139):
    c=Canvas(str(PAPER/(name+".pdf")),pagesize=(width,height),invariant=1,initialFontName="Body")
    c.setTitle(name.replace("_"," ").capitalize())
    c.setLineCap(1)
    c.setLineJoin(1)
    return c


def label(c,x,y,s,size=7.6,ink=INK,align="mid",bold=False):
    c.setFillColor(color(ink))
    font="Strong" if bold else "Body"
    c.setFont(font,size)
    text=str(s)
    w=pdfmetrics.stringWidth(text,font,size)
    a=x-{"mid":w/2,"left":0,"right":w}[align]
    assert a>=-.1 and a+w<=c._pagesize[0]+.1 and y>=.9 and y+size<=c._pagesize[1]+1,(text,a,y,w)
    c.drawString(a,y,text)


def line(c,points,ink=INK,thick=.7,dash=()):
    c.setDash(list(dash))
    c.setLineWidth(thick)
    c.setStrokeColor(color(ink))
    p=c.beginPath()
    p.moveTo(*points[0])
    for xy in points[1:]:
        p.lineTo(*xy)
    c.drawPath(p)
    c.setDash([])


def block(c,x,y,w,h,fill,border=None,r=0):
    c.setFillColor(color(fill))
    c.setLineWidth(.65)
    c.setStrokeColor(color(border or fill))
    c.roundRect(x,y,w,h,r,fill=1,stroke=int(border is not None))


def point(c,x,y,style,size=2):
    ink=STYLES[style][0]
    c.setFillColor(color(PAPER_WHITE))
    c.setLineWidth(1)
    c.setStrokeColor(color(ink))
    if style==1:
        c.rect(x-size,y-size,size*2,size*2,stroke=1,fill=1)
    else:
        c.circle(x,y,size,stroke=1,fill=1)


def arrow(c,x,y,u,v,ink=INK,thick=.85):
    line(c,[(x,y),(u,v)],ink,thick)
    a=atan2(v-y,u-x)
    line(c,[(u-4*cos(a-.48),v-4*sin(a-.48)),(u,v),(u-4*cos(a+.48),v-4*sin(a+.48))],ink,thick)


def legend(c,x,y,s,style,sz=7.3):
    col,dash=STYLES[style]
    line(c,[(x,y+2.6),(x+12,y+2.6)],col,1.45,dash)
    label(c,x+16,y,s,sz,col,"left",True)


def axes(c,xlims,ylims,xt,yt,xlabel,metric,left=31,fmtx=lambda x:f"{x:g}",fmty=lambda x:f"{x:g}"):
    right,low,top=245,28,119
    def X(x):
        return left+(x-xlims[0])/(xlims[1]-xlims[0])*(right-left)
    def Y(y):
        return low+(y-ylims[0])/(ylims[1]-ylims[0])*(top-low)
    label(c,2,128,metric,8,INK,"left",True)
    label(c,(left+right)/2,3,xlabel,8)
    for y in yt:
        line(c,[(left,Y(y)),(right,Y(y))],MUTED if y==0 else GRID,.6 if y==0 else .34)
        label(c,left-4,Y(y)-2.4,fmty(y),7.2,MUTED,"right")
    for x in xt:
        line(c,[(X(x),low-2.5),(X(x),low)],INK,.5)
        label(c,X(x),low-11,fmtx(x),7.2,MUTED)
    line(c,[(left,top),(left,low),(right,low)],INK,.6)
    def curve(xs,ys,j,dots=False):
        pts=[(X(x),Y(y)) for x,y in zip(xs,ys)]
        assert all(left-.1<=x<=right+.1 and low-.1<=y<=top+.1 for x,y in pts),metric
        col,dash=STYLES[j]
        line(c,pts,col,1.45,dash)
        if dots:
            for x,y in pts:
                point(c,x,y,j)
    return X,Y,curve


def theory():
    # Fixed aggregate c1+c2=0.6. S=3-0.6^2/3.
    c=page("pool_loss")
    x=np.linspace(0,.45,181)
    p=.6
    s=3-p*p/3
    base=(p*p/18)/s
    penalty=2*x**2/s
    gain=base+penalty
    np.testing.assert_allclose(gain,((.3+x-p/3)**2+(.3-x-p/3)**2)/s)
    X,Y,plot=axes(c,(0,.45),(0,.155),np.arange(0,.46,.1),np.arange(0,.16,.05),
                  "Half the absolute difference in shape","MSE reduction relative to linear estimation")
    plot(x,gain,0)
    plot(x,base+0*x,1)
    legend(c,39,105,"Individual moments",0)
    legend(c,39,93,"Pooled moments",1)
    a=.36
    line(c,[(X(a),Y(base)),(X(a),Y(base+2*a*a/s))],TEAL,1.1,(1.5,2))
    label(c,X(a)-5,42,"Pooling loss",7.4,TEAL,"right",True)
    c.save()

    c=page("delay_loss")
    x=np.arange(1,7)
    r=.45**x
    den=80/81+.1
    full=(16*r*r/81)**2/den
    other=(4*r/81)**2/den
    X,Y,plot=axes(c,(1,6),(-10,-2),x,[-10,-8,-6,-4,-2],
                  "Prediction delay (blocks)","Gain per target on a logarithmic scale",34,
                  fmty=lambda n:"1e"+str(n))
    plot(x,np.log10(full),0,True)
    plot(x,np.log10(other),1,True)
    legend(c,118,107,"Full, guaranteed",0)
    legend(c,118,95,"Other AP, matched",1)
    label(c,43,38,"Other AP guarantee = 0",7.2,MUTED,"left")
    c.save()

    c=page("memory_risk")
    v=.4
    m2=np.exp(-v)
    cy=1-m2+.1
    z=m2*np.expm1(-v)
    M=np.array([[cy,z],[z,cy]])
    def prediction(rho):
        xy=m2*np.expm1(np.array([1.,-1])*v*rho**4)
        w=np.linalg.solve(M,xy)
        return w,w@xy-xy[0]**2/cy
    slow,gs=prediction(.96)
    x=np.linspace(.1,.96,241)
    def robust(rho):
        fast,gf=prediction(rho)
        q=(fast-slow)@M@(fast-slow)
        lam=.5 if q==0 else np.clip((q+gf-gs)/(2*q),0,1)
        return min(gs-(1-lam)**2*q,gf-lam**2*q),min(gs,gf)
    g,matched=np.array([robust(r) for r in x]).T
    assert (matched>=g-1e-12).all() and g.min()<0<g.max()
    X,Y,plot=axes(c,(.1,.96),(-.044,.012),[.1,.3,.5,.7,.9],[-.04,-.03,-.02,-.01,0,.01],
              "Lag-one correlation of the faster process","Worst MSE reduction against informed linear filters",35)
    plot(x,matched,1)
    plot(x,g,0)
    legend(c,44,74,"Matched in each regime",1)
    legend(c,44,62,"One robust filter",0)
    c.save()

    c=page("lag_gap")
    x=np.linspace(.025,.125,121)
    X,Y,plot=axes(c,(.025,.125),(0,.063),[.025,.05,.075,.1,.125],[0,.02,.04,.06],
                  "Projected diffuse variance","Lag attenuation minus squared mean attenuation",31)
    for k,n in enumerate((.01,.35,2.)):
        a,b=attenuation(x+n,.93*x,order=32)
        assert np.all(b>a*a)
        plot(x,b-a*a,k)
        legend(c,40,106-12*k,f"Noise = {n:g}",k)
    c.save()

    c=page("pool_bias")
    x=np.linspace(0,1,251)
    X,Y,plot=axes(c,(0,1),(-.03,.15),np.arange(0,1.1,.2),[0,.05,.1,.15],
                  "True private lag-one correlation","Population memory bias")
    for k,d in enumerate((.56,.30,.10)):
        def H(t):
            return .6*t-np.log(np.cosh(d*t))
        bias=1-H(1-x)/(2*H(.5))-x
        assert abs(bias[125])<1e-12 and max(bias[125:])<1e-10
        plot(x,bias,k)
        legend(c,138,106-12*k,f"Spread = {d:.2f}",k)
    point(c,X(.5),Y(0),0)
    c.save()

    c=page("pilot_price")
    X,Y,plot=axes(c,(64,480),(-1.3,1.8),[64,160,256,352,448],[-1,0,1],
              "Alarm time (blocks elapsed)","Required gross improvement (%)",28,fmty=lambda v:f"{10**v:g}")
    for i,b in enumerate((80,160,640,2560)):
        t=np.arange(64,481,32)
        t=t[t+b//10<512]
        y=100*b/(190*(512-t-b//10))
        plot(t,np.log10(y),i,True)
    for x,y,n,j in ((144,110,80,0),(192,110,160,1),(144,99,640,2),(192,99,2560,3)):
        legend(c,x,y,str(n),j)
    c.save()


def trace_stats():
    vals=[]
    for scale in np.linspace(.25,2.25,41):
        stats=np.array([moments(layout(s),scale) for s in range(1000,1016)])
        vals.append(dict(scale=scale,mean=stats[:,0].mean(),sd=stats[:,2].mean(),
                         effective=stats[:,3].mean()))
    save("monitor_moments.csv",vals)


def coherent():
    c=page("coherence")
    t=rows("monitor_moments.csv")
    x,m,sd=np.array([[float(r[k]) for k in ("scale","mean","sd")] for r in t]).T
    band=sorted(float(r["peak"]) for r in rows("null.csv"))[94]
    center=np.exp(-.1625/2)
    X,Y,plot=axes(c,(.25,2.25),(.62,1.01),[.5,1,1.5,2],np.arange(.7,1.01,.1),
            "Shared standard deviation multiplier","Mean coherent projection and window variability")
    block(c,X(.25)+.4,Y(center-band),X(2.25)-X(.25)-.5,Y(center+band)-Y(center-band),MINT)
    for level in (center-band,center+band):
        line(c,[(X(.25),Y(level)),(X(2.25),Y(level))],TEAL,.75,(3,1.8))
    plot(x,m,0)
    for xx,mm,ss in zip(x[::4],m[::4],sd[::4]):
        line(c,[(X(xx),Y(mm-ss)),(X(xx),Y(mm+ss))],BLUE,1.1)
        point(c,X(xx),Y(mm),0,1.65)
    label(c,242,108,"Alarm band",7.4,TEAL,"right",True)
    label(c,42,49,"Window length = 32",7.5,MUTED,"left")
    label(c,42,38,"Bars show ±1 SD",7.5,MUTED,"left")
    c.save()


if __name__=="__main__":
    theory()
    trace_stats()
    coherent()
