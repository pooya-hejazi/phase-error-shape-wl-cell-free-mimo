"""Vector figures calculated from archived measurements and paired deliveries."""
from plots import page,label,line,block,point,rows,INK,BLUE,RED,TEAL,MUTED,GRID,PALE,np
from dispatch10 import capture,SEEDS


def tails():
    c=page("tails10",height=137)
    runs=[capture(i) for i in SEEDS]
    x=lambda a:28+220*np.log10(a/25)/3
    y=lambda p:24+88*(np.log10(p)+5)/5
    for v in (25,100,500,2000,10000):
        line(c,[(x(v),24),(x(v),112)],GRID,.45)
        label(c,x(v),14,f"{v:,}",7,MUTED)
    for i,tag in enumerate(("100%","10%","1%","0.1%","0.01%","0.001%")):
        j=y(10.**-i)
        line(c,[(28,j),(248,j)],GRID,.45)
        label(c,26,j-2.5,tag,6.35,MUTED,"right")
    label(c,28,128,"Fraction exceeding the delay",7.5,INK,"left",True)
    cases=[("Idle",lambda r:r.wake[:,0],BLUE,(),28),("Busy",lambda r:r.wake[:,1],RED,(3,1),77),
           ("Upload",lambda r:r.up,TEAL,(1,1.3),128),("Summary",lambda r:r.summary,INK,(4,2,1,2),189)]
    for tag,fn,col,dash,k in cases:
        a=np.sort(np.concatenate([fn(r) for r in runs])*1000.)
        grid=np.geomspace(25,25000,520)
        frac=1-np.searchsorted(a,grid,side="right")/len(a)
        line(c,[(x(v),y(f)) for v,f in zip(grid,frac) if f>=1.e-5],col,1.1,dash)
        line(c,[(k,120),(k+14,120)],col,1.2,dash)
        label(c,k+17,117,tag,7.2,INK,"left")
    label(c,136,2,"One-way delivery or wake delay (µs)",7.5,INK)
    c.save()


def delivered():
    raw=rows("fresh10.csv")
    def gain(arm):
        values=[float(r["gain"]) for r in raw if r["case"]=="isolated" and r["rule"]==arm]
        assert len(values)==32
        return np.array(values)
    shared,private=gain("shared_reserve"),gain("reserve")
    order=np.argsort(shared)
    c=page("delivered10",height=133)
    x=lambda k:33+215*k/31
    lo=min(shared.min(),private.min(),-.05)
    hi=max(shared.max(),private.max(),.05)
    step=next(i for i in (.025,.05,.1,.2,.25,.5,1,2,4,8) if (hi-lo)/i<5.6)
    bottom=np.floor(lo/step)*step
    top=np.ceil(hi/step)*step
    y=lambda g:24+87*(g-bottom)/(top-bottom)
    for j in np.arange(bottom,top+step/2,step):
        zero=abs(j)<1.e-8
        line(c,[(30,y(j)),(252,y(j))],INK if zero else GRID,.7 if zero else .45)
        label(c,26,y(j)-2.4,"0" if zero else f"{j:.2f}",7,MUTED,"right")
    for k,i in enumerate(order):
        line(c,[(x(k),y(shared[i])),(x(k),y(private[i]))],MUTED,.65)
        point(c,x(k),y(shared[i]),1,1.85)
        point(c,x(k),y(private[i]),0,1.9)
    for k in (0,7,15,23,31):label(c,x(k),13,k+1,7,MUTED)
    label(c,138,2,"Layout ordered by shared-queue gain",7.4,INK)
    label(c,1,124,"Gain over fixed (bit/s/Hz)",7.5,INK,"left",True)
    point(c,39,117,1,1.9)
    label(c,45,114,"Shared queue",7.1,INK,"left")
    point(c,140,117,0,1.9)
    label(c,146,114,"Separate staging",7.1,INK,"left")
    c.save()


if __name__=="__main__":
    tails()
    delivered()
