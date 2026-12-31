"""Plot measured paired quantiles and seven registered replay contrasts."""
from plots import page,label,line,point,rows,INK,BLUE,RED,TEAL,MUTED,GRID,np


def concurrent():
    data=rows('endpoints11.csv')
    assert len(data)==48
    c=page("queues11",height=129)
    for i,(tag,scale,ticks,title) in enumerate((
        ("50",lambda v:(v-65)/27,[65,70,75,80,85,90],"(a) Median (µs)"),
        ("99",lambda v:np.log10(v/150)/2,[200,500,2000,5000,10000],"(b) 99th percentile (µs)"))):
        x=lambda j:27+129*i+95*j/47
        y=lambda v:23+90*scale(v)
        label(c,x(0),119,title,7.3,INK,"left",True)
        for t in ticks:
            line(c,[(x(0)-1,y(t)),(x(47)+1,y(t))],GRID,.5)
            label(c,x(0)-3,y(t)-2.4,f"{t:,}",6.7,MUTED,"right")
        for j,r in enumerate(sorted(data,key=lambda a:float(a["idle"+tag]))):
            m,n=[y(float(r[k+tag])) for k in ("idle","busy")]
            line(c,[(x(j),m),(x(j),n)],MUTED,.5)
            point(c,x(j),m,0,1.05)
            point(c,x(j),n,1,1.05)
        for j in (0,15,31,47):label(c,x(j),13,j+1,6.6,MUTED)
    point(c,12,5,0,1.8)
    label(c,17,2,"Pilot only",7.1,BLUE,"left")
    point(c,69,5,1,1.7)
    label(c,74,2,"Both flows",7.1,RED,"left")
    label(c,252,2,"Rank by pilot-only delay",7.1,INK,"right")
    c.save()


def forest():
    data=rows('paired11.csv')
    assert [r['rule'] for r in data]==['fixed','fixed_loaded','run','cpu_only','open','blind','all']
    c=page("gains11",height=144)
    label(c,2,134,"Early stop minus each receiver (bit/s/Hz)",7.5,INK,"left",True)
    tags=['Fixed, alone','Fixed, loaded','No stop','Processor only','Relaxed','Blind','Admit all']
    for i,(r,tag) in enumerate(zip(data,tags)):
        x=lambda v:71+177*(v+.65)/1.20 if not i else 71+177*(v+.13)/.18
        y=114 if i==0 else 85-14*(i-1)
        if i<2:
            for t in ([-.6,-.3,0,.3,.5] if not i else [-.12,-.08,-.04,0,.04]):
                line(c,[(x(t),y+5),(x(t),y-6 if not i else 9)],MUTED if not t else GRID,.65)
                label(c,x(t),122 if not i else 1.4,f"{t:g}",6.6,MUTED)
        label(c,1,y-2.5,tag,7.2,INK,"left")
        a,m,b=[x(float(r[k])) for k in ("low","mean","high")]
        col=INK if not i else BLUE if i==1 else RED
        line(c,[(a,y),(b,y)],col,1.25)
        for w in (a,b):line(c,[(w,y-2),(w,y+2)],col,1)
        point(c,m,y,3 if not i else 0 if i==1 else 1,2.1)
    line(c,[(1,105),(254,105)],GRID,.6)
    label(c,71,95,"Expanded scale below",6.9,MUTED,"left")
    c.save()


if __name__=="__main__":
    concurrent()
    forest()
