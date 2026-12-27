"""Two system diagrams with explicit link signs and uplink processing."""
from plots import (page,block,point,line,label,color,arrow,INK,BLUE,RED,TEAL,MINT,
                   PALE,PEACH,PAPER_WHITE,GRID,MUTED)
import numpy as np


def terminal(c,x,y):
    block(c,x-6,y-11,12,22,PAPER_WHITE,BLUE,2.1)
    block(c,x-4.1,y-7,8.2,15,PALE,None,.4)
    line(c,[(x-1.6,y-9),(x+1.6,y-9)],BLUE,.7)
    line(c,[(x-1.5,y+9.4),(x+1.5,y+9.4)],BLUE,.6)
    for r in (3.4,6.1):
        a=np.linspace(0,np.pi/2,20)
        line(c,list(zip(x+7+r*np.cos(a),y+9+r*np.sin(a))),BLUE,.8)


def panel(c,x,y):
    block(c,x-10,y-9,20,18,PAPER_WHITE,TEAL,2)
    for j in (-1,1):
        for k in (-1,1):
            block(c,x+4.4*j-2.7,y+3.9*k-2.6,5.4,5.2,MINT,TEAL,.6)
    line(c,[(x,y-9),(x,y-12)],TEAL,.9)
    line(c,[(x-5,y-12),(x+5,y-12)],TEAL,.9)


def wave(c,x,y,ink):
    t=np.linspace(0,1,39)
    line(c,list(zip(x+14*t,y+2.2*np.sin(t*np.pi*3))),ink,.85)


def signs(c,x,y,positive):
    ink=BLUE if positive else RED
    c.setFillColor(color(PAPER_WHITE))
    c.setStrokeColor(color(ink))
    c.setLineWidth(.9)
    c.circle(x,y,5.1,fill=1,stroke=1)
    line(c,[(x-2.4,y),(x+2.4,y)],ink,1.05)
    if positive:
        line(c,[(x,y-2.4),(x,y+2.4)],ink,1.05)


def link_diagram():
    c=page("phase_links",256,154)
    for x,s in [(26,"Terminals"),(95,"Four links"),(164,"AP arrays"),(227,"Receiver")]:
        label(c,x,143,s,8,INK,"mid",True)
    line(c,[(3,137),(253,137)],GRID,.6)
    for y,id1,id2 in ((113,"k","l"),(49,"j","p")):
        terminal(c,25,y)
        panel(c,164,y)
        wave(c,6,y-19,BLUE)
        label(c,24,y-21.5,"UE "+id1,7.5,BLUE,"left",True)
        wave(c,143,y-19,TEAL)
        label(c,161,y-21.5,"AP "+id2,7.5,TEAL,"left",True)
        line(c,[(39,y),(150,y)],BLUE,1.45)
        signs(c,89,y,True)
        line(c,[(175,y),(193,y),(193,81)],INK,1)
    for y,v in ((113,49),(49,113)):
        line(c,[(39,y),(150,v)],RED,1.1,(4,2))
        signs(c,69,y+(v-y)*30/111,False)
    arrow(c,193,81,204,81)
    block(c,205,61,48,40,PALE,BLUE,3)
    label(c,229,89,"Pilot",8,BLUE,"mid",True)
    label(c,229,79,"history",8,BLUE,"mid",True)
    label(c,229,67,"+ conjugate",7.1)
    arrow(c,229,60,229,48,INK)
    label(c,229,39,"WL filter",7.9,INK,"mid",True)
    line(c,[(3,20),(253,20)],GRID,.6)
    signs(c,10,9,True)
    label(c,20,6,"Use phase",7.5,INK,"left")
    signs(c,82,9,False)
    label(c,92,6,"Reverse phase",7.5,INK,"left")
    wave(c,165,9,TEAL)
    label(c,183,6,"Local oscillator",7.5,INK,"left")
    c.save()


def deployment():
    from episode import layout,serving
    c=page("deployment",510,169)
    seed,k=80000,20
    net=layout(seed)
    rng=np.random.default_rng([8041,seed])
    ap=rng.uniform(0,1000,(100,2))
    ue=rng.uniform(0,1000,(40,2))
    distance=(ue[:,None]-ap[None,:]+500)%1000-500
    r=np.sqrt((distance**2).sum(2)+225)
    np.testing.assert_allclose((100/r)**3.1*10**(rng.normal(0,4,r.shape)/10),net.power)
    panels,_,aps=serving(net)
    partners=net.ue[panels[k,0]]
    assert k in partners and len(np.unique(aps[k]))==4
    label(c,3,157,"(a) One network realization",8.4,INK,"left",True)
    block(c,3,4,144,144,PAPER_WHITE,GRID)
    for i in [1,2,3]:
        v=i*36
        line(c,[(3+v,4),(3+v,148)],GRID,.35,(1.2,2))
        line(c,[(3,4+v),(147,4+v)],GRID,.35,(1.2,2))
    def loc(x):
        return [3,4]+.144*x
    def mark(x,y,j):
        if j==0 or j==2:
            a=1.5 if j==0 else 2.3
            block(c,x-a,y-a,2*a,2*a,MUTED if j==0 else TEAL)
        else:
            c.setFillColor(color([BLUE,BLUE,TEAL,RED,RED][j]))
            c.setStrokeColor(color(PAPER_WHITE))
            c.setLineWidth(.55)
            c.circle(x,y,1.9 if j==1 else 2.7,fill=1,stroke=int(j==1))
            if j==4:
                c.setStrokeColor(color(RED))
                c.setLineWidth(1)
                c.circle(x,y,4.4,fill=0,stroke=1)
    for i in aps[k]:
        line(c,[loc(ue[k]),loc(ap[i])],TEAL,.85)
    for i in range(100):
        mark(*loc(ap[i]),0)
    for i in range(40):
        mark(*loc(ue[i]),1)
    for i in aps[k]:
        mark(*loc(ap[i]),2)
    for i in partners:
        mark(*loc(ue[i]),4 if i==k else 3)
    for i,s in enumerate(("Other AP","Other UE","Serving AP","Co-pilot UE","Target UE")):
        y=137-16*i
        mark(160,y,i)
        label(c,169,y-2.7,s,7.5,INK,"left")
    line(c,[(155,51),(191,51)],INK,1)
    for x in (155,191):
        line(c,[(x,48),(x,54)],INK,.85)
    label(c,155,38,"250 m",7.3,INK,"left")
    label(c,155,20,"100 APs",7.4,MUTED,"left",True)
    label(c,155,9,"40 terminals",7.4,MUTED,"left",True)
    line(c,[(229,3),(229,166)],GRID)
    label(c,240,157,"(b) Uplink processing for the target terminal",8.4,INK,"left",True)
    for x,y,w,h,t,u,fill,ink in (
        (241,109,77,33,"Routine pilots","3 recent blocks",PALE,BLUE),
        (241,52,77,34,"Map selection","Pilot statistics",PEACH,RED),
        (342,109,76,33,"AP pair 1","8 antennas",MINT,TEAL),
        (342,52,76,34,"AP pair 2","8 antennas",MINT,TEAL),
        (441,77,66,41,"Combiner","16 entries",PALE,BLUE)):
        block(c,x,y,w,h,fill,ink,2.4)
        label(c,x+w/2,y+h/2+2,t,7.6,ink,"mid",True)
        label(c,x+w/2,y+h/2-9,u,7.3)
    arrow(c,279,108,279,87)
    for y in [126,69]:
        arrow(c,319,y,341,y)
        line(c,[(419,y),(430,y),(430,98)],INK,.8)
    line(c,[(330,69),(330,126)],INK,.8)
    arrow(c,431,98,440,98)
    arrow(c,474,76,474,47,BLUE)
    label(c,474,35,"Decoded",7.6,BLUE,"mid",True)
    label(c,474,24,"payload",7.6,BLUE,"mid",True)
    label(c,241,30,"The processor uses the pilot history",7.45,MUTED,"left")
    label(c,241,18,"and its conjugate for both AP pairs.",7.45,MUTED,"left")
    c.save()



if __name__=="__main__":
    deployment()
    link_diagram()
