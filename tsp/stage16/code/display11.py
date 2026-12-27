"""Vector plots for the short-pulse study. Each offset is an actual block index."""
from plots import page,point,line,label,block,legend,rows,INK,MUTED,GRID,BLUE,RED,STYLES,PALE
from oscillator import LOOPS,np


def response():
    t=np.arange(-2,25)
    curves=[]
    for a,q,pi,_ in LOOPS:
        p=pi.copy()
        inc=(a-np.eye(2))[0]
        v=[]
        for n in t:
            power=4 if 0<=n<8 else 1
            r=(inc@p@inc+power*q[0,0])/(inc@pi@inc+q[0,0])
            p=a@p@a.T+power*q
            v.append([p[0,0],r])
            if n==7:
                z=np.linalg.matrix_power(a,8)
                np.testing.assert_allclose(p,4*pi-3*z@pi@z.T)
        curves.append(np.array(v))
    c=page("carry",256,132)
    for j,title in enumerate(["(a) Phase variance","(b) Increment variance"]):
        left=15+129*j
        X=lambda x:left+(x+2)*3.94
        Y=lambda y:42+(y-.8)*21
        label(c,left-9,121,title,7.8,INK,"left",True)
        block(c,X(-.5),42,X(7.5)-X(-.5),71,PALE)
        for v in (1,2,3,4):
            line(c,[(left,Y(v)),(X(24),Y(v))],GRID if v!=1 else MUTED,.45)
            label(c,left-3,Y(v)-2.5,v,6.9,MUTED,"right")
        for v in (0,8,16,24):
            label(c,X(v),32,v,7.1,MUTED)
        for k,r in enumerate(curves):
            line(c,[(X(n),Y(y)) for n,y in zip(t,r[:,j])],STYLES[k][0],1.28,STYLES[k][1])
            for i in [2,9,10,18,26]:
                point(c,X(t[i]),Y(r[i,j]),k,1.35)
    label(c,128,19,"Block offset from the first affected innovation",7.5)
    legend(c,10,5,"Terminal",0)
    legend(c,83,5,"AP",1)
    block(c,137,4,10,8,PALE,GRID)
    label(c,151,5,"Doubled drive",7.3,MUTED,"left",True)
    c.save()



"""Compute vector figures from the design, paired scores and CPU trace."""
from plots import (page,axes,label,point,line,legend,block,INK,BLUE,RED,TEAL,GRID,PALE,MUTED,
                   STYLES,rows,np,save)
from compact7 import CLOUD,DESIGN,ids,CENTERS



def cover():
    c=page("cover7",256,129)
    label(c,3,118,"Worst design distance",8.2,INK,"left",True)
    label(c,186,118,"Map storage",8.2,INK,"left",True)
    data=[]
    for i,n in enumerate((4,8,16,32)):
        d=np.linalg.norm((CLOUD-CENTERS[ids(CLOUD,n)])@DESIGN,axis=1)
        size=80*16*49*n*4/(1024**2)
        data.append(dict(maps=n,MiB=size,radius=d.max(),mean=d.mean()))
        y=99-22*i
        color=TEAL if n==16 else BLUE
        label(c,21,y-2.7,n,8,INK,"right",True)
        block(c,26,y-3,121,6,PALE)
        block(c,26,y-3,121*d.max()/4,6,color)
        label(c,154,y-2.7,f"{d.max():.2f}",7.4,color,"left",True)
        label(c,234,y-2.7,f"{size:.2f} MiB",7.5,color,"right",n==16)
    label(c,123,6,"Number of prototypes shown at left",7.5,MUTED)
    c.save()
    save("cover7.csv",data)



if __name__=="__main__":
    response()
    cover()
