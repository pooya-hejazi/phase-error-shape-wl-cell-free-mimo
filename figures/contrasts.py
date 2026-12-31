"""Fig. 9. Show the 96 original pairs beside the 16 inferential units."""
from pathlib import Path
import numpy as np
from plots import page,vertical,point,label,line,block,INK,MUTED,TEAL,RED,GRID,BLUE,PALE
import csv,json
DATA=Path(__file__).resolve().parents[1]/'stage18/sealed17/results'
def build():
    with (DATA/'pairs.csv').open() as fp:
        rows=[r for r in csv.DictReader(fp) if not int(r['quiet'])]
    src=json.loads((DATA/'summary.json').read_text())
    p=src['primary']
    bygroup=np.array([[float(r['delta']) for r in rows if int(r['batch'])==i] for i in range(1,17)])
    assert bygroup.shape==(16,6) and bygroup.min()>-6 and bygroup.max()<18
    np.testing.assert_allclose(bygroup.mean(1),p['batch_means'])
    c=page("contrasts18",256,193)
    left,right=32,252
    X=lambda i:left+(i+.5)*(right-left)/16
    Y=lambda v:70+4.4*(v+6)
    label(c,5,184,'(a)',7.7,INK,'left',True)
    legend=[(39,181,'Layout',MUTED,1.22),(95,181,'Batch mean',TEAL,2.4)]
    for x,y,txt,ink,r in legend:
        c.setFillColorRGB(*[int(ink[i:i+2],16)/255 for i in (1,3,5)])
        c.circle(x,y+3,r,fill=1,stroke=0)
        label(c,x+6,y+.5,txt,7.2,INK,'left')
    block(c,169,181,9,6,'#D6E6F7')
    label(c,182,181.5,'97.5% interval',7.2,INK,'left')
    vertical(c,8,122,'A − W (bit/s/Hz)')
    for y in range(-6,19,3):
        label(c,27,Y(y)-2.4,str(y),6.95,MUTED,'right')
        line(c,[(left,Y(y)),(right,Y(y))],MUTED if y==0 else GRID,.67 if y==0 else .38)
    lo,hi=p['interval975']
    block(c,left,Y(lo),right-left,Y(hi)-Y(lo),'#D6E6F7')
    line(c,[(left,Y(p['mean'])),(right,Y(p['mean']))],BLUE,.8,(3,1.7))
    for i,arr in enumerate(bygroup):
        x=X(i)
        for j,y in enumerate(arr):
            c.setFillColorRGB(.32,.40,.48)
            c.circle(x+(j-2.5)*1.95,Y(y),1.08,fill=1,stroke=0)
        c.setFillColorRGB(.0,.38,.32)
        c.setStrokeColorRGB(1.,1.,1.)
        c.setLineWidth(.48)
        c.circle(x,Y(arr.mean()),2.25,fill=1,stroke=1)
        label(c,x,60,i+1,6.65,MUTED)
    label(c,140,49,'Chronological batch (six layouts each)',7.6)
    label(c,5,35,'(b) Contributions to the mean gain (bit/s/Hz)',7.6,INK,'left',True)
    x=5
    for tag,name,col,mid in [('upload','Upload',RED,34),('delivery','Delivery',BLUE,112),('spatial','Spatial update',TEAL,203)]:
        v=src['changed'][tag]
        w=246*v/p['mean']
        block(c,x,21,w,8,col);x+=w
        label(c,mid,7,name+' %.5f'%v,7.15,col,'mid',True)
    assert abs(x-251)<1e-6
    c.save()
if __name__=='__main__':build()

