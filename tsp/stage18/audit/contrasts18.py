from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]
src=json.loads((root/'sealed17/results/summary.json').read_text())
for name,file in [('T','times'),('B','timesbd')]:
    pdfmetrics.registerFont(TTFont(name,'C:/Windows/Fonts/'+file+'.ttf'))
ink='#122538'
teal='#00665c'
blue='#21578b'
gold='#a54613'
(root/'paper').mkdir(exist_ok=True)
c=Canvas(str(root/'paper/contrasts18.pdf'),pagesize=(250,148),initialFontName='T',invariant=True)
c.setTitle('Gain over fixed whitening in chronological batches')
def label(x,y,t,col=ink,size=8.5,font='T',align='left'):
    c.setFillColor(HexColor(col));c.setFont(font,size)
    {'left':c.drawString,'right':c.drawRightString,'mid':c.drawCentredString}[align](x,y,str(t))
def line(x,y,z,w,col=ink,d=.5):
    c.setLineWidth(d);c.setStrokeColor(HexColor(col));c.line(x,y,z,w)
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,y,w,h,fill=1,stroke=0)
p=src['primary']
label(2,139,'(a)  Gain over fixed whitening (bit/s/Hz)',font='B',size=9)
base=69
sy=12.4
lo,hi=p['interval975']
rect(16,base+sy*lo,224,sy*(hi-lo),'#ddecf8')
for y in range(6):
    label(12,base+y*sy-3,str(y),align='right')
    line(16,base+sy*y,240,base+sy*y,'#c7d2da',.35)
line(16,base,240,base)
line(16,base,16,base+5*sy)
for i,v in enumerate(p['batch_means']):
    x=23+i*14
    line(x,base,x,base+sy*v,teal,.8)
    c.setFillColor(HexColor(teal));c.circle(x,base+sy*v,2.1,fill=1,stroke=0)
    label(x,59,i+1,align='mid')
c.setDash(3,2)
line(16,base+sy*p['mean'],240,base+sy*p['mean'],blue,1.0)
c.setDash()
label(128,49,'Chronological batch (six layouts each)',align='mid')
label(2,35,'(b)  Contributions to the mean gain (bit/s/Hz)',font='B',size=9)
x=5
for key,name,col,mid in [('upload','Upload',gold,34),('delivery','Delivery',blue,114),('spatial','Spatial update',teal,204)]:
    v=src['changed'][key]
    w=240*v/p['mean']
    rect(x,21,w,8,col);x+=w
    label(mid,8,name+'  %.5f'%v,col,8.35,'B','mid')
assert abs(x-245)<1.e-6
c.showPage();c.save()
