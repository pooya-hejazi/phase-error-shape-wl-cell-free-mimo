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
