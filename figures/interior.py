"""Build vector figures directly from analytic functions for Fig. 2."""
from pathlib import Path
import numpy as np
from reportlab import __file__ as reportlab_path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from check_theory import gain, tangent_gain

ROOT = Path(__file__).resolve().parent
PAPER = ROOT.parent / "generated"
for face, file in (("Serif", "Vera.ttf"), ("Bold", "VeraBd.ttf")):
    pdfmetrics.registerFont(TTFont(face, str(Path(reportlab_path).parent/"fonts"/file)))

INK, GRID = "#202C37", "#D7E0E5"
BLUE, TEAL, RED = "#14548B", "#007669", "#AD4726"


def canvas(name, size):
    c = Canvas(str(PAPER/name), pagesize=size, invariant=1, initialFontName="Serif")
    c.setTitle(name.stem.replace("_", " ").capitalize())
    c.setLineCap(1)
    return c


def label(c, x, y, s, size=7.6, align="center", color=INK, face="Serif"):
    c.setFillColor(HexColor(color))
    c.setFont(face, size)
    {"center":c.drawCentredString, "left":c.drawString, "right":c.drawRightString}[align](x, y, s)


def line(c, points, color=INK, width=.6, dash=()):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.setDash(list(dash))
    path = c.beginPath()
    for i, (x, y) in enumerate(points):
        (path.lineTo if i else path.moveTo)(x, y)
    c.drawPath(path)
    c.setDash([])


def marker(c, x, y, color, square=False):
    c.setFillColor(HexColor("#ffffff"))
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(1.05)
    if square:
        c.rect(x-1.9, y-1.9, 3.8, 3.8, stroke=1, fill=1)
    else:
        c.circle(x, y, 2.15, stroke=1, fill=1)


def axes(c, rect, xticks, yticks, ylims, xlabel, ylabel):
    x0, y0, w, h = rect
    xlo, xhi = xticks[0][0], xticks[-1][0]
    def xp(x):
        return x0+w*(x-xlo)/(xhi-xlo)
    def yp(y):
        return y0+h*(y-ylims[0])/(ylims[1]-ylims[0])
    for y in yticks:
        line(c, [(x0,yp(y)), (x0+w,yp(y))], GRID if y != 0 else "#8497A2", .47)
        label(c, x0-5, yp(y)-2.4, str(y), align="right")
    for x, text in xticks:
        line(c, [(xp(x),y0), (xp(x),y0-2)])
        label(c, xp(x), y0-11, text)
    line(c, [(x0,y0+h), (x0,y0), (x0+w,y0)])
    label(c, x0+w/2, y0-23, xlabel, 8)
    c.saveState()
    c.translate(x0-24, y0+h/2)
    c.rotate(90)
    label(c, 0, 0, ylabel, 8)
    c.restoreState()
    return xp, yp


def interior():
    c = canvas(Path("interior.pdf"), (252, 157))
    xp, yp = axes(c, (33, 27, 204, 106),
                  [(i/100,f"{i/100:.2f}") for i in range(25,51,5)],
                  [8,12,16,20,24], (7,24), "Magnitude t of the second shape", "MSE reduction (× 10³)")
    t = np.linspace(.25, .5, 401)
    star = (10-np.sqrt(85))/2
    line(c, [(xp(star),yp(7)),(xp(star),yp(1000*gain(.5,star)))], "#83939C", .6, (1,2))
    styles = [(BLUE, (), "Matched", 7), (TEAL, (4,2), "Minimax", 82), (RED, (1,2), "Fitted at 0.25", 158)]
    data = [gain(.5,t),np.full_like(t,gain(.5,star)),tangent_gain(np.array([.5,.25]),np.stack((t*0+.5,t),axis=1))]
    for (col,dash,txt,x), values in zip(styles,data):
        line(c, list(zip(xp(t),yp(values*1000))), col, 1.4, dash)
        line(c, [(x,146),(x+15,146)], col,1.4,dash)
        label(c,x+19,143.5,txt,7.6,"left")
    marker(c,xp(star),yp(gain(.5,star)*1000),TEAL)
    label(c,xp(star)+2,yp(8.7),"0.3902",7.5,"left",TEAL)
    c.save()



if __name__=="__main__": interior()
