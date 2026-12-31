"""Build Fig. 1 (deployment.pdf) using ReportLab vector paths and packaged Vera fonts."""
from math import atan2, cos, pi, sin
from pathlib import Path
import numpy as np
from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
from reportlab import __file__ as lib
FONTS = Path(lib).parent/"fonts"
for alias, ttf in (("TR", "Vera.ttf"), ("TB", "VeraBd.ttf"), ("TI", "VeraIt.ttf")):
    pdfmetrics.registerFont(TTFont(alias, str(FONTS / ttf)))

BLACK = HexColor("#000000")
DARK = HexColor("#1F1F1F")
GRAY_MARKER = HexColor("#666666")
GRID_GRAY = HexColor("#CCCCCC")
DASH_GRAY = HexColor("#555555")
NAVY = HexColor("#004488")
NAVY_DARK = HexColor("#00264D")
STEEL = HexColor("#2B5C8F")
CRIMSON = HexColor("#B8251E")
CRIMSON_DARK = HexColor("#6E130F")
WHITE = HexColor("#FFFFFF")


def draw_tex_star(c, cx, cy, r=1.55, color=BLACK, width=0.45):
    """Draw a crisp TeX \\star (5-ray mathematical asterisk) centered at (cx, cy)."""
    c.saveState()
    c.setStrokeColor(color)
    c.setLineWidth(width)
    c.setLineCap(1)
    for m in range(5):
        ang = pi / 2.0 + m * (2.0 * pi / 5.0)
        p = c.beginPath()
        p.moveTo(cx, cy)
        p.lineTo(cx + r * cos(ang), cy + r * sin(ang))
        c.drawPath(p, stroke=1, fill=0)
    c.restoreState()


def span_advance(item):
    txt, fnt, sz = item[0], item[1], item[2]
    mode = item[4] if len(item) > 4 else ""
    if mode == "STAR":
        return 3.4
    if isinstance(mode, tuple) and mode[0] == "STACK":
        _, sub_t, sub_f, sub_s, sup_t, sup_f, sup_s = mode
        w_base = pdfmetrics.stringWidth(txt, fnt, sz)
        w_sub = pdfmetrics.stringWidth(sub_t, sub_f, sub_s)
        w_sup = 3.4 if sup_t == "\\star" else pdfmetrics.stringWidth(sup_t, sup_f, sup_s)
        return w_base + max(w_sub, w_sup) + 0.3
    return pdfmetrics.stringWidth(txt, fnt, sz)


def rich_width(spans):
    return sum(span_advance(item) for item in spans)


def draw_rich(c, x, y, spans, align="mid", color=BLACK):
    c.saveState()
    c.translate(x,y)
    c.scale(.83,1)
    _rich(c,0,0,spans,align,color)
    c.restoreState()

def _rich(c, x, y, spans, align="mid", color=BLACK):
    """Draw mixed Roman/Italic/hat/stacked-sub-sup spans with exact TeX alignment."""
    w = rich_width(spans)
    cur = x - {"mid": w / 2.0, "left": 0.0, "right": w}[align]
    c.setFillColor(color)
    for item in spans:
        txt, fnt, sz = item[0], item[1], item[2]
        dy = item[3] if len(item) > 3 else 0.0
        mode = item[4] if len(item) > 4 else ""
        if mode == "STAR":
            draw_tex_star(c, cur + 1.7, y + dy + 1.8, r=1.45, color=color, width=0.45)
            cur += 3.4
            continue
        if isinstance(mode, tuple) and mode[0] == "STACK":
            _, sub_t, sub_f, sub_s, sup_t, sup_f, sup_s = mode
            c.setFillColor(color)
            c.setFont(fnt, sz)
            c.drawString(cur, y + dy, txt)
            w_base = pdfmetrics.stringWidth(txt, fnt, sz)
            c.setFont(sub_f, sub_s)
            c.drawString(cur + w_base - 0.15, y + dy - 1.65, sub_t)
            w_sub = pdfmetrics.stringWidth(sub_t, sub_f, sub_s)
            if sup_t == "\\star":
                draw_tex_star(c, cur + w_base + 1.65, y + dy + sz * 0.62, r=1.35, color=color, width=0.44)
                w_sup = 3.4
            else:
                c.setFont(sup_f, sup_s)
                c.drawString(cur + w_base + 0.15, y + dy + 2.75, sup_t)
                w_sup = pdfmetrics.stringWidth(sup_t, sup_f, sup_s)
            cur += w_base + max(w_sub, w_sup) + 0.3
            continue

        c.setFillColor(color)
        c.setFont(fnt, sz)
        c.drawString(cur, y + dy, txt)
        seg_w = pdfmetrics.stringWidth(txt, fnt, sz)
        if mode == "HAT":
            cx = cur + seg_w * 0.50
            hy = y + dy + sz * 0.85
            c.saveState()
            c.setStrokeColor(color)
            c.setLineWidth(0.46)
            c.setLineJoin(1)
            p = c.beginPath()
            p.moveTo(cx - 1.45, hy)
            p.lineTo(cx, hy + 1.15)
            p.lineTo(cx + 1.45, hy)
            c.drawPath(p, stroke=1, fill=0)
            c.restoreState()
        cur += seg_w
    return w


def draw_line(c, pts, color=BLACK, width=0.6, dash=()):
    c.saveState()
    c.setStrokeColor(color)
    c.setLineWidth(width)
    if dash:
        c.setDash(list(dash))
    p = c.beginPath()
    p.moveTo(*pts[0])
    for xy in pts[1:]:
        p.lineTo(*xy)
    c.drawPath(p, stroke=1, fill=0)
    c.restoreState()


def draw_arrow(c, x0, y0, x1, y1, color=BLACK, width=0.6, head_len=3.8, head_half=1.45):
    """Crisp LaTeX/TikZ filled triangular arrowhead."""
    ang = atan2(y1 - y0, x1 - x0)
    bx = x1 - head_len * cos(ang)
    by = y1 - head_len * sin(ang)
    draw_line(c, [(x0, y0), (bx + 0.4 * cos(ang), by + 0.4 * sin(ang))], color=color, width=width)
    c.saveState()
    c.setFillColor(color)
    c.setStrokeColor(color)
    c.setLineWidth(0.2)
    p = c.beginPath()
    p.moveTo(x1, y1)
    p.lineTo(bx - head_half * sin(ang), by + head_half * cos(ang))
    p.lineTo(bx + head_half * sin(ang), by - head_half * cos(ang))
    p.close()
    c.drawPath(p, stroke=0, fill=1)
    c.restoreState()


def draw_poly_arrow(c, pts, color=BLACK, width=0.6, head_len=3.8, head_half=1.45):
    if len(pts) > 2:
        draw_line(c, pts[:-1], color=color, width=width)
    draw_arrow(c, *pts[-2], *pts[-1], color=color, width=width, head_len=head_len, head_half=head_half)


def draw_box(c, x, y, w, h, stroke=BLACK, fill=WHITE, width=0.65, dash=()):
    c.saveState()
    c.setStrokeColor(stroke)
    c.setLineWidth(width)
    if dash:
        c.setDash(list(dash))
    if fill is not None:
        c.setFillColor(fill)
        c.rect(x, y, w, h, stroke=1, fill=1)
    else:
        c.rect(x, y, w, h, stroke=1, fill=0)
    c.restoreState()


def network_realization():
    """Reconstruct exact seed=80000, k=20 layout and serving sets."""
    seed, k = 80000, 20
    rng = np.random.default_rng([8041, seed])
    ap = rng.uniform(0.0, 1000.0, (100, 2))
    ue = rng.uniform(0.0, 1000.0, (40, 2))
    distance = (ue[:, None] - ap[None, :] + 500.0) % 1000.0 - 500.0
    r = np.sqrt((distance ** 2).sum(2) + 225.0)
    power = (100.0 / r) ** 3.1 * 10.0 ** (rng.normal(0.0, 4.0, r.shape) / 10.0)

    ap_diff = (ap[:, None] - ap[None, :] + 500.0) % 1000.0 - 500.0
    ap_dist2 = (ap_diff ** 2).sum(2)
    free = np.ones(100, dtype=bool)
    pairs = []
    for i in range(100):
        if not free[i]:
            continue
        free[i] = False
        d2 = np.where(free, ap_dist2[i], np.inf)
        j = int(np.argmin(d2))
        free[j] = False
        pairs.append((i, j))
    pairs = np.array(pairs, dtype=int)
    assert pairs.shape == (50, 2)

    _ = rng.uniform(0.0, 2.0 * np.pi, (40, 100))
    perm = rng.permutation(40).reshape(10, 4)

    sealed_code = ROOT / "stage18/sealed17/code"
    if sealed_code.is_dir():
        import sys
        prev_bytecode = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            if str(sealed_code) not in sys.path:
                sys.path.insert(0, str(sealed_code))
            from episode import layout as ref_layout, serving as ref_serving
        finally:
            sys.dont_write_bytecode = prev_bytecode
        net = ref_layout(seed)
        panels, _, aps_all = ref_serving(net)
        partners = net.ue[panels[k, 0]]
        serving_aps = aps_all[k]
    else:
        pair_power = power[k, pairs].sum(1)
        best = np.argsort(-pair_power)[:2]
        serving_aps = pairs[best].ravel()
        pilot_row = int(np.where(perm == k)[0][0])
        partners = perm[pilot_row]

    assert k in partners and len(np.unique(serving_aps)) == 4
    return ap, ue, k, serving_aps, partners


def draw_marker(c, x, y, kind):
    c.saveState()
    if kind == 0:  # Other AP: crisp open square
        s = 1.35
        c.setFillColor(WHITE)
        c.setStrokeColor(GRAY_MARKER)
        c.setLineWidth(0.55)
        c.rect(x - s, y - s, 2 * s, 2 * s, stroke=1, fill=1)
    elif kind == 1:  # Other UE: crisp open circle
        c.setFillColor(WHITE)
        c.setStrokeColor(STEEL)
        c.setLineWidth(0.55)
        c.circle(x, y, 1.45, stroke=1, fill=1)
    elif kind == 2:  # Serving AP: filled navy square
        s = 2.05
        c.setFillColor(NAVY)
        c.setStrokeColor(NAVY_DARK)
        c.setLineWidth(0.55)
        c.rect(x - s, y - s, 2 * s, 2 * s, stroke=1, fill=1)
    elif kind == 3:  # Co-pilot UE: filled crimson circle
        c.setFillColor(CRIMSON)
        c.setStrokeColor(CRIMSON_DARK)
        c.setLineWidth(0.55)
        c.circle(x, y, 2.05, stroke=1, fill=1)
    elif kind == 4:  # Target UE: filled crimson circle + delicate outer ring
        c.setFillColor(CRIMSON)
        c.setStrokeColor(CRIMSON_DARK)
        c.setLineWidth(0.5)
        c.circle(x, y, 1.9, stroke=1, fill=1)
        c.setStrokeColor(CRIMSON)
        c.setLineWidth(0.7)
        c.circle(x, y, 3.45, stroke=1, fill=0)
    c.restoreState()


def build():
    ap, ue, k, serving_aps, partners = network_realization()
    dest = ROOT / "generated/deployment.pdf"
    dest.parent.mkdir(exist_ok=True, parents=True)

    c = Canvas(str(dest), pagesize=(506, 165), initialFontName="TR", invariant=1)
    c.setTitle("Cell-free uplink realization and block-t processing")
    c.setLineCap(0)
    c.setLineJoin(0)

    # =========================================================================
    # PANEL (a): 1-km Torus Realization (MATLAB / PGFPlots IEEE style)
    # =========================================================================
    bx, by, bs = 8.0, 22.0, 134.0       # Outer axis frame: x in [8, 142], y in [22, 156]
    pad = 5.0                           # Inner coordinate margin: 124 x 124 pt -> 250 m = 31.0 pt
    inner = bs - 2.0 * pad              # 124.0 pt
    scale = inner / 1000.0              # 0.124 pt/m

    def to_xy(pt):
        return bx + pad + scale * float(pt[0]), by + pad + scale * float(pt[1])

    draw_box(c, bx, by, bs, bs, stroke=BLACK, fill=WHITE, width=0.6)

    tick_len = 2.4
    for i in range(5):
        gx = bx + pad + i * (inner / 4.0)
        gy = by + pad + i * (inner / 4.0)
        if 0 < i < 4:
            draw_line(c, [(gx, by), (gx, by + bs)], color=GRID_GRAY, width=0.35, dash=(1.0, 1.8))
            draw_line(c, [(bx, gy), (bx + bs, gy)], color=GRID_GRAY, width=0.35, dash=(1.0, 1.8))
        draw_line(c, [(gx, by), (gx, by + tick_len)], color=BLACK, width=0.5)
        draw_line(c, [(gx, by + bs - tick_len), (gx, by + bs)], color=BLACK, width=0.5)
        draw_line(c, [(bx, gy), (bx + tick_len, gy)], color=BLACK, width=0.5)
        draw_line(c, [(bx + bs - tick_len, gy), (bx + bs, gy)], color=BLACK, width=0.5)

    # Opposite sides of the simulated square are identified.
    for u,v,dx,dy in [(bx,by+bs/2,-1,0),(bx+bs,by+bs/2,1,0),
                      (bx+bs/2,by,0,-1),(bx+bs/2,by+bs,0,1)]:
        draw_arrow(c,u,v,u+6*dx,v+6*dy,color=NAVY,width=.8,head_len=2.8,head_half=1.5)
    tx, ty = to_xy(ue[k])
    for idx in serving_aps:
        ax, ay = to_xy(ap[idx])
        draw_line(c, [(tx, ty), (ax, ay)], color=NAVY, width=0.75)

    serving_set = set(map(int, serving_aps))
    partner_set = set(map(int, partners))
    for i in range(100):
        if i not in serving_set:
            draw_marker(c, *to_xy(ap[i]), 0)
    for i in range(40):
        if i not in partner_set:
            draw_marker(c, *to_xy(ue[i]), 1)
    for i in serving_aps:
        draw_marker(c, *to_xy(ap[i]), 2)
    for i in partners:
        if i != k:
            draw_marker(c, *to_xy(ue[i]), 3)
    draw_marker(c, tx, ty, 4)

    # Framed Legend Box (top aligned flush with y = 156.0 of plot box)
    lx, ly, lw, lh = 148.0, 72.0, 72.0, 84.0
    cx_leg = lx + lw / 2.0  # 184.0 pt exact horizontal centerline
    draw_box(c, lx, ly, lw, lh, stroke=BLACK, fill=WHITE, width=0.5)
    legend_items = (
        (0, "Other AP"),
        (1, "Other UE"),
        (2, "Serving AP"),
        (3, "Co-pilot UE"),
        (4, "Target UE"),
    )
    for idx, (mk, text) in enumerate(legend_items):
        ym = ly + lh - 10.5 - idx * 15.6
        draw_marker(c, lx + 9.5, ym, mk)
        draw_rich(c, lx + 17.5, ym - 2.5, [(text, "TR", 7.6)], align="left", color=BLACK)

    # Scale Section below Legend Box (ALL elements strictly centered on cx_leg = 184.0 pt)
    bar_w = inner / 4.0  # 31.0 pt = exact 250 m physical scale
    bar_y = 56.5
    x_l, x_r = cx_leg - bar_w / 2.0, cx_leg + bar_w / 2.0
    draw_line(c, [(x_l, bar_y), (x_r, bar_y)], color=BLACK, width=0.75)
    draw_line(c, [(x_l, bar_y - 2.6), (x_l, bar_y + 2.6)], color=BLACK, width=0.65)
    draw_line(c, [(x_r, bar_y - 2.6), (x_r, bar_y + 2.6)], color=BLACK, width=0.65)
    draw_rich(c, cx_leg, 45.0, [("250 m", "TR", 7.6)], align="mid", color=BLACK)
    draw_rich(c, cx_leg, 33.5, [("L", "TI", 7.5), (" = 100 APs", "TR", 7.5)], align="mid", color=DARK)
    draw_rich(c, cx_leg, 23.0, [("K", "TI", 7.5), (" = 40 UEs", "TR", 7.5)], align="mid", color=DARK)

    cx_a = (bx + lx + lw) / 2.0
    draw_rich(c, cx_a, 5.5, [("(a) Opposite edges wrap around", "TR", 8.2)], align="mid", color=BLACK)

    # =========================================================================
    # PANEL (b): Causal Block-t Signal-Processing Schematic (TikZ IEEE style)
    # =========================================================================
    y_fg = 123.0   # Foreground centerline
    y_bg = 43.0    # Background idle-gap centerline
    bh = 28.0      # Processing block height
    x_b1, w_b1 = 291.0, 66.0   # Col 1 blocks: [291, 357]
    x_b2, w_b2 = 395.0, 68.0   # Col 2 blocks: [395, 463] (38 pt inter-block arrow gap!)

    draw_rich(
        c, x_b1, 143.5,
        [("Foreground path for block ", "TR", 7.5), ("t", "TI", 7.5),
         (" (deadline ", "TR", 7.5),
         ("T", "TI", 7.5, 0.0, ("STACK", "t", "TI", 5.3, "\\star", "TR", 5.5)),
         (")", "TR", 7.5)],
        align="left", color=BLACK,
    )

    # Input pilot history & branching junction dot
    draw_rich(c, 254.5, y_fg + 3.5, [("Reused pilots", "TR", 7.5)], align="mid", color=BLACK)
    draw_rich(
        c, 254.5, y_fg - 6.0,
        [("t", "TI", 7.4), ("\u22123 to ", "TR", 7.4), ("t", "TI", 7.4), ("\u22121", "TR", 7.4)],
        align="mid", color=DARK,
    )
    x_split = 280.0
    draw_arrow(c, 273.0, y_fg, x_b1, y_fg, color=BLACK, width=0.6)
    c.setFillColor(BLACK)
    c.circle(x_split, y_fg, 1.45, stroke=0, fill=1)

    # Block 1: 1-Step WL Predictor (d = 1)
    draw_box(c, x_b1, y_fg - bh / 2.0, w_b1, bh, stroke=BLACK, fill=WHITE, width=0.65)
    draw_rich(c, x_b1 + w_b1 / 2.0, y_fg + 3.0, [("1-Step WL", "TR", 7.6)], align="mid")
    draw_rich(
        c, x_b1 + w_b1 / 2.0, y_fg - 6.8,
        [("Predictor (", "TR", 7.2), ("d", "TI", 7.2), (" = 1)", "TR", 7.2)],
        align="mid", color=DARK,
    )

    # Arrow Block 1 -> Block 2 with \hat{h}_{k,t|t-1}
    draw_arrow(c, x_b1 + w_b1, y_fg, x_b2, y_fg, color=BLACK, width=0.6)
    draw_rich(
        c, (x_b1 + w_b1 + x_b2) / 2.0, y_fg + 5.2,
        [("h", "TI", 7.6, 0.0, "HAT"), ("k,t", "TI", 5.2, -1.65),
         ("|", "TR", 5.2, -1.65), ("t", "TI", 5.2, -1.65), ("\u22121", "TR", 5.2, -1.65)],
        align="mid",
    )

    # Block 2: Spatial Whitening & Decoder
    draw_box(c, x_b2, y_fg - bh / 2.0, w_b2, bh, stroke=BLACK, fill=WHITE, width=0.65)
    draw_rich(c, x_b2 + w_b2 / 2.0, y_fg + 3.0, [("Spatial Whitening", "TR", 7.6)], align="mid")
    draw_rich(
        c, x_b2 + w_b2 / 2.0, y_fg - 6.8,
        [("r", "TI", 7.2), (" = \u03a9", "TR", 7.2), ("k,t", "TI", 5.2, -1.55),
         (" ", "TR", 5.2), ("h", "TI", 7.2, 0.0, "HAT"), (", (41)", "TR", 7.2)],
        align="mid", color=DARK,
    )

    # Output arrow from Block 2: (v_k, b, q) single return
    x_out = 500.0
    draw_arrow(c, x_b2 + w_b2, y_fg, x_out, y_fg, color=BLACK, width=0.6)
    cx_out = (x_b2 + w_b2 + x_out) / 2.0
    draw_rich(
        c, cx_out, y_fg + 5.0,
        [("(", "TR", 7.4), ("v", "TI", 7.4), ("k", "TI", 5.2, -1.55),
         (", ", "TR", 7.4), ("b", "TI", 7.4), (", ", "TR", 7.4), ("q", "TI", 7.4), (")", "TR", 7.4)],
        align="mid",
    )
    draw_rich(c, cx_out, y_fg - 9.2, [("1 return", "TR", 7.1)], align="mid", color=DARK)

    # Dashed Idle-Gap Timing Envelope around Background Preparation
    draw_box(c, 285.0, 22.0, 215.0, 57.0, stroke=DASH_GRAY, fill=None, width=0.45, dash=(2.6, 2.0))
    draw_rich(
        c, 291.0, 68.6,
        [("Post-foreground idle gap for ", "TR", 7.2), ("t", "TI", 7.2),
         (" + 1 (cutoff ", "TR", 7.2),
         ("T", "TI", 7.2, 0.0, ("STACK", "t", "TI", 5.1, "\\star", "TR", 5.2)),
         (" \u2212 5 \u00b5s)", "TR", 7.2)],
        align="left", color=DARK,
    )

    # Branch wire down from (x_split, y_fg) to Block 3
    draw_poly_arrow(c, [(x_split, y_fg), (x_split, y_bg), (x_b1, y_bg)], color=BLACK, width=0.6)

    # Block 3: 2-Step Shared-AP WL Predictor (d = 2)
    draw_box(c, x_b1, y_bg - bh / 2.0, w_b1, bh, stroke=BLACK, fill=WHITE, width=0.65)
    draw_rich(c, x_b1 + w_b1 / 2.0, y_bg + 3.0, [("2-Step WL", "TR", 7.6)], align="mid")
    draw_rich(
        c, x_b1 + w_b1 / 2.0, y_bg - 6.8,
        [("Interferer (", "TR", 7.2), ("d", "TI", 7.2), (" = 2)", "TR", 7.2)],
        align="mid", color=DARK,
    )

    # Arrow Block 3 -> Block 4 with z_{k,t+1|t-1}
    draw_arrow(c, x_b1 + w_b1, y_bg, x_b2, y_bg, color=BLACK, width=0.6)
    draw_rich(
        c, (x_b1 + w_b1 + x_b2) / 2.0, y_bg + 5.2,
        [("z", "TI", 7.6), ("k,t", "TI", 5.2, -1.65), ("+1|", "TR", 5.2, -1.65),
         ("t", "TI", 5.2, -1.65), ("\u22121", "TR", 5.2, -1.65)],
        align="mid",
    )

    # Block 4: Rank-One Update (Eq. 40)
    draw_box(c, x_b2, y_bg - bh / 2.0, w_b2, bh, stroke=BLACK, fill=WHITE, width=0.65)
    draw_rich(c, x_b2 + w_b2 / 2.0, y_bg + 3.0, [("Rank-One Update", "TR", 7.6)], align="mid")
    draw_rich(
        c, x_b2 + w_b2 / 2.0, y_bg - 6.8,
        [("\u03a9", "TR", 7.2), ("k,t", "TI", 5.2, -1.55), ("+1", "TR", 5.2, -1.55),
         (" via (40)", "TR", 7.2)],
        align="mid", color=DARK,
    )

    # Pipelined 1-block delay z^{-1} & fallback handoff into bottom of Block 2
    x_buf = 483.5
    y_dz = 53.0
    dw, dh = 19.0, 14.5
    draw_line(c, [(x_b2 + w_b2, y_bg), (x_buf, y_bg), (x_buf, y_dz)], color=BLACK, width=0.6)
    draw_box(c, x_buf - dw / 2.0, y_dz, dw, dh, stroke=BLACK, fill=WHITE, width=0.6)
    draw_rich(
        c, x_buf, y_dz + 4.0,
        [("z", "TI", 7.6), ("\u22121", "TR", 5.3, 2.5)],
        align="mid",
    )
    y_hand = 92.5
    x_in2 = x_b2 + w_b2 / 2.0  # 429.0
    draw_poly_arrow(
        c, [(x_buf, y_dz + dh), (x_buf, y_hand), (x_in2, y_hand), (x_in2, y_fg - bh / 2.0)],
        color=BLACK, width=0.6,
    )
    draw_rich(
        c, x_in2 - 4.5, y_hand - 2.3,
        [("\u03a9", "TR", 7.2), ("k,t", "TI", 5.2, -1.55),
         (" (fallback ", "TR", 7.1),
         ("V", "TI", 7.2, 0.0, ("STACK", "k", "TI", 5.1, "\u22121", "TR", 5.1)),
         (" if expired)", "TR", 7.1)],
        align="right", color=DARK,
    )

    cx_b = (254.5 + x_out) / 2.0
    draw_rich(
        c, cx_b, 5.5,
        [("(b) Receiver processing in block ", "TR", 8.2), ("t", "TI", 8.2),
         (" for terminal ", "TR", 8.2), ("k", "TI", 8.2)],
        align="mid", color=BLACK,
    )

    c.showPage()
    c.save()

    check = PdfReader(dest).pages[0]
    txt = check.extract_text()
    assert "Map selection" not in txt and "Rank-One" in txt and "250 m" in txt
    for ref in check["/Resources"]["/Font"].values():
        assert "/FontFile2" in ref.get_object()["/FontDescriptor"]


if __name__ == "__main__":
    build()
