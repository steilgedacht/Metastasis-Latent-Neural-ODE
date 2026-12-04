import math, random
import numpy as np
from shapely.geometry import Polygon, Point, box

random.seed(7); np.random.seed(7)

W, H = 868, 252
PX, PY, PW, PH = 236, 8, 344, 180
cx, cy = PX + PW / 2, PY + PH / 2 + 2

th = np.linspace(0, 2 * np.pi, 240, endpoint=False)
R = 50
r = R * (1 + 0.08 * np.sin(3 * th + 0.4) + 0.05 * np.cos(5 * th + 1.1)
         + 0.03 * np.sin(7 * th + 2.0) + 0.02 * np.cos(11 * th))
lesion = Polygon(np.c_[cx + r * 1.08 * np.cos(th), cy + r * 0.9 * np.sin(th)]).buffer(3).buffer(-3)
dil = lesion.buffer(15, join_style=1)
domain = box(PX + 6, PY + 6, PX + PW - 6, PY + PH - 6)
background = domain.difference(dil.buffer(4))
lesion_in = lesion.buffer(-4)
margin_in = dil.buffer(-4).difference(lesion.buffer(4))

def sample(region, n, dmin):
    minx, miny, maxx, maxy = region.bounds
    pts, tries = [], 0
    while len(pts) < n and tries < 200000:
        tries += 1
        p = (random.uniform(minx, maxx), random.uniform(miny, maxy))
        if not region.contains(Point(p)):
            continue
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 >= dmin ** 2 for q in pts):
            pts.append(p)
    return pts

G = 8.0
INS = box(PX + PW - 112, PY + 6, PX + PW - 6, PY + 80)
from shapely.ops import unary_union
nx, ny = int(PW // G), int(PH // G)
GX0 = PX + (PW - nx * G) / 2; GY0 = PY + (PH - ny * G) / 2
cen = lambda i, j: (GX0 + (i + .5) * G, GY0 + (j + .5) * G)
L = np.zeros((nx, ny), bool)
for i in range(nx):
    for j in range(ny):
        L[i, j] = lesion.contains(Point(cen(i, j)))
D = L.copy()
for _ in range(3):
    P = np.pad(D, 1)
    D = np.zeros_like(D)
    for di, dj in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            D |= P[1 + di:1 + di + nx, 1 + dj:1 + dj + ny]
cellbox = lambda i, j: box(GX0 + i * G, GY0 + j * G, GX0 + (i + 1) * G, GY0 + (j + 1) * G)
lesion = unary_union([cellbox(i, j) for i, j in zip(*np.nonzero(L))])
dil = unary_union([cellbox(i, j) for i, j in zip(*np.nonzero(D))])
cells = {"les": [], "mar": [], "bg": []}
for i in range(nx):
    for j in range(ny):
        c = Point(cen(i, j))
        k = "les" if L[i, j] else "mar" if D[i, j] else "bg"
        if k == "bg" and (i in (0, nx - 1) or j in (0, ny - 1)): continue
        cells[k].append(c)
def pick(lst, n):
    lst = random.sample(lst, min(n, len(lst)))
    J = 0.22 * G
    return [(p.x + random.uniform(-J, J), p.y + random.uniform(-J, J)) for p in lst]
P_les = pick(cells["les"], int(len(cells["les"]) * 0.95))
P_mar = pick(cells["mar"], int(len(cells["mar"]) * 0.65))
P_bg = pick(cells["bg"], 18)

def path(poly):
    def ring(c):
        return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in c.coords) + " Z"
    return ring(poly.exterior) + "".join(ring(i) for i in poly.interiors)


C = dict(les="#C4557A", lesf="#F8D9E3", lesb="#B5627F",
         mar="#D48B35", marf="#FCE5C2", marb="#C99459",
         bg="#8A8A8A", bgf="#F2F2F2", bgb="#9E9E9E",
         blue="#DCEAF8", blueb="#6E8FB8",
         ink="#1E1E1E", sub="#4A4A4A", grid="#B8B8B8")

def ball(x, y, c, pos, r=3.1, s=1.7, w=0.9):
    g = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{c}" stroke="#FFFFFF" stroke-width="0.5"/>'
    d = f"M{x-s:.1f},{y:.1f}H{x+s:.1f}" + (f"M{x:.1f},{y-s:.1f}V{y+s:.1f}" if pos else "")
    return g + f'<path d="{d}" stroke="#FFFFFF" stroke-width="{w}" stroke-linecap="round"/>'

SUB = lambda t: f'<tspan baseline-shift="sub" font-size="70%">{t}</tspan>'
FONT = "Roboto, 'Helvetica Neue', Helvetica, Arial, sans-serif"

o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">',
     f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>']

# overview
from shapely import affinity
OX, OY, OW, OH = 8, PY, 180, PH
o.append(f'<rect x="{OX}" y="{OY}" width="{OW}" height="{OH}" rx="6" fill="#FFFFFF" stroke="#3A3A3A" stroke-width="1"/>')
def crom(P, closed=True, n=24):
    P = np.array(P, float); m = len(P); out = []
    rng = range(m) if closed else range(m - 1)
    for i in rng:
        p0, p1, p2, p3 = P[(i-1) % m], P[i], P[(i+1) % m], P[(i+2) % m]
        if not closed:
            p0 = P[max(i-1, 0)]; p3 = P[min(i+2, m-1)]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t*t, t*t*t
            out.append(0.5*((2*p1) + (-p0+p2)*t + (2*p0-5*p1+4*p2-p3)*t2 + (-p0+3*p1-3*p2+p3)*t3))
    if not closed: out.append(P[-1])
    return np.array(out)
bcx, bcy, BA, BB = OX + OW / 2 - 2, OY + OH / 2, 78, 66
tb = np.linspace(-np.pi, np.pi, 720, endpoint=False)
def notch(t, c, w, d):
    dt = np.angle(np.exp(1j * (t - c)))
    return d * np.exp(-(dt / w) ** 2)
rr = 1 - notch(tb, 0, 0.06, 0.06) - notch(tb, np.pi, 0.06, 0.05) + 0.006 * np.sin(46 * tb)
bxs = bcx + BA * rr * np.cos(tb)
bys = bcy + BB * rr * np.sin(tb) * (1 - 0.09 * np.cos(tb))
brain = Polygon(np.c_[bxs, bys])
rr0 = 1 - notch(tb, 0, 0.09, 0.03) - notch(tb, np.pi, 0.09, 0.025)
skull = Polygon(np.c_[bcx + (BA + 6) * rr0 * np.cos(tb), bcy + (BB + 6) * rr0 * np.sin(tb) * (1 - 0.09 * np.cos(tb))])
U = lambda u, v: (bcx + BA * u, bcy + BB * v * (1 - 0.09 * u))
o.append('<g opacity="0.2">')
o.append(f'<path d="{path(skull)}" fill="#FFFFFF" stroke="#7A7A7A" stroke-width="2.2"/>')
o.append(f'<path d="{path(brain)}" fill="#DADADA" stroke="#7A7A7A" stroke-width="1"/>')
def line(P, w=0.8, col=None, op=1, n=12):
    A = crom([U(*p) for p in P], closed=False, n=n)
    return (f'<path d="M' + " L".join(f"{x:.1f},{y:.1f}" for x, y in A) +
            f'" fill="none" stroke="{col or "#7A7A7A"}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round" opacity="{op}"/>')
o.append(line([(0.95, 0), (0.6, 0.0), (0.32, 0.0)], 0.9))
o.append(line([(-0.96, 0), (-0.7, 0.0), (-0.46, 0.0)], 0.9))
for sg in (-1, 1):
    o.append(line([(0.30, sg*0.05), (0.16, sg*0.10), (-0.05, sg*0.11), (-0.25, sg*0.16), (-0.37, sg*0.23), (-0.50, sg*0.17)], 2.4, "#6E6E6E", 1))
    o.append(line([(0.12, sg*0.97), (0.06, sg*0.75), (0.10, sg*0.58), (-0.04, sg*0.52), (-0.18, sg*0.60)], 0.9))
    for (t0, dv) in [(0.75, 0.12), (0.55, -0.1), (0.35, 0.1), (-0.25, -0.1), (-0.45, 0.12), (-0.65, -0.1), (-0.82, 0.1)]:
        th0 = np.arccos(t0) if True else 0
        u0, v0 = t0, sg * np.sqrt(max(0, 1 - t0 ** 2)) * 0.98
        o.append(line([(u0, v0), (u0 * 0.88 + dv * 0.2, v0 * 0.82), (u0 * 0.78 - dv * 0.1, v0 * 0.66)], 0.7))
    for (u0, v0) in [(0.62, 0.22), (-0.62, 0.25), (0.45, 0.32)]:
        o.append(line([(u0, sg * v0), (u0 * 0.9, sg * (v0 + 0.1)), (u0 * 0.85, sg * (v0 + 0.05))], 0.7, None, 1))
o.append('</g>')
bc = U(0.38, -0.42)
k = 0.075
zw, zh = PW * k, PH * k
zx, zy = bc[0] - PW * 0.075 / 2, bc[1] - PH * 0.075 / 2
tf = lambda g: affinity.affine_transform(g, [k, 0, 0, k, zx - PX * k, zy - PY * k])
o.append(f'<path d="{path(tf(dil))}" fill="{C["marf"]}" stroke="{C["marb"]}" stroke-width="0.5"/>')
o.append(f'<path d="{path(tf(lesion))}" fill="{C["les"]}" stroke="{C["lesb"]}" stroke-width="0.4"/>')
random.seed(3)
pts = []
while len(pts) < 34:
    p = (random.uniform(OX + 7, OX + OW - 7), random.uniform(OY + 7, OY + OH - 7))
    if not box(zx - 6, zy - 6, zx + zw + 6, zy + zh + 6).contains(Point(p)) \
       and all((p[0]-q[0])**2 + (p[1]-q[1])**2 > 400 for q in pts):
        pts.append(p)
for x, y in pts: o.append(ball(x, y, C["bg"], False, 2.6, 1.4, 0.8))
o.append(f'<rect x="{zx:.1f}" y="{zy:.1f}" width="{zw:.1f}" height="{zh:.1f}" fill="none" stroke="#3A3A3A" stroke-width="0.9"/>')
for (ax, ay), (bx, by) in [((zx + zw, zy), (PX, PY)), ((zx + zw, zy + zh), (PX, PY + PH))]:
    o.append(f'<path d="M{ax:.1f},{ay:.1f}L{bx:.1f},{by:.1f}" stroke="#7A7A7A" stroke-width="0.7" stroke-dasharray="3 2.5"/>')
o.append(f'<text x="{OX+9}" y="{OY+OH-9}" font-size="12" font-style="italic" fill="{C["sub"]}">Ω</text>')

# slice
o.append(f'<defs><clipPath id="clip"><rect x="{PX}" y="{PY}" width="{PW}" height="{PH}" rx="6"/></clipPath></defs>')
o.append(f'<rect x="{PX}" y="{PY}" width="{PW}" height="{PH}" rx="6" fill="#FFFFFF"/>')
gl = []
for i in range(nx + 1):
    x = GX0 + i * G; gl.append(f"M{x:.1f},{GY0:.1f}V{GY0+ny*G:.1f}")
for j in range(ny + 1):
    y = GY0 + j * G; gl.append(f"M{GX0:.1f},{y:.1f}H{GX0+nx*G:.1f}")
o.append(f'<g clip-path="url(#clip)"><path d="{" ".join(gl)}" stroke="{C["grid"]}" stroke-width="0.25" opacity="0.6" fill="none"/></g>')
o.append(f'<path d="{path(dil)}" fill="{C["marf"]}" stroke="{C["marb"]}" stroke-width="0.9" stroke-dasharray="3 2"/>')
o.append(f'<path d="{path(lesion)}" fill="{C["lesf"]}" stroke="{C["lesb"]}" stroke-width="1.1"/>')
for x, y in P_bg: o.append(ball(x, y, C["bg"], False))
for x, y in P_mar: o.append(ball(x, y, C["mar"], False))
for x, y in P_les: o.append(ball(x, y, C["les"], True))
o.append(f'<rect x="{PX}" y="{PY}" width="{PW}" height="{PH}" rx="6" fill="none" stroke="#3A3A3A" stroke-width="1"/>')

# validation dice chart (right column, where the legend used to be)
import json, os
HIST = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dice_histories.json")))
CX = 598
TX0, TX1, TY0, TY1 = 648, 826, 78, 170
XMAX, YMAX = 60000, 0.8
X = lambda s: TX0 + s / XMAX * (TX1 - TX0)
Y = lambda v: TY1 - v / YMAX * (TY1 - TY0)
BLUE_DARK, BLUE_LIGHT, BLUE_LIGHT_TEXT = "#2B5C94", "#7FAAD8", "#4A7DB5"
o.append(f'<text x="{CX}" y="{PY+11}" font-size="11.5" font-weight="bold" fill="{C["ink"]}">Validation Dice (interpolation)</text>')
for v in [i / 10 for i in range(0, 9)]:
    o.append(f'<line x1="{TX0}" y1="{Y(v):.1f}" x2="{TX1}" y2="{Y(v):.1f}" stroke="{C["grid"]}" stroke-width="0.4" opacity="0.7"/>')
    o.append(f'<text x="{TX0-5}" y="{Y(v)+3:.1f}" font-size="9.5" text-anchor="end" fill="{C["sub"]}">{v:.1f}</text>')
for s_, lab in ((0, "0"), (20000, "20k"), (40000, "40k"), (60000, "60k")):
    o.append(f'<text x="{X(s_):.1f}" y="{TY1+12}" font-size="9.5" text-anchor="middle" fill="{C["sub"]}">{lab}</text>')
o.append(f'<text x="{(TX0+TX1)/2:.1f}" y="{TY1+24}" font-size="9.5" text-anchor="middle" fill="{C["sub"]}">training step</text>')
o.append(f'<text x="{CX+6}" y="{(TY0+TY1)/2:.1f}" font-size="9.5" text-anchor="middle" fill="{C["sub"]}" transform="rotate(-90 {CX+6} {(TY0+TY1)/2:.1f})">Dice score interpolation</text>')
o.append(f'<path d="M{TX0},{TY0}V{TY1}H{TX1}" fill="none" stroke="{C["ink"]}" stroke-width="0.8"/>')
series = [("importance sampl., Cosine WarmRestarts LR scheduler", "importance", C["les"], HIST["importance"]),
          ("random sampl., Cosine WarmRestarts LR scheduler", "random_same_lr", BLUE_DARK, HIST["random_same_lr"]),
          ("random sampl., Cosine LR scheduler", "random_cosine", BLUE_LIGHT, HIST["random_cosine"])]
def lr_symbol(x0, ky, col, restart, total=20):
    """Small LR-schedule symbol drawn after a key label, baseline ky."""
    top, bot, n = ky - 8, ky + 1, 24
    cyc = lambda xs, L: [(xs + L * u / n, top + (bot - top) * (1 - math.cos(math.pi * u / n)) / 2) for u in range(n + 1)]
    if restart:  # warm restart: second cycle 3x as long as the first
        L1 = total / 4
        pts_sym = cyc(x0, L1) + [(x0 + L1, top)] + cyc(x0 + L1, 3 * L1)[1:]
    else:        # plain cosine decay: one half-period
        pts_sym = cyc(x0, total)
    d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts_sym)
    return f'<path d="{d}" fill="none" stroke="{col}" stroke-width="1.5" stroke-linejoin="round"/>'
KEY_FS = 9
def text_width(txt, fs):
    """Rendered width in px of a plain text label, measured with Arial/Helvetica metrics (Liberation Sans)."""
    from PIL import ImageFont
    f = ImageFont.truetype("/usr/share/fonts/liberation/LiberationSans-Regular.ttf", 100)
    return f.getlength(txt) * fs / 100
LEGEND_COL = {"random_same_lr": BLUE_LIGHT, "random_cosine": BLUE_DARK}  # legend-only swap of the two blues
for i, (label, key, col, pts) in enumerate(series):
    ky = PY + 33 + i * 12
    col = LEGEND_COL.get(key, col)
    o.append(f'<line x1="{CX}" y1="{ky-3}" x2="{CX+14}" y2="{ky-3}" stroke="{col}" stroke-width="1.8"/>')
    o.append(f'<text x="{CX+19}" y="{ky}" font-size="{KEY_FS}" fill="{C["ink"]}">{label}</text>')
    # symbol directly after the label's rendered end (measured with the font the SVG falls back to)
    o.append(lr_symbol(CX + 19 + text_width(label, KEY_FS) + 2, ky, col, restart=(key != "random_cosine")))
for label, key, col, pts in series:
    poly = " ".join(f"{X(s_):.1f},{Y(v):.1f}" for s_, v in pts)
    o.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"/>')
# end values, nudged apart so the labels do not collide
ends = sorted((Y(pts[-1][1]), pts[-1][1], X(pts[-1][0]), txt) for _, _, pts, txt in
               [(None, None, s_[3], BLUE_LIGHT_TEXT if s_[2] == BLUE_LIGHT else s_[2]) for s_ in series])
placed = []
for y_, v, x_, txt in ends:
    yy = max(y_ + 3, placed[-1] + 10) if placed else y_ + 3
    placed.append(yy)
    o.append(f'<text x="{x_+6:.1f}" y="{yy:.1f}" font-size="9.5" font-weight="bold" fill="{txt}">{v:.2f}</text>')

# legend cards (row below the figure)
CH, GAP = 40, 8
BY = PY + PH + 14
cards = [("lesf", "lesb", "les", True, "Lesion core<tspan dx='6' font-weight='normal' font-style='italic'>Ω" + SUB("lesion") + "</tspan>", "label y = 1 · dense sampling", 8, 176),
         ("marf", "marb", "mar", False, "Margin shell<tspan dx='6' font-weight='normal' font-style='italic'>δ(Ω" + SUB("lesion") + ") \\ Ω" + SUB("lesion") + "</tspan>", "label y = 0 · boundary focus", 192, 212),
         ("bgf", "bgb", "bg", False, "Background<tspan dx='6' font-weight='normal' font-style='italic'>Ω" + SUB("background") + "</tspan>", "label y = 0 · sparse sampling", 412, 186)]
for f, b, c, pos, t1, t2, x, w in cards:
    y = BY
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{CH}" rx="5" fill="{C[f]}" stroke="{C[b]}" stroke-width="1"/>')
    o.append(ball(x + 20, y + CH / 2, C[c], pos, 8, 4.2, 1.8))
    o.append(f'<text x="{x+38}" y="{y+17}" font-size="11.5" font-weight="bold" fill="{C["ink"]}">{t1}</text>')
    o.append(f'<text x="{x+38}" y="{y+31}" font-size="10.5" fill="{C["sub"]}">{t2}</text>')

# jitter card
x, w = 606, 254
y = BY
o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{CH}" rx="5" fill="{C["blue"]}" stroke="{C["blueb"]}" stroke-width="1"/>')
V = 26; vx = x + 8; vy = y + (CH - V) / 2
for k, (dx, dy, pos) in enumerate([(6, -5, True), (-6, 5, False)]):
    x0 = vx + k * V
    o.append(f'<rect x="{x0}" y="{vy}" width="{V}" height="{V}" fill="{C["lesf"] if pos else "#FFFFFF"}" stroke="{C["grid"]}" stroke-width="0.8"/>')
    cxv, cyv = x0 + V / 2, vy + V / 2
    o.append(f'<path d="M{cxv:.1f},{cyv:.1f}L{cxv+dx*0.5:.1f},{cyv+dy*0.5:.1f}" stroke="{C["sub"]}" stroke-width="0.8"/>')
    o.append(f'<circle cx="{cxv}" cy="{cyv}" r="1.7" fill="{C["sub"]}"/>')
    o.append(ball(cxv + dx, cyv + dy, C["les"] if pos else C["bg"], pos, 4.4, 2.3, 1.2))
o.append(f'<text x="{x+70}" y="{y+17}" font-size="11.5" font-weight="bold" fill="{C["ink"]}">Voxel jitter</text>')
o.append(f'<text x="{x+70}" y="{y+31}" font-size="10.5" fill="{C["sub"]}">centre (•) offset within the voxel</text>')

o.append("</svg>")
open("sampling_infographic.svg", "w").write("\n".join(o))
# PNG export next to the SVG (3x resolution), via rsvg-convert
import shutil, subprocess
if shutil.which("rsvg-convert"):
    subprocess.run(["rsvg-convert", "-w", str(W * 3), "sampling_infographic.svg", "-o", "sampling_infographic.png"], check=True)
else:
    print("rsvg-convert not found, PNG not exported")
print(len(P_les), len(P_mar), len(P_bg))