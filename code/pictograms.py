"""Shared drawing helpers for make_application_figures.py: model-type pictograms,
simulated-data and self-driving-lab badges, the publication-year scale and the label
placer. Taken from the script that drew an earlier version of the year figures; the
parts specific to that version (render(), panel_records()) are kept but not used.
"""
import re
import math
from collections import Counter, defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Circle
from matplotlib.offsetbox import DrawingArea, AnnotationBbox
from matplotlib.ticker import FixedLocator, NullLocator, NullFormatter
RECORDS, RANGES = [], {}   # the earlier figures read a working data file; not used here

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 12,
    "axes.edgecolor": "#b9b8b1", "axes.linewidth": 0.8,
    "axes.labelcolor": "#3a3a38", "xtick.color": "#6b6a66",
    "ytick.color": "#6b6a66", "text.color": "#2b2b2b",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "svg.fonttype": "none", "pdf.fonttype": 42,
})
GRID = "#ecebe6"; MUTED = "#a9a8a2"; INK = "#1d1d1b"; INK2 = "#6b6a66"; LEADER = "#8f8e88"

CLASSES = ["Hydrogels", "Emulsions/Colloids"]

# Sizes relative to the first (Oct 2026) layout, where both scales were 1.0 on a
# 13.2 in wide canvas. What the reader sees is lettering relative to the canvas, so
# the on-page gain is TEXT_SCALE * 13.2 / FIG_W. The canvas keeps the original page
# shape (ASPECT); the three rows share whatever height the axis and keys leave over.
TEXT_SCALE = 2.0     # all lettering
ICON_SCALE = 1.5     # paper pictograms and their badges
FIG_W = 17.5         # canvas width, inches
ASPECT = 1.394       # canvas height / width

# ---------------------------------------------------------------- typing (rows)
def typing(r):
    if r["model_family"] == "generative" or r["task_type"] == "inverse":
        return "Inverse design & generative"
    if r["task_type"] == "closed-loop":
        return "Active learning"
    return "Forward prediction"

ROWS = ["Forward prediction", "Active learning", "Inverse design & generative"]
ROW_BLURB = {
    "Forward prediction": "composition / structure  →  property",
    "Active learning": "model chooses the next experiment (closed loop)",
    "Inverse design & generative": "target property  →  candidate material",
}

# ------------------------------------------------------- model family encoding
# colour = broad method family (validated colourblind-safe, icon = 2nd channel)
NEURAL = "#0072B2"
MODEL_COLORS = {
    "NN/MLP": NEURAL, "CNN": NEURAL, "GNN": NEURAL, "RNN/LSTM": NEURAL,
    "tree-ensemble": "#009E73",
    "SVM/kernel": "#882255", "linear/logistic": "#882255",
    "GP/Bayesian": "#D55E00",
    "genetic-algorithm/evolutionary": "#E69F00",
    "RL": "#CC79A7",
    "generative": "#785EF0",
    # physics-driven methods split out of the survey's "other" bucket
    "differentiable-sim": "#56B4E9", "potential-opt": "#56B4E9", "manifold": "#56B4E9",
    "other": "#8a8a86",
}
# The survey table files these under "other"; here they get their own identity.
SUBFAMILY = {
    "King 2024": "differentiable-sim", "Goodrich 2021": "differentiable-sim",
    "Gnidovec 2025": "differentiable-sim", "Vaddi 2025": "differentiable-sim",
    "Jadrich 2017": "potential-opt", "Lindquist 2016": "potential-opt",
    "Chatterjee 2025": "potential-opt",
    "Long 2014": "manifold", "Long 2018": "manifold",
}
# Studies whose training data come from simulation / theory rather than experiment
# (hand-curated from the survey summaries; matched on the author-year prefix).
SIMULATED = {
    # hydrogels: coarse-grained / all-atom MD peptide self-assembly
    "Wang 2023", "Liu 2023", "van Teijlingen 2021", "Shmilovich 2020", "Batra 2022",
    "Van Lommel 2020", "Xu 2023", "Costa 2026", "Patra 2017",
    # emulsions / colloids: particle simulations, Mie theory, DEM
    "Ma 2019", "Rahman 2025", "King 2024", "Goodrich 2021", "Jadrich 2017", "Long 2018",
    "Long 2014", "Chatterjee 2025", "Truong-Quoc 2026", "Campos-Villalobos 2022", "Ma 2022",
    "Lindquist 2016", "Meenakshisundaram 2017", "Miskin 2013", "Zhang 2020", "Geng 2018",
    "Coli 2021", "Campos-Villalobos 2025", "Gautham 2022", "Giunta 2023", "Hwang 2024",
    "Gnidovec 2025",
    # hydrogels: finite-element / topology-optimisation models
    "Qiu 2024", "Chandrasekhar 2026",
}
# Self-driving labs only: closed-loop platforms that run without a human in the loop
# (hand-curated; matched on the full author-year key). Robotic or automated rigs that
# are not described as self-driving (Salley 2020, Jiang 2022, Park 2023, Beaucage 2023,
# Vaddi 2022, Mekki-Berrada 2021, Bezinge 2018, Liu 2024, Oh 2026) are deliberately left out.
ROBOTIC = {
    "Xu 2025 (SDL LCST)",
    "Epps 2020", "Abdel-Latif 2021", "Volk 2023", "Bateni 2024", "Wu 2025",
    "Xu 2025 (Rainbow)", "Li 2026 (PoLARIS)", "Kim 2026",
}
def is_robot(r):
    return r["author_year"] in ROBOTIC

def is_sim(r):
    return re.sub(r"\s*\(.*\)\s*$", "", r["author_year"]).strip() in SIMULATED

def fam(r):
    return SUBFAMILY.get(r["author_year"], r["model_family"])

def n_band(r):
    """(low, high) plausible range for an estimated dataset size, else None."""
    return RANGES.get(r["author_year"], {}).get("y") if r.get("ds_est") else None
MODEL_LABELS = {
    "NN/MLP": "Neural network", "CNN": "Convolutional NN", "GNN": "Graph NN",
    "RNN/LSTM": "Recurrent NN", "tree-ensemble": "Tree ensemble",
    "SVM/kernel": "SVM / kernel", "linear/logistic": "Linear / logistic",
    "GP/Bayesian": "Gaussian process / Bayes",
    "genetic-algorithm/evolutionary": "Genetic / evolutionary",
    "RL": "Reinforcement learning", "generative": "Generative",
    "differentiable-sim": "Differentiable simulation",
    "potential-opt": "Pair-potential optimisation",
    "manifold": "Manifold learning",
    "other": "Other",
}
MODEL_ORDER = list(MODEL_COLORS.keys())

# ------------------------------------------------------------------ pictograms
# Every icon is a list of primitives on a 24 x 24 grid (y up, centre 12,12):
#   ("line", [(x, y), ...], width)            open stroked polyline
#   ("curve", verts, codes, width)            open stroked path
#   ("fill", verts, codes)                    filled path
#   ("dot", (x, y), radius)                   filled circle
#   ("ring", (x, y), radius, width)           stroked circle, white inside
M, L, C3, C4, Z = Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE4, Path.CLOSEPOLY

def _poly(pts):
    return ("fill", list(pts) + [pts[0]], [M] + [L] * (len(pts) - 1) + [Z])

def _star4(cx, cy, R, pinch=0.16):
    """Four-point sparkle with concave sides."""
    tips = [(cx, cy + R), (cx + R, cy), (cx, cy - R), (cx - R, cy)]
    verts, codes = [tips[0]], [M]
    for i in range(4):
        a, b = tips[i], tips[(i + 1) % 4]
        ctrl = (cx + (a[0] + b[0] - 2 * cx) * pinch, cy + (a[1] + b[1] - 2 * cy) * pinch)
        verts += [ctrl, b]; codes += [C3, C3]
    verts.append(tips[0]); codes.append(Z)
    return ("fill", verts, codes)

def _smooth(pts, width):
    return ("line", pts, width)

def icon_tree():
    return [
        _poly([(12, 22.5), (17.2, 15.2), (6.8, 15.2)]),
        _poly([(12, 18.2), (19.2, 9.4), (4.8, 9.4)]),
        _poly([(12, 13.4), (21, 4.6), (3, 4.6)]),
        _poly([(10.4, 4.6), (13.6, 4.6), (13.6, 1.2), (10.4, 1.2)]),
    ]

def _limb(p0, ang, length, w0, w1):
    """Tapered filled limb from p0 along ang (deg); returns (polygon prim, tip point)."""
    a = math.radians(ang)
    ux, uy = math.cos(a), math.sin(a)
    nx, ny = -uy, ux
    tip = (p0[0] + ux * length, p0[1] + uy * length)
    poly = [(p0[0] + nx * w0, p0[1] + ny * w0), (tip[0] + nx * w1, tip[1] + ny * w1),
            (tip[0] - nx * w1, tip[1] - ny * w1), (p0[0] - nx * w0, p0[1] - ny * w0)]
    return _poly(poly), tip

def _fork(tip, ang, spread=38, ln=2.7, w=1.25):
    out = []
    for s_ in (-spread, spread):
        a = math.radians(ang + s_)
        out.append(("line", [tip, (tip[0] + ln * math.cos(a), tip[1] + ln * math.sin(a))], w))
    return out

def icon_neuron():
    """Neuron: star-shaped soma with a pale nucleus, forked dendrites, and one long
    axon sweeping down to a forked terminal."""
    prims = []
    soma = (9.6, 14.6)
    for ang, ln in ((58, 7.6), (118, 7.4), (178, 7.2), (236, 6.6), (8, 5.6)):
        limb, tip = _limb(soma, ang, ln, 2.0, 0.62)
        prims.append(limb)
        prims += _fork(tip, ang)
    # axon: thick at the hillock, thinning along a long S-curve
    ax_pts = [(11.0, 12.6), (14.6, 9.6), (14.2, 5.2), (19.4, 3.4)]
    hill, _ = _limb(soma, -52, 4.2, 2.1, 0.95)
    prims.append(hill)
    prims.append(("curve", ax_pts, [M, C4, C4, C4], 1.9))
    prims += _fork(ax_pts[-1], -18, spread=40, ln=2.9, w=1.3)
    prims.append(("dot", soma, 3.7))
    prims.append(("hole", (9.3, 14.9), 1.45))
    return prims

def icon_gaussian():
    xs = np.linspace(1.6, 22.4, 60)
    ys = 3.6 + 17.4 * np.exp(-0.5 * ((xs - 12) / 3.3) ** 2)
    curve = list(zip(xs, ys))
    fill = [(1.6, 3.6)] + curve + [(22.4, 3.6)]
    return [
        ("tint", fill + [fill[0]], [M] + [L] * (len(fill) - 1) + [Z]),
        ("line", curve, 1.9),
        ("line", [(1.0, 2.4), (23.0, 2.4)], 1.5),
    ]

def icon_dna():
    prims = []
    t = np.linspace(0, 1, 70)
    y = 1.6 + 20.8 * t
    phase = 2 * math.pi * 1.25 * t
    x1 = 12 + 5.6 * np.sin(phase)
    x2 = 12 - 5.6 * np.sin(phase)
    for k in np.linspace(0.06, 0.94, 8):          # base-pair rungs
        ph = 2 * math.pi * 1.25 * k
        dx = 5.6 * math.sin(ph)
        if abs(dx) > 1.6:
            yy = 1.6 + 20.8 * k
            prims.append(("line", [(12 - 0.78 * dx, yy), (12 + 0.78 * dx, yy)], 1.1))
    prims.append(("line", list(zip(x1, y)), 1.9))
    prims.append(("line", list(zip(x2, y)), 1.9))
    return [("rot", -35, prims)]

def icon_sparkle_box():
    r = 3.2
    x0, y0, x1, y1 = 2.2, 1.8, 18.2, 17.8
    # rounded square, open at the top-right corner where the big sparkle sits
    verts = [(11.0, y1), (x0 + r, y1), (x0, y1), (x0, y1 - r), (x0, y0 + r), (x0, y0),
             (x0 + r, y0), (x1 - r, y0), (x1, y0), (x1, y0 + r), (x1, 9.0)]
    codes = [M, L, C3, C3, L, C3, C3, L, C3, C3, L]
    return [
        ("curve", verts, codes, 1.8),
        _star4(15.6, 15.4, 7.6),
        _star4(8.0, 7.4, 3.7),
        _star4(21.4, 21.6, 1.9),
    ]

def icon_graph():
    nodes = [(5.0, 17.5), (18.5, 19.5), (12.5, 10.5), (4.5, 4.5), (20.0, 5.5)]
    edges = [(0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4)]
    prims = [("line", [nodes[a], nodes[b]], 1.4) for a, b in edges]
    prims += [("dot", n, 2.9) for n in nodes]
    return prims

def icon_grid():
    prims = []
    s, g, o = 5.6, 1.6, 2.0
    for i in range(3):
        for j in range(3):
            x, y = o + i * (s + g), o + j * (s + g)
            p = _poly([(x, y), (x + s, y), (x + s, y + s), (x, y + s)])
            prims.append(p if (i + j) % 2 == 0 else ("tint",) + p[1:])
    return prims

def icon_recurrent():
    th = np.radians(np.linspace(60, 360, 50))
    arc = [(12 + 8.6 * math.cos(a), 12 + 8.6 * math.sin(a)) for a in th]
    return [
        ("line", arc, 1.9),
        _poly([(12 + 8.6 * math.cos(math.radians(60)) + 4.4, 12 + 8.6 * math.sin(math.radians(60)) + 1.3),
               (12 + 8.6 * math.cos(math.radians(60)) - 1.4, 12 + 8.6 * math.sin(math.radians(60)) + 3.6),
               (12 + 8.6 * math.cos(math.radians(60)) - 0.4, 12 + 8.6 * math.sin(math.radians(60)) - 3.4)]),
        ("dot", (12, 12), 3.3),
    ]

def icon_margin():
    return [
        ("line", [(3.0, 3.5), (21.0, 20.5)], 1.8),
        ("dot", (5.2, 14.6), 2.3), ("dot", (9.4, 20.0), 2.3), ("dot", (3.6, 20.6), 2.3),
        ("ring", (14.6, 4.2), 2.0, 1.3), ("ring", (19.6, 9.6), 2.0, 1.3), ("ring", (20.4, 3.4), 2.0, 1.3),
    ]

def icon_sigmoid():
    xs = np.linspace(2.4, 21.6, 50)
    ys = 4.2 + 15.6 / (1 + np.exp(-(xs - 12) / 1.9))
    return [
        ("line", [(1.6, 22.0), (1.6, 2.0), (22.6, 2.0)], 1.3),
        ("line", list(zip(xs, ys)), 2.0),
    ]

def icon_target():
    return [
        ("ring", (11.0, 11.0), 9.0, 1.7),
        ("ring", (11.0, 11.0), 5.0, 1.6),
        ("dot", (11.0, 11.0), 1.9),
        ("line", [(11.0, 11.0), (21.6, 21.6)], 1.6),
        _poly([(22.8, 22.8), (17.2, 21.6), (21.6, 17.2)]),
    ]

def icon_other():
    hexa = [(12 + 9.4 * math.cos(math.radians(a)), 12 + 9.4 * math.sin(math.radians(a)))
            for a in range(30, 390, 60)]
    return [("line", hexa + [hexa[0]], 1.8), ("dot", (12, 12), 2.8)]

def icon_descent():
    """Differentiable simulation: a script D applied to an input, D(I)."""
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    with matplotlib.rc_context({"mathtext.fontset": "cm"}):
        tp = TextPath((0, 0), r"$\mathcal{D}\mathrm{(I)}$", size=10,
                      prop=FontProperties(weight="bold"))
        v = np.array(tp.vertices, dtype=float)
        codes = list(tp.codes)
    lo, hi = v.min(axis=0), v.max(axis=0)
    k = 25.5 / (hi[0] - lo[0])                      # a little wider than the 24-grid
    v = (v - (lo + hi) / 2) * k + 12.0
    return [("fillbold", [tuple(q) for q in v], codes)]

def icon_potential():
    """Pair potential: steep repulsive wall, attractive well, decaying tail."""
    rs = np.linspace(0.93, 2.6, 80)
    u = 4 * (rs ** -12 - rs ** -6)
    xs = 3.0 + (rs - 0.93) / (2.6 - 0.93) * 19.0
    ys = np.clip(11.0 + 8.2 * u, 1.0, 22.5)
    return [
        ("line", [(2.0, 11.0), (22.6, 11.0)], 1.0),
        ("line", list(zip(xs, ys)), 2.0),
    ]

def icon_manifold():
    """Swiss roll: a low-dimensional sheet curled up in a higher dimension."""
    th = np.linspace(0.6, 4.1 * math.pi, 90)
    rr = 0.75 * th
    pts = [(12.4 + r * math.cos(t), 11.6 + r * math.sin(t)) for r, t in zip(rr, th)]
    return [("line", pts, 1.9)]

ICONS = {
    "NN/MLP": icon_neuron, "CNN": icon_grid, "GNN": icon_graph, "RNN/LSTM": icon_recurrent,
    "tree-ensemble": icon_tree, "SVM/kernel": icon_margin, "linear/logistic": icon_sigmoid,
    "GP/Bayesian": icon_gaussian, "genetic-algorithm/evolutionary": icon_dna,
    "RL": icon_target, "generative": icon_sparkle_box, "other": icon_other,
    "differentiable-sim": icon_descent, "potential-opt": icon_potential,
    "manifold": icon_manifold,
}

def _tint(color, amt=0.78):
    c = np.array(matplotlib.colors.to_rgb(color))
    return tuple(c + (1 - c) * amt)

def _add_prims(da, prims, color, k, off, rot=0.0, bg="white", tint=None):
    """Add primitives to a DrawingArea. k scales the 24-grid to points."""
    ca, sa = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    def T(p):
        x, y = p[0] - 12, p[1] - 12
        return (off + (x * ca - y * sa) * k, off + (x * sa + y * ca) * k)
    for p in prims:
        kind = p[0]
        if kind == "rot":
            _add_prims(da, p[2], color, k, off, rot + p[1], bg, tint); continue
        if kind == "line":
            v = [T(q) for q in p[1]]
            art = PathPatch(Path(v), fill=False, edgecolor=color, linewidth=p[2] * k,
                            capstyle="round", joinstyle="round")
        elif kind == "curve":
            art = PathPatch(Path([T(q) for q in p[1]], p[2]), fill=False, edgecolor=color,
                            linewidth=p[3] * k, capstyle="round", joinstyle="round")
        elif kind == "fill":
            art = PathPatch(Path([T(q) for q in p[1]], p[2]), facecolor=color, edgecolor=color,
                            linewidth=0.5 * k, joinstyle="round")
        elif kind == "fillbold":                     # glyph outlines, thickened to read small
            art = PathPatch(Path([T(q) for q in p[1]], p[2]), facecolor=color, edgecolor=color,
                            linewidth=1.1 * k, joinstyle="round")
        elif kind == "tint":
            art = PathPatch(Path([T(q) for q in p[1]], p[2]), facecolor=tint or _tint(color, 0.6),
                            edgecolor="none")
        elif kind == "dot":
            art = Circle(T(p[1]), p[2] * k, facecolor=color, edgecolor="none")
        elif kind == "hole":
            art = Circle(T(p[1]), p[2] * k, facecolor=bg, edgecolor="none", alpha=0.75)
        elif kind == "ring":
            art = Circle(T(p[1]), p[2] * k, facecolor=bg, edgecolor=color, linewidth=p[3] * k)
        da.add_artist(art)

BADGE_INK = "#33332f"
ROBOT_FILL = "#c9c8c1"

def add_badge(da, cx, cy, b):
    """'Simulated data' badge: a dark disc holding a tiny computer monitor."""
    da.add_artist(Circle((cx, cy), b, facecolor=BADGE_INK, edgecolor="white", linewidth=0.9))
    k = (2 * b * 0.60) / 24.0
    T = lambda q: (cx + (q[0] - 12) * k, cy + (q[1] - 12) * k)
    scr = [(2.5, 8.5), (21.5, 8.5), (21.5, 21.0), (2.5, 21.0), (2.5, 8.5)]
    da.add_artist(PathPatch(Path([T(q) for q in scr]), fill=False, edgecolor="white",
                            linewidth=max(0.7, 2.4 * k), joinstyle="round"))
    for seg in ([(12, 8.5), (12, 4.0)], [(6.5, 3.4), (17.5, 3.4)]):
        da.add_artist(PathPatch(Path([T(q) for q in seg]), fill=False, edgecolor="white",
                                linewidth=max(0.7, 2.4 * k), capstyle="round"))

def add_robot_badge(da, cx, cy, b):
    """'Self-driving lab' badge: a grey disc holding a gripper claw."""
    da.add_artist(Circle((cx, cy), b, facecolor=ROBOT_FILL, edgecolor=BADGE_INK, linewidth=1.0))
    k = (2 * b * 0.66) / 24.0
    T = lambda q: (cx + (q[0] - 12) * k, cy + (q[1] - 12) * k)
    lw = max(0.9, 3.2 * k)
    def stroke(pts, codes=None, w=lw):
        da.add_artist(PathPatch(Path([T(q) for q in pts], codes), fill=False,
                                edgecolor=BADGE_INK, linewidth=w, capstyle="round",
                                joinstyle="round"))
    stroke([(12, 23.0), (12, 17.5)])                                   # arm
    wrist = [(8.2, 14.2), (15.8, 14.2), (15.8, 17.6), (8.2, 17.6), (8.2, 14.2)]
    da.add_artist(PathPatch(Path([T(q) for q in wrist]), facecolor=BADGE_INK,
                            edgecolor=BADGE_INK, linewidth=lw * 0.5, joinstyle="round"))
    stroke([(9.4, 14.2), (3.4, 10.6), (3.6, 5.0), (8.6, 1.6)])          # left jaw
    stroke([(14.6, 14.2), (20.6, 10.6), (20.4, 5.0), (15.4, 1.6)])      # right jaw

def badge_geom(chip):
    """(offset of badge centre from chip centre along each axis, badge radius), points."""
    b = max(7.8 * ICON_SCALE, chip * 0.24)
    return (chip * 0.34 + b) / math.sqrt(2), b

def icon_box(family, chip=17.0, filled=False, sim=False, robot=False):
    """A 'chip' holding the family pictogram: white disc with a coloured rim, or
    (filled) a solid coloured disc with the pictogram knocked out in white."""
    color = MODEL_COLORS[family]
    da = DrawingArea(chip, chip, 0, 0, clip=False)
    if filled:
        da.add_artist(Circle((chip / 2, chip / 2), chip / 2, facecolor=color, edgecolor="none"))
        _add_prims(da, ICONS[family](), "white", k=(chip * 0.62) / 24.0, off=chip / 2,
                   bg=color, tint=_tint(color, 0.45))
    else:
        da.add_artist(Circle((chip / 2, chip / 2), chip / 2, facecolor="white",
                             edgecolor=color, linewidth=0.9 * ICON_SCALE))
        _add_prims(da, ICONS[family](), color, k=(chip * 0.64) / 24.0, off=chip / 2)
    o, b = badge_geom(chip)
    if sim:
        add_badge(da, chip / 2 + o, chip / 2 + o, b)
    if robot:                                   # upper right, or lower right if both
        add_robot_badge(da, chip / 2 + o, chip / 2 + (-o if sim else o), b)
    return da

def badge_spots(sim, robot):
    """Badge positions as (sign_x, sign_y) of the offset from the chip centre."""
    return ([(1, 1)] if sim else []) + ([(1, -1 if sim else 1)] if robot else [])

def place_icon(ax, family, xy, chip=17.0, xycoords="data", zorder=4, sim=False, robot=False,
               filled=False):
    ab = AnnotationBbox(icon_box(family, chip, filled=filled, sim=sim, robot=robot), xy, xycoords=xycoords, frameon=False,
                        pad=0, box_alignment=(0.5, 0.5), zorder=zorder, annotation_clip=False)
    ax.add_artist(ab)
    return ab

# ------------------------------------------------------------------------ data
def year_of(r):
    for s in (r.get("author_year", ""), r.get("full_citation", "")):
        m = re.findall(r"(?:19|20)\d{2}", s or "")
        if m:
            return int(m[0])
    return None

def panel_records(cls):
    return [r for r in RECORDS if r["material_class"] == cls and r.get("plotted")
            and r.get("dataset_size") and r.get("effective_feature_dim")
            and (r.get("fit_score") or 0) >= 4 and year_of(r)]

def short_labels(recs):
    """Author-year only; keep the parenthetical qualifier just where the same
    author-year occurs more than once in the figure (set on a second line)."""
    base = lambda r: re.sub(r"\s*\(.*\)\s*$", "", r["author_year"]).strip()
    counts = Counter(base(r) for r in recs)
    out = {}
    for r in recs:
        b = base(r)
        q = re.search(r"\((.*)\)\s*$", r["author_year"])
        out[id(r)] = f"{b}\n({q.group(1)})" if (counts[b] > 1 and q) else b
    return out

# -------------------------------------------------------------- year axis warp
def make_year_scale(years, dense_from, squeeze=0.4):
    """Piecewise-linear year axis: years before `dense_from` are compressed."""
    def fwd(x):
        x = np.asarray(x, dtype=float)
        return np.where(x < dense_from, dense_from + (x - dense_from) * squeeze, x)
    def inv(u):
        u = np.asarray(u, dtype=float)
        return np.where(u < dense_from, dense_from + (u - dense_from) / squeeze, u)
    return fwd, inv

# ------------------------------------------------------------------- placement
def spread_icons(ax, recs, chipof, yof, bandof=lambda r: None):
    """Beeswarm within each year: nudge icons sideways (sub-year) until no two
    chips overlap and no range bar runs through another study's chip.
    Returns {id(rec): x}."""
    base = sorted(recs, key=lambda r: (year_of(r), yof(r)))
    rng = np.random.default_rng(0)                   # greedy order matters: try others
    orders = [base, base[::-1], sorted(base, key=lambda r: -chipof(r)),
              sorted(base, key=lambda r: (yof(r), year_of(r)))]
    orders += [[base[i] for i in rng.permutation(len(base))] for _ in range(300)]
    for margin in SPREAD_MARGINS:                    # roomiest spacing that still fits
        xpos = score = None
        for order in orders:
            cand, sc = _spread_once(ax, order, chipof, yof, bandof, margin)
            if score is None or sc < score:
                xpos, score = cand, sc
            if order is base and sc[0] == 0:
                break                                # plain year order works: keep it
        if score[0] == 0:
            break
    return xpos

SPREAD_MARGINS = (1.3, 1.2, 1.12)     # centre spacing between icons, in summed radii

def _spread_once(ax, order, chipof, yof, bandof, margin=1.12):
    """One greedy pass in the given order. Returns ({id(rec): x}, score) where score =
    (icons left overlapping, total overlap in px, total sideways shift in years)."""
    px = ax.figure.dpi / 72.0
    placed, placed_bars, xpos = [], [], {}
    n_clash = tot_clash = tot_shift = 0.0
    offsets = [0.0]
    for d in np.arange(0.08, 0.76, 0.04):
        offsets += [d, -d]
    for r in order:
        best = None
        rad = chipof(r) * px / 2 * (1.5 if (is_sim(r) or is_robot(r)) else 1.0)   # room for the badge
        for o in offsets:
            X, Y = ax.transData.transform((year_of(r) + o, yof(r)))
            # worst penetration into any already-placed chip (0 = clear)
            clash = max([0.0] + [(rad + c) * margin - math.hypot(a - X, b - Y)
                                 for (a, b, c) in placed])
            band = bandof(r)
            if band:                                 # own bar vs chips already placed
                y0 = ax.transData.transform((year_of(r) + o, band[0]))[1]
                y1 = ax.transData.transform((year_of(r) + o, band[1]))[1]
                clash = max([clash] + [c + 3 * px - _seg_dist((a, b), (X, y0), (X, y1))
                                       for (a, b, c) in placed])
            clash = max([clash] + [rad + 3 * px - _seg_dist((X, Y), (bx, b0), (bx, b1))
                                   for (bx, b0, b1) in placed_bars])
            if clash <= 0:
                best = (o, X, Y, 0.0); break
            if best is None or clash < best[3]:
                best = (o, X, Y, clash)
        xpos[id(r)] = year_of(r) + best[0]
        n_clash += best[3] > 0; tot_clash += best[3]; tot_shift += abs(best[0])
        placed.append((best[1], best[2], rad))
        band = bandof(r)
        if band:
            placed_bars.append((best[1], ax.transData.transform((xpos[id(r)], band[0]))[1],
                                ax.transData.transform((xpos[id(r)], band[1]))[1]))
    return xpos, (n_clash, round(tot_clash, 1), round(tot_shift, 2))

def _overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if (w > 0 and h > 0) else 0.0

def _seg_dist(p, a, b):
    """Distance from point p to segment a-b."""
    ax_, ay_ = b[0] - a[0], b[1] - a[1]
    L2 = ax_ * ax_ + ay_ * ay_
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * ax_ + (p[1] - a[1]) * ay_) / L2))
    return math.hypot(p[0] - (a[0] + t * ax_), p[1] - (a[1] + t * ay_))

def _seg_hits_box(a, b, box):
    """Does segment a-b touch the rectangle? (Liang-Barsky clip.)"""
    t0, t1 = 0.0, 1.0
    for d, lo, hi, p0 in ((b[0] - a[0], box[0], box[2], a[0]), (b[1] - a[1], box[1], box[3], a[1])):
        if d == 0:
            if p0 < lo or p0 > hi:
                return False
            continue
        ta, tb = (lo - p0) / d, (hi - p0) / d
        t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
        if t0 > t1:
            return False
    return True

def _rect_circle_gap(box, c):
    """Clearance between a rectangle and a circle (negative = overlapping)."""
    dx = max(box[0] - c[0], 0.0, c[0] - box[2])
    dy = max(box[1] - c[1], 0.0, c[1] - box[3])
    return math.hypot(dx, dy) - c[2]

def _segs_cross(a, b, c, d):
    def ccw(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0])
    return (ccw(a, c, d) * ccw(b, c, d) < 0) and (ccw(a, b, c) * ccw(a, b, d) < 0)

# label directions around the icon (degrees) and how much each is disliked
LABEL_DIRS = [(0, 0.0), (180, 0.2), (28, 0.3), (-28, 0.35), (152, 0.45), (208, 0.5),
              (90, 0.5), (270, 0.55), (58, 0.7), (-58, 0.72), (122, 0.75), (238, 0.78)]
LEADER_DIRS = [(a, 0.85) for a in range(15, 360, 30)]      # extra directions once on a leader
LABEL_RINGS = (0.0, 5.0, 11.0, 18.0, 27.0, 38.0, 52.0)     # extra stand-off, points
LEADER_FROM = 11.0                                         # stand-off that needs a leader
STRAY_COST = 10.0         # a leaderless label that looks attached to someone else's icon

def place_labels(ax, pts, labels, fontsize, badges=None, bars=(), scale=1.0):
    """Collision-free labelling in display space. Each label slides around its own
    icon; every label is then re-placed in turn against all the others until the
    layout settles. A short leader is drawn only where a label had to stand off.
    pts: list of (rec_id, x, y, chip); badges: {rec_id: [(sign_x, sign_y), ...]};
    bars: display-space rectangles (the range bars) that labels should not cover.
    scale: stand-off distances grow with the lettering.
    Returns (leaders drawn, labels left overlapping something)."""
    badges = badges or {}
    fig = ax.figure
    rend = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    axbox = ax.get_window_extent(rend)
    disp = {rid: tuple(ax.transData.transform((x, y))) for rid, x, y, _ in pts}
    rads = {rid: c * px / 2.0 for rid, _, _, c in pts}
    circles = [(disp[k][0], disp[k][1], rads[k], k, "chip") for k in disp]
    for k in disp:                                   # badges take space too
        o, b = badge_geom(rads[k] * 2 / px)
        for sx, sy in badges.get(k, ()):
            circles.append((disp[k][0] + sx * o * px, disp[k][1] + sy * o * px, b * px, k, "badge"))

    sizes = {}
    for rid in disp:
        t = ax.text(0, 0, labels[rid], fontsize=fontsize, linespacing=0.95)
        bb = t.get_window_extent(rend)
        sizes[rid] = (bb.width, bb.height)
        t.remove()

    gap, pad = 2.5 * px * (0.5 + 0.5 * scale), 1.5 * px * (0.5 + 0.5 * scale)
    padx = max(pad, 0.28 * fontsize * px)            # labels on one line keep a word space apart
    near = 0.6 * fontsize * px                       # closer than this to a chip = looks attached
    cands = {}
    for rid in disp:
        X, Y = disp[rid]; R = rads[rid]; w, h = sizes[rid]
        out = []
        for dist in LABEL_RINGS:
            for ang, pref in LABEL_DIRS + (LEADER_DIRS if dist >= LEADER_FROM else []):
                a = math.radians(ang)
                ux, uy = math.cos(a), math.sin(a)
                # slide the box out along this direction until it clears the icon
                want = gap + dist * scale * px
                lo_d, hi_d = 0.0, R + want + w + h
                for _ in range(22):
                    d = (lo_d + hi_d) / 2
                    bx = (X + ux * d - w / 2, Y + uy * d - h / 2,
                          X + ux * d + w / 2, Y + uy * d + h / 2)
                    if _rect_circle_gap(bx, (X, Y, R)) >= want:
                        hi_d = d
                    else:
                        lo_d = d
                cx, cy = X + ux * hi_d, Y + uy * hi_d
                box = (cx - w / 2 - padx, cy - h / 2 - pad, cx + w / 2 + padx, cy + h / 2 + pad)
                cost = pref + 0.12 * dist
                over = (max(0, axbox.x0 - box[0]) + max(0, box[2] - axbox.x1)
                        + max(0, axbox.y0 + 2 * px - box[1]) + max(0, box[3] - axbox.y1))
                if over > 0:
                    cost += 60 + 9.0 * over / px
                own_gap = _rect_circle_gap(box, (X, Y, R))
                # a chip "lines up" with a label when it sits squarely above, below or beside it
                inset = 0.15 * w
                lines_up = lambda q: (box[0] + inset <= q[0] <= box[2] - inset
                                      or box[1] <= q[1] <= box[3])
                own_lines_up = lines_up((X, Y))
                stray = False
                for c in circles:
                    g = _rect_circle_gap(box, c)
                    if c[3] == rid and c[4] == "chip":
                        continue
                    if g < 0:
                        cost += 300
                    elif c[3] != rid and c[4] == "chip" and (
                            g < own_gap + near
                            or (not own_lines_up and lines_up(c) and g < 1.5 * fontsize * px)):
                        stray = stray or dist < LEADER_FROM
                        cost += STRAY_COST if dist < LEADER_FROM else 3   # reads as the neighbour's
                cost += 40 * sum(_overlap(box, b) > 0 for b in bars)
                leader = None
                if dist >= LEADER_FROM:
                    qx = min(max(X, box[0] + padx), box[2] - padx)
                    qy = min(max(Y, box[1] + pad), box[3] - pad)
                    n = math.hypot(qx - X, qy - Y) or 1.0
                    leader = ((X + (qx - X) / n * R, Y + (qy - Y) / n * R),
                              (qx - (qx - X) / n * pad, qy - (qy - Y) / n * pad))
                    cost += 2.5
                    for c in circles:
                        if not (c[3] == rid and c[4] == "chip") \
                                and _seg_dist(c[:2], *leader) < c[2] + 1.5 * px:
                            cost += 100 if c[3] != rid else 60
                out.append(dict(cost=cost, box=box, c=(cx, cy), ang=ang, leader=leader,
                                stray=stray))
        cands[rid] = out

    def pair_cost(cd, o):
        cost = 0.0
        if _overlap(cd["box"], o["box"]) > 0:
            cost += 300
        if o["leader"] and _seg_hits_box(*o["leader"], cd["box"]):
            cost += 100
        if cd["leader"] and _seg_hits_box(*cd["leader"], o["box"]):
            cost += 100
        if cd["leader"] and o["leader"] and _segs_cross(*cd["leader"], *o["leader"]):
            cost += 60
        return cost

    def best_for(rid, chosen):
        others = [v for k, v in chosen.items() if k != rid]
        top = None
        for cd in sorted(cands[rid], key=lambda q: q["cost"]):
            if top is not None and cd["cost"] >= top[0]:
                break                                # static cost alone is already worse
            cost = cd["cost"] + sum(pair_cost(cd, o) for o in others)
            if top is None or cost < top[0]:
                top = (cost, cd)
        return top[1]

    def crowd(rid):
        X, Y = disp[rid]
        return -sum(1 for (a, b) in disp.values()
                    if math.hypot(a - X, b - Y) < 80 * scale * px)

    def settle(order):
        """Place labels greedily in this order, then re-place each against the rest
        until nothing moves. Returns (total cost, {rid: candidate})."""
        chosen = {}
        for rid in order:
            chosen[rid] = best_for(rid, chosen)
        for _ in range(12):
            moved = False
            for rid in order:
                new = best_for(rid, chosen)
                if new is not chosen[rid]:
                    chosen[rid] = new; moved = True
            if not moved:
                break
        ids = list(chosen)
        total = sum(cd["cost"] for cd in chosen.values()) + sum(
            pair_cost(chosen[a], chosen[b]) for n, a in enumerate(ids) for b in ids[n + 1:])
        return total, chosen

    order = sorted(disp, key=crowd)
    total, chosen = settle(order)
    rng = np.random.default_rng(0)                   # the greedy order matters: try others
    for _ in range(40):
        t, c = settle([order[k] for k in rng.permutation(len(order))])
        if t < total:
            total, chosen = t, c

    # repair: where a label is still in trouble, move it together with one neighbour
    ids = list(chosen)
    for _ in range(4):
        improved = False
        for a in ids:
            own = chosen[a]["cost"] + sum(pair_cost(chosen[a], chosen[k]) for k in ids if k != a)
            if own < 50 and not chosen[a]["stray"]:
                continue
            for b in ids:
                if b == a:
                    continue
                rest = [chosen[k] for k in ids if k not in (a, b)]
                with_rest = lambda cd: cd["cost"] + sum(pair_cost(cd, o) for o in rest)
                cur = (with_rest(chosen[a]) + with_rest(chosen[b])
                       + pair_cost(chosen[a], chosen[b]))
                ca = sorted(((with_rest(cd), n, cd) for n, cd in enumerate(cands[a])
                             if cd["cost"] < 50), key=lambda q: q[:2])
                cb = sorted(((with_rest(cd), n, cd) for n, cd in enumerate(cands[b])
                             if cd["cost"] < 50), key=lambda q: q[:2])
                best = (cur, chosen[a], chosen[b])
                for xa, _, cda in ca:
                    if not cb or xa + cb[0][0] >= best[0]:
                        break
                    for xb, _, cdb in cb:
                        if xa + xb >= best[0]:
                            break
                        t = xa + xb + pair_cost(cda, cdb)
                        if t < best[0]:
                            best = (t, cda, cdb)
                if best[0] < cur - 1e-9:
                    chosen[a], chosen[b] = best[1], best[2]
                    improved = True
        if not improved:
            break

    inv = ax.transData.inverted()
    n_lead = 0
    for rid, cd in chosen.items():
        if cd["leader"]:
            (sx, sy), (ex, ey) = (inv.transform(q) for q in cd["leader"])
            ax.plot([sx, ex], [sy, ey], color=LEADER, lw=0.8, zorder=2, solid_capstyle="round")
            n_lead += 1
        tx, ty = inv.transform(cd["c"])
        side = math.cos(math.radians(cd["ang"]))
        ax.text(tx, ty, labels[rid], fontsize=fontsize, color=INK, ha="center", va="center",
                multialignment="left" if side > 0.3 else ("right" if side < -0.3 else "center"),
                linespacing=0.95, zorder=6,
                path_effects=[pe.withStroke(linewidth=2.6 * (0.5 + 0.5 * scale),
                                            foreground="white")])
    # audit: any label still on top of another label, an icon, or outside the frame
    tight = lambda b: (b[0] + padx, b[1] + pad, b[2] - padx, b[3] - pad)
    ids, n_bad = list(chosen), 0
    for i, rid in enumerate(ids):
        b = tight(chosen[rid]["box"])
        why = []
        if b[0] < axbox.x0 or b[2] > axbox.x1 or b[1] < axbox.y0 or b[3] > axbox.y1:
            why.append("outside frame")
        why += [f"label {labels[o]!r}" for o in ids[i + 1:]
                if _overlap(b, tight(chosen[o]["box"])) > 0]
        why += [f"{c[4]} of {labels[c[3]]!r}" for c in circles if _rect_circle_gap(b, c) < 0]
        ld = chosen[rid]["leader"]
        if ld:
            why += [f"(leader) label {labels[o]!r}" for o in ids
                    if o != rid and _seg_hits_box(*ld, tight(chosen[o]["box"]))]
            why += [f"(leader) {c[4]} of {labels[c[3]]!r}" for c in circles
                    if c[3] != rid and _seg_dist(c[:2], *ld) < c[2]]
            why += [f"(leader) leader of {labels[o]!r}" for o in ids[i + 1:]
                    if chosen[o]["leader"] and _segs_cross(*ld, *chosen[o]["leader"])]
        if why:
            n_bad += 1
            print(f"   label {labels[rid]!r} overlaps: " + ", ".join(why))
        elif chosen[rid]["stray"]:
            print(f"   label {labels[rid]!r} sits nearer another icon, without a leader")
    return n_lead, n_bad

# --------------------------------------------------------------------- helpers
def fmt_n(v):
    if v >= 1e6:
        return f"{v / 1e6:.1f}M".replace(".0M", "M")
    if v >= 1e4:
        return f"{v / 1e3:.0f}k"
    if v >= 1e3:
        return f"{v / 1e3:.1f}k".replace(".0k", "k")
    return f"{int(round(v))}"

def decade_floor(v):
    return 10 ** math.floor(math.log10(v))

def decade_ceil(v):
    return 10 ** math.ceil(math.log10(v))

# ---------------------------------------------------------------------- render
METRICS = {
    "N": dict(tag="rows", y=lambda r: r["dataset_size"], ylabel="Dataset size",
              title="dataset size over time, by research type",
              bar_title="Total data by model type",
              bar_x="Σ dataset size across studies (log)"),
    "Nxd": dict(tag="rows_Nxd", y=lambda r: r["dataset_size"] * r["effective_feature_dim"],
                ylabel="Data volume, N × features",
                title="data volume (samples × features) over time, by research type",
                bar_title="Total data volume by model type",
                bar_x="Σ (N × features) across studies (log)"),
}

METRICS["Nperd"] = dict(
    tag="rows_Nperd", y=lambda r: r["dataset_size"] / r["effective_feature_dim"],
    ylabel="Samples per feature, N / features",
    title="samples per feature over time, by research type")
for _m in METRICS.values():
    _m["unit"] = _m["ylabel"].split(",")[0].lower()

def dim_chip(d):
    """Icon size steps for effective feature dimensionality."""
    return ICON_SCALE * (19.0 if d <= 10 else (26.0 if d <= 100 else 33.0))

def text_w(s, fs):
    """Width of a string in points, so the keys can be laid out before drawing."""
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    fp = FontProperties(family=plt.rcParams["font.family"])
    return TextPath((0, 0), s, size=fs, prop=fp).get_extents().width

def key_box(title, items, fs, H):
    """Rounded box holding a title and a run of entries, each (disc diameter, disc
    fill, label, draw_range_bar). Returns (DrawingArea, width in points)."""
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.text import Text
    from matplotlib.lines import Line2D
    pad, sep, lead = 0.95 * fs, 1.25 * fs, 0.42 * fs
    W = pad + text_w(title, fs) + sep + sum(c + lead + text_w(lab, fs) + sep
                                            for c, _, lab, _ in items) - sep + pad
    da = DrawingArea(W, H, 0, 0, clip=False)
    da.add_artist(FancyBboxPatch((0.6, 0.6), W - 1.2, H - 1.2,
                                 boxstyle=f"round,pad=0,rounding_size={0.5 * fs:.1f}",
                                 facecolor="#faf9f6", edgecolor=MUTED, linewidth=0.8))
    da.add_artist(Text(pad, H / 2, title, fontsize=fs, color=INK, ha="left", va="center"))
    xo = pad + text_w(title, fs) + sep
    for c, face, lab, bar in items:
        cx = xo + c / 2
        if bar:
            r = H / 2 - 6
            da.add_artist(Line2D([cx, cx], [H / 2 - r, H / 2 + r], color=INK2, lw=1.4))
            for yy in (H / 2 - r, H / 2 + r):
                da.add_artist(Line2D([cx - 3.5, cx + 3.5], [yy, yy], color=INK2, lw=1.4))
        da.add_artist(Circle((cx, H / 2), c / 2, facecolor=face, edgecolor=INK2, linewidth=1.0))
        da.add_artist(Text(xo + c + lead, H / 2, lab, fontsize=fs, color=INK,
                           ha="left", va="center"))
        xo += c + lead + text_w(lab, fs) + sep
    return da, W

def render(cls, metric="N", size_by_dim=False, fig_w=None, save=True):
    MT = METRICS[metric]
    yof = MT["y"]
    T, I = TEXT_SCALE, ICON_SCALE
    chipof = (lambda r: dim_chip(r["effective_feature_dim"])) if size_by_dim \
        else (lambda r: 21.0 * I)
    recs = panel_records(cls)
    show_bands = (metric == "N")                 # filled = N stated, outlined = N estimated
    draw_bars = False                            # range bars for estimated N (off by request)
    labels = short_labels(recs)
    slug = cls.lower().replace("/", "-").replace(" ", "_")
    years = sorted({year_of(r) for r in recs})
    by_row = {t: [r for r in recs if typing(r) == t] for t in ROWS}
    # squeeze the sparse early years so the busy recent years get the room
    span = years[-1] - years[0]
    dense_from = 2016 if (span > 12 and years[0] < 2015) else None

    LABEL_FS, TICK_FS, AXIS_FS, HEAD_FS, KEY_FS, NOTE_FS = (
        T * v for v in (10.5, 13, 15, 18, 12.5, 10))
    def bunching(rr):                # most studies within +/-1.5 yr and +/-0.75 decade of one
        return max(sum(1 for q in rr if abs(year_of(q) - year_of(r)) <= 1.5
                       and abs(math.log10(yof(q) / yof(r))) <= 0.75) for r in rr)
    weights = [3.0 + 0.2 * bunching(by_row[t]) for t in ROWS]
    present = [m for m in MODEL_ORDER if any(fam(r) == m for r in recs)]
    any_sim = any(is_sim(r) for r in recs)
    any_robot = any(is_robot(r) for r in recs)

    # ---- page geometry (inches; everything below is sized from the type) ------
    FIG_W, RIGHT = (fig_w or globals()["FIG_W"]), 0.978
    left_pts = 1.2 * AXIS_FS + 10 + 1.55 * TICK_FS + 20      # y label, tick labels, margin
    LEFT = left_pts / (FIG_W * 72)
    plot_w = (RIGHT - LEFT) * FIG_W * 72                     # points
    head_off = 7.0 * T                                       # row header above its axes
    top_in = (head_off + 1.25 * HEAD_FS + 6) / 72
    gap_in = (head_off + 1.25 * HEAD_FS + 30) / 72           # between rows

    key_chip = 23.0 * (0.4 + 0.6 * T)
    key_entries = [MODEL_LABELS[m] for m in present] \
        + ["Trained on simulated data"] * any_sim + ["Self-driving lab"] * any_robot
    entry_w = key_chip + 0.6 * KEY_FS + max(text_w(s, KEY_FS) for s in key_entries) + KEY_FS
    KEY_COLS = int(max(1, min(4, plot_w // entry_w)))
    KEY_ROW = (key_chip + (0.64 if T <= 1 else 0.42) * KEY_FS) / 72

    boxes = []                                   # scale keys, boxed: not model types
    H = max(dim_chip(500) + 14.0, 2.2 * KEY_FS)
    if size_by_dim:
        boxes.append(key_box("Features per datapoint:",
                             [(dim_chip(5), "white", "≤10", False),
                              (dim_chip(50), "white", "11–100", False),
                              (dim_chip(500), "white", ">100", False)], KEY_FS, H))
    if show_bands:                               # is the dataset size stated or estimated?
        c = 19.0 * I
        boxes.append(key_box("Dataset size:",
                             [(c, INK2, "stated in paper", False),
                              (c, "white", "estimated (bar = plausible range)" if draw_bars
                               else "estimated", draw_bars)], KEY_FS, H))
    BOX_H = (H + 12) / 72
    one_line = sum(w for _, w in boxes) + 14.0 * (len(boxes) - 1) <= plot_w
    box_rows = 0 if not boxes else (1 if one_line else len(boxes))
    # a key entry left alone on its own row moves down beside a scale box, staying in
    # the last key column, if a box row leaves that column free
    row_ends = [sum(w for _, w in boxes) + 14.0 * (len(boxes) - 1)] if one_line \
        else [w for _, w in boxes]
    tail_x = (KEY_COLS - 1) / KEY_COLS                       # start of the last key column
    tail_row = next((j for j, e in enumerate(row_ends) if e + 14.0 <= tail_x * plot_w), None)
    tail_beside = bool(boxes) and KEY_COLS > 1 and len(key_entries) % KEY_COLS == 1 \
        and tail_row is not None
    key_rows = math.ceil((len(key_entries) - tail_beside) / KEY_COLS)
    key_h = KEY_ROW * key_rows
    # year labels sit flat when a year is wide enough to hold one, else at 45 degrees
    x_units = (years[-1] + 0.95 + 0.4 * (T - 1)) - (years[0] - 0.7)
    if dense_from:
        x_units -= (dense_from - (years[0] - 0.7)) * (1 - 0.4)
    year_w = text_w("2024", TICK_FS)
    flat_years = plot_w / x_units >= 1.3 * year_w

    axis_in = ((1.2 * TICK_FS if flat_years else (year_w + TICK_FS) * 0.707) + 16 + 1.25 * AXIS_FS
               + ((1.3 * NOTE_FS + 6) if dense_from else 0) + 12 * T) / 72
    bottom_in = 0.12 + box_rows * BOX_H + key_h + axis_in
    fig_h = ASPECT * FIG_W
    rows_in = fig_h - (2 * gap_in + top_in + bottom_in)
    heights = [w * rows_in / sum(weights) for w in weights]
    fig = plt.figure(figsize=(FIG_W, fig_h))
    gs = fig.add_gridspec(3, 1, height_ratios=heights,
                          left=LEFT, right=RIGHT, top=1 - top_in / fig_h, bottom=bottom_in / fig_h,
                          hspace=gap_in / (sum(heights) / 3))

    axes = []
    all_years = list(range(years[0], years[-1] + 1))       # incl. years with no study
    edge_pts = 23.0 * I + 6.0 * T                # clear space kept above and below the data
    for i, row in enumerate(ROWS):
        rr = by_row[row]
        ax = fig.add_subplot(gs[i], sharex=axes[0] if axes else None)
        axes.append(ax)
        ax.set_yscale("log")
        if dense_from and i == 0:
            fwd, inv = make_year_scale(years, dense_from)
            ax.set_xscale("function", functions=(fwd, inv))
        ax.set_xlim(years[0] - 0.7, years[-1] + 0.95 + 0.4 * (T - 1))   # room for a label
        ns = [yof(r) for r in rr]
        if show_bands and draw_bars:
            ns += [v for r in rr if n_band(r) for v in n_band(r)]
        lo, hi = min(ns), max(ns)
        decades = max(math.log10(hi / lo), 0.5)
        edge = decades * edge_pts / (heights[i] * 72 - 2 * edge_pts)
        ax.set_ylim(10 ** (math.log10(lo) - edge), 10 ** (math.log10(hi) + edge))
        ax.xaxis.set_major_locator(FixedLocator(all_years))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(y) for y in all_years])
        ax.tick_params(axis="x", length=4, labelsize=TICK_FS, labelbottom=(i == 2))
        ax.tick_params(axis="y", which="major", length=4, labelsize=TICK_FS)
        ax.tick_params(axis="y", which="minor", length=0)
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, which="major", axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.grid(True, which="major", axis="x", color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax._row = row
        ax.set_ylabel(MT["ylabel"], fontsize=AXIS_FS, labelpad=7)
        if dense_from:
            ax.axvspan(years[0] - 0.7, dense_from - 0.5, color="#f6f5f1", zorder=0, lw=0)
        # row header
        ax.annotate(row, (0.0, 1.0), xycoords="axes fraction", xytext=(0, head_off),
                    textcoords="offset points", fontsize=HEAD_FS, fontweight="bold",
                    color=INK, ha="left", va="bottom")
    axes[-1].set_xlabel("Publication year", fontsize=AXIS_FS, labelpad=8)

    fig.canvas.draw()
    px = fig.dpi / 72.0
    # year labels: drop any that would run into its right-hand neighbour (compressed years)
    shown, last = set(), None
    for yr in reversed(all_years):
        x = axes[-1].transData.transform((yr, 1.0))[0]
        if last is None or last - x >= (1.15 * year_w if flat_years else 1.6 * TICK_FS) * px:
            shown.add(yr); last = x
    axes[-1].set_xticklabels([str(y) if y in shown else "" for y in all_years])
    if not flat_years:
        plt.setp(axes[-1].get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    n_lead = n_bad = n_chip = 0
    for ax in axes:
        rr = by_row[ax._row]
        xpos = spread_icons(ax, rr, chipof, yof,
                            n_band if (show_bands and draw_bars) else (lambda r: None))
        pts = []
        bars = []
        for r in sorted(rr, key=lambda r: -chipof(r)):      # small chips on top
            band = n_band(r) if (show_bands and draw_bars) else None
            if band:                                        # estimated N: plausible range
                x, y = xpos[id(r)], yof(r)
                ax.errorbar([x], [y], yerr=[[max(y - band[0], 0)], [max(band[1] - y, 0)]],
                            fmt="none", ecolor=MODEL_COLORS[fam(r)], elinewidth=1.4,
                            capsize=3.5, capthick=1.4, zorder=3)
                (bx, y0), (_, y1) = ax.transData.transform([(x, band[0]), (x, band[1])])
                bars.append((bx - 4 * fig.dpi / 72, y0, bx + 4 * fig.dpi / 72, y1))
            place_icon(ax, fam(r), (xpos[id(r)], yof(r)), chipof(r), sim=is_sim(r),
                       robot=is_robot(r), filled=show_bands and not r.get("ds_est"))
            pts.append((id(r), xpos[id(r)], yof(r), chipof(r)))
        badges = {id(r): badge_spots(is_sim(r), is_robot(r)) for r in rr}
        nl, nb = place_labels(ax, pts, labels, LABEL_FS, badges=badges, bars=bars, scale=T)
        n_lead += nl; n_bad += nb
        # icons (chips and badges) of different studies that still touch
        circ = []
        for rid, x, y, chip in pts:
            X, Y = ax.transData.transform((x, y))
            circ.append((X, Y, chip * px / 2, rid))
            o, b = badge_geom(chip)
            circ += [(X + sx * o * px, Y + sy * o * px, b * px, rid) for sx, sy in badges[rid]]
        for a in range(len(circ)):
            for b_ in range(a + 1, len(circ)):
                p, q = circ[a], circ[b_]
                if p[3] != q[3] and math.hypot(p[0] - q[0], p[1] - q[1]) < p[2] + q[2]:
                    n_chip += 1
                    print(f"   icons touch: {labels[p[3]]!r} / {labels[q[3]]!r}")

    if dense_from:                        # note on its own line, under the axis title
        fig.canvas.draw()
        bb = axes[-1].xaxis.label.get_window_extent(fig.canvas.get_renderer())
        fig.text(RIGHT, (bb.y0 - 5 * px) / (fig_h * fig.dpi),
                 f"shaded: years before {dense_from} drawn on a compressed scale",
                 fontsize=NOTE_FS, color=INK2, ha="right", va="top", style="italic")

    # ---- key, beneath the plots ----------------------------------------------
    ncol, nrow = KEY_COLS, key_rows
    kx = fig.add_axes([LEFT, (0.12 + box_rows * BOX_H) / fig_h, RIGHT - LEFT, key_h / fig_h])
    kx.set_xlim(0, ncol); kx.set_ylim(0, nrow); kx.axis("off")
    def key_entry(ax, k, xy, coords):
        text = key_entries[k]
        if k < len(present):
            art = icon_box(present[k], key_chip)
        else:
            art = DrawingArea(key_chip, key_chip, 0, 0, clip=False)
            draw = add_badge if text.startswith("Trained") else add_robot_badge
            draw(art, key_chip / 2, key_chip / 2, key_chip * 0.42)
        ax.add_artist(AnnotationBbox(art, xy, xycoords=coords, xybox=(key_chip / 2 + 1, 0),
                                     boxcoords="offset points", frameon=False, pad=0))
        ax.annotate(text, xy, xycoords=coords, xytext=(key_chip + 0.6 * KEY_FS, 0),
                    textcoords="offset points", fontsize=KEY_FS, color=INK,
                    ha="left", va="center")
    for k in range(len(key_entries) - tail_beside):
        key_entry(kx, k, (k % ncol, nrow - 0.5 - k // ncol), "data")

    xoff = 0.0
    for j, (da, w) in enumerate(boxes):   # side by side if they fit, else stacked
        row_j = 0 if one_line else j
        bxa = fig.add_axes([LEFT, (0.12 + (box_rows - 1 - row_j) * BOX_H) / fig_h,
                            RIGHT - LEFT, BOX_H / fig_h])
        bxa.axis("off")
        bxa.add_artist(AnnotationBbox(da, (0.0, 0.5), xycoords="axes fraction",
                                      xybox=(xoff if one_line else 0.0, 0),
                                      boxcoords="offset points",
                                      box_alignment=(0.0, 0.5), frameon=False, pad=0))
        xoff += w + 14.0
        if tail_beside and row_j == tail_row and (j == len(boxes) - 1 or not one_line):
            key_entry(bxa, len(key_entries) - 1, (tail_x, 0.5), "axes fraction")

    name = f"fig_time_{slug}_{MT['tag']}{'_dimsize' if size_by_dim else ''}"
    for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 220})) if save else ():
        fig.savefig(f"{name}.{ext}", **kw)
    plt.close(fig)
    print(f"{'Saved' if save else 'Tried'} {name}  ({len(recs)} studies, {n_lead} leaders, "
          f"{FIG_W:.2f} x {fig_h:.1f} in, rows {'/'.join(f'{h:.1f}' for h in heights)} in; "
          f"{n_bad} label clashes, {n_chip} icon clashes)")
    return n_bad, n_chip, n_lead
