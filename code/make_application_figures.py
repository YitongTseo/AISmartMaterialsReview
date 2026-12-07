"""Publication-year figures split by application (what the model is asked to predict
or design). One A4 portrait page per material class, one sub-panel per application:
x = publication year, y = dataset size (log), pictogram = model type, colour =
research type, solid = dataset size stated / hatched = estimated, label = study.
Everything drawn is read from dataset_sizes.csv in the repository root.
Pictograms, badges and the label placer come from pictograms.py.

Run from the repository root:  python code/make_application_figures.py
Writes figures/dataset_size_by_application_<class>.{pdf,svg,png}.
Each run prints a clash audit (label and icon overlaps); both should be 0.
"""
import csv
import math
import sys
import pathlib

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Circle, FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.offsetbox import DrawingArea, AnnotationBbox
from matplotlib.ticker import FixedLocator, NullLocator, NullFormatter
import pictograms as M

# ---- data: the survey table is the single source for these figures ------------------
ROOT = pathlib.Path(__file__).resolve().parents[1]
TABLE = ROOT / "dataset_sizes.csv"
FIGURES = ROOT / "figures"

# sub-panels per material class, in drawing order, each with its subtitle
APPS = {
    "Hydrogels": {
        "Gelation & self-assembly": "which molecule or sequence will form a gel?",
        "Mechanics & adhesion": "stiffness, strength, fracture, adhesion",
        "Printability & bioinks": "ink rheology, print fidelity, cell viability",
        "Stimulus response & device function":
            "swelling, lower critical solution temperature, degradation, sensing",
    },
    "Emulsions/Colloids": {
        "Surfactant properties":
            "critical micelle concentration, surface tension, hydrophobicity from molecular structure",
        "Droplets & emulsions": "droplet / particle size, break-up, emulsion stability",
        "Nanoparticle synthesis": "recipe → size, shape, optical spectrum",
        "Self-assembly & interactions": "interactions → assembled structure",
    },
}

def load_studies(cls):
    """One record per table row of this material class, with the fields the figure draws."""
    with open(TABLE, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["material_class"] == cls]
    recs = []
    for r in rows:
        rec = dict(author_year=r["study"], year=int(r["year"]), application=r["application"],
                   research_type=r["research_type"], model_family=r["model_family"],
                   dataset_size=float(r["dataset_size"]),
                   ds_est=r["dataset_size_estimated"] == "yes",
                   sim=r["simulated_data"] == "yes", robot=r["self_driving_lab"] == "yes")
        assert rec["application"] in APPS[cls], (r["study"], r["application"])
        assert rec["research_type"] in TYPE_COLORS and rec["model_family"] in M.MODEL_COLORS, r["study"]
        assert M.year_of(rec) == rec["year"], f"label year differs from year column: {r['study']}"
        recs.append(rec)
    return recs

# ---- page and sizes (points unless noted) ----------------------------------------
PAGE_W, PAGE_H = 8.27, 9.7             # A4 width; height leaves room on an A4 page (11.69 in) for a caption
ICON_MULT = 1.75                        # icon size relative to the first prototype
BASE_CHIP = 21.0 * 1.5 * PAGE_W / 17.5  # first prototype's icon, as printed at A4 width
LABEL_FS, TICK_FS, AXIS_FS, HEAD_FS, BLURB_FS, KEY_FS, NOTE_FS = 8.5, 9.5, 11, 13.5, 9, 9.5, 7.5
MARGIN = 16.0                           # page margin left and right
GUTTER = 0.0                            # blank strip left of each panel, for an image
KEY_CHIP = 18.0                         # model pictograms in the key
KEY_PAD = 9.0                           # inside the frame around the whole key
KEY_ROWS = 3                            # rows in the model key
BADGE_FRAC = 0.27                       # badge radius / icon diameter
MAX_SHIFT = 0.9                         # furthest an icon may sit from its year (years)

# Dark / mid / light as well as blue / orange / green, so the three groups stay apart in
# greyscale (L* 23 / 49 / 70) and under red-green or blue-yellow colour blindness.
TYPE_COLORS = {"Forward prediction": "#0B3472", "Active learning": "#C4500A",
               "Inverse design & generative": "#4FC08D"}
NEUTRAL = "#6b6a66"

# ---- icons -----------------------------------------------------------------------
def add_disc(da, cx, cy, d, color, est):
    """Solid disc (dataset size stated) or diagonally hatched disc (estimated)."""
    R = d / 2
    if not est:
        da.add_artist(Circle((cx, cy), R, facecolor=color, edgecolor="none"))
        return
    lw = max(0.9, d * 0.04)
    da.add_artist(Circle((cx, cy), R - lw / 2, facecolor=M._tint(color, 0.88), edgecolor="none"))
    s, Ri, c = d / 6.0, R - lw, math.sqrt(0.5)
    for dd in np.arange(-Ri + s * 0.5, Ri, s):
        h = math.sqrt(max(Ri * Ri - dd * dd, 0.0))
        da.add_artist(Line2D([cx - dd * c - h * c, cx - dd * c + h * c],
                             [cy + dd * c - h * c, cy + dd * c + h * c],
                             color=M._tint(color, 0.40), lw=s * 0.40, solid_capstyle="butt"))
    da.add_artist(Circle((cx, cy), R - lw / 2, facecolor="none", edgecolor=color, linewidth=lw))

def icon_box(family, color, chip, est=False, sim=False, robot=False):
    da = DrawingArea(chip, chip, 0, 0, clip=False)
    add_disc(da, chip / 2, chip / 2, chip, color, est)
    if est:
        rgb = np.array(matplotlib.colors.to_rgb(color))        # a light colour gets a deeper
        ink = tuple(rgb * 0.6) if rgb @ [0.2126, 0.7152, 0.0722] > 0.5 else color   # pictogram
        M._add_prims(da, M.ICONS[family](), ink, k=(chip * 0.62) / 24.0, off=chip / 2,
                     bg=M._tint(color, 0.88))
    else:
        M._add_prims(da, M.ICONS[family](), "white", k=(chip * 0.62) / 24.0, off=chip / 2,
                     bg=color, tint=M._tint(color, 0.45))
    o, b = M.badge_geom(chip)
    if sim:
        M.add_badge(da, chip / 2 + o, chip / 2 + o, b)
    if robot:
        M.add_robot_badge(da, chip / 2 + o, chip / 2 + (-o if sim else o), b)
    return da

# ---- icon spreading (as make_time_rows_figure, with a settable reach) -------------
def _spread_once(ax, order, chip, yof, margin):
    px = ax.figure.dpi / 72.0
    placed, xpos, n_clash, tot_clash, tot_shift = [], {}, 0, 0.0, 0.0
    offsets = [0.0]
    for d in np.arange(0.06, MAX_SHIFT + 1e-9, 0.035):
        offsets += [d, -d]
    for r in order:
        best = None
        o_b, b_r = M.badge_geom(chip)
        offs = [(0.0, 0.0, chip * px / 2)] + [(sx * o_b * px, sy * o_b * px, b_r * px)
                                              for sx, sy in M.badge_spots(r["sim"], r["robot"])]
        for o in offsets:
            X, Y = ax.transData.transform((M.year_of(r) + o, yof(r)))
            clash = max([0.0] + [(q + c) * margin - math.hypot(a - X - dx, b - Y - dy)
                                 for (a, b, c) in placed for (dx, dy, q) in offs])
            if clash <= 0:
                best = (o, X, Y, 0.0); break
            if best is None or clash < best[3]:
                best = (o, X, Y, clash)
        xpos[id(r)] = M.year_of(r) + best[0]
        n_clash += best[3] > 0; tot_clash += best[3]; tot_shift += abs(best[0])
        placed += [(best[1] + dx, best[2] + dy, q) for (dx, dy, q) in offs]
    return xpos, (n_clash, round(tot_clash, 1), round(tot_shift, 2))

def spread_icons(ax, recs, chip, yof):
    base = sorted(recs, key=lambda r: (M.year_of(r), yof(r)))
    rng = np.random.default_rng(0)
    orders = [base, base[::-1], sorted(base, key=lambda r: (yof(r), M.year_of(r)))]
    orders += [[base[i] for i in rng.permutation(len(base))] for _ in range(300)]
    for margin in (1.2, 1.1, 1.04):
        xpos = score = None
        for order in orders:
            cand, sc = _spread_once(ax, order, chip, yof, margin)
            if score is None or sc < score:
                xpos, score = cand, sc
            if order is base and sc[0] == 0:
                break
        if score[0] == 0:
            break
    return xpos

# ---- key boxes ---------------------------------------------------------------------
def key_box(title, items, H, min_w=0.0):
    """Rounded grey box: optional title, then entries (symbol width, draw(da, cx, cy), label)."""
    fs = KEY_FS
    pad, sep, lead = 0.9 * fs, 1.2 * fs, 0.45 * fs
    tw = (M.text_w(title, fs) + sep) if title else 0.0
    W = max(min_w, pad + tw + sum(c + lead + M.text_w(lab, fs) + sep for c, _, lab in items)
            - sep + pad)
    da = DrawingArea(W, H, 0, 0, clip=False)
    da.add_artist(FancyBboxPatch((0.6, 0.6), W - 1.2, H - 1.2,
                                 boxstyle=f"round,pad=0,rounding_size={0.5 * fs:.1f}",
                                 facecolor="#f4f3ef", edgecolor=M.MUTED, linewidth=0.8))
    if title:
        da.add_artist(Text(pad, H / 2, title, fontsize=fs, color=M.INK, ha="left", va="center"))
    xo = pad + tw
    for c, draw, lab in items:
        draw(da, xo + c / 2, H / 2)
        da.add_artist(Text(xo + c + lead, H / 2, lab, fontsize=fs, color=M.INK,
                           ha="left", va="center"))
        xo += c + lead + M.text_w(lab, fs) + sep
    return da, W

def box_width(title, items):
    return key_box(title, items, 10.0)[1]

# ---- render ------------------------------------------------------------------------
def render(cls, save=True, mult=None):
    recs = load_studies(cls)
    rows = list(APPS[cls])
    blurbs = APPS[cls]
    by_row = {a: [r for r in recs if r["application"] == a] for a in rows}
    labels = M.short_labels(recs)
    yof = lambda r: r["dataset_size"]
    chip = BASE_CHIP * (mult or ICON_MULT)
    M.ICON_SCALE = chip * BADGE_FRAC / 7.8        # badge_geom sizes badges from this
    o_b, b_r = M.badge_geom(chip)
    Wp, Hp = PAGE_W * 72, PAGE_H * 72
    years = sorted({M.year_of(r) for r in recs})
    all_years = list(range(years[0], years[-1] + 1))
    dense_from = 2016 if (years[-1] - years[0] > 12 and years[0] < 2015) else None
    present = [m for m in M.MODEL_ORDER if any(r["model_family"] == m for r in recs)]
    any_sim, any_robot = any(r["sim"] for r in recs), any(r["robot"] for r in recs)

    # horizontal
    X0, X1 = MARGIN, Wp - MARGIN                              # full width: headers, key
    AX0 = 9.0 + GUTTER + 1.25 * AXIS_FS + 3 + 1.75 * TICK_FS + 5  # y title near the page edge, ticks
    plot_w = X1 - AX0
    # vertical, from the bottom
    BOX_H = max(2 * b_r_key() + 12, 2.3 * KEY_FS)
    nrow = min(KEY_ROWS, len(present))
    ncol = math.ceil(len(present) / nrow)
    KEY_ROW = KEY_CHIP + 5.0
    TYPE_H = 0.78 * KEY_CHIP + 8.0
    y_box = 9.0 + KEY_PAD
    y_key = y_box + BOX_H + 7.0
    y_type = y_key + nrow * KEY_ROW + 3.0
    y_axis = y_type + TYPE_H + KEY_PAD + 9.0
    axis_h = 1.25 * TICK_FS + 7 + 1.25 * AXIS_FS + 8 + ((1.3 * NOTE_FS + 2) if dense_from else 0)
    head_h = 1.25 * HEAD_FS + 5.0
    gap, top = 9.0, 8.0
    rows_h = Hp - (y_axis + axis_h) - top - len(rows) * head_h - (len(rows) - 1) * gap
    weights = [max(len(by_row[a]), 8) ** 0.85 for a in rows]      # busier panels get more height
    heights = [w * rows_h / sum(weights) for w in weights]

    fig = plt.figure(figsize=(PAGE_W, PAGE_H))
    def add_axes(x, y, w, h, **kw):
        return fig.add_axes([x / Wp, y / Hp, w / Wp, h / Hp], **kw)

    # year range: room for half an icon (and a label) beyond the first and last year
    yr_pt = plot_w / ((years[-1] - years[0]) - ((dense_from - years[0]) * 0.6 if dense_from else 0) + 2.2)
    xlo = years[0] - max(0.7, 0.62 * chip / yr_pt / (0.4 if dense_from else 1.0))
    xhi = years[-1] + max(0.95, 0.62 * chip / yr_pt + 0.75)

    axes, ytop = [], Hp - top
    for i, row in enumerate(rows):
        rr = by_row[row]
        y0 = ytop - head_h - heights[i]
        ax = add_axes(AX0, y0, plot_w, heights[i])
        axes.append(ax)
        ax.set_yscale("log")
        if dense_from:
            fwd, inv = M.make_year_scale(years, dense_from)
            ax.set_xscale("function", functions=(fwd, inv))
        ax.set_xlim(xlo, xhi)
        lo, hi = min(map(yof, rr)), max(map(yof, rr))
        pad_top = chip / 2 + 4 + ((o_b + b_r - chip / 2) if any(r["sim"] or r["robot"] for r in rr) else 0)
        pad_bot = chip / 2 + 4 + (LABEL_FS + 2 if len(rr) > 10 else 0)   # busy panels: room for a label below
        decades = max(math.log10(hi / lo), 0.5)
        per_pt = decades / max(heights[i] - pad_top - pad_bot, 10.0)
        ax.set_ylim(10 ** (math.log10(lo) - pad_bot * per_pt), 10 ** (math.log10(hi) + pad_top * per_pt))
        ax.xaxis.set_major_locator(FixedLocator(all_years))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(y) for y in all_years])
        last = (i == len(rows) - 1)
        ax.tick_params(axis="x", length=3, labelsize=TICK_FS, labelbottom=last)
        ax.tick_params(axis="y", which="major", length=3, labelsize=TICK_FS, pad=2)
        ax.tick_params(axis="y", which="minor", length=0)
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, which="major", axis="y", color=M.GRID, linewidth=0.7, zorder=0)
        ax.grid(True, which="major", axis="x", color=M.GRID, linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_ylabel("Dataset size", fontsize=AXIS_FS, labelpad=3)
        if dense_from:
            ax.axvspan(xlo, dense_from - 0.5, color="#f6f5f1", zorder=0, lw=0)
        # header spans the gutter as well as the plot
        fig.text(X0 / Wp, (ytop - head_h + 5.0) / Hp, row, fontsize=HEAD_FS, fontweight="bold",
                 color=M.INK, ha="left", va="bottom")
        fig.text((X0 + 1.09 * M.text_w(row, HEAD_FS) + 0.8 * HEAD_FS) / Wp,
                 (ytop - head_h + 5.0 + 0.1 * HEAD_FS) / Hp, blurbs[row],
                 fontsize=BLURB_FS, color=M.INK2, ha="left", va="bottom")
        ytop = y0 - gap
    axes[-1].set_xlabel("Publication year", fontsize=AXIS_FS, labelpad=4)

    fig.canvas.draw()
    px = fig.dpi / 72.0
    year_w = M.text_w("2024", TICK_FS)
    shown, lastx = set(), None
    for yr in reversed(all_years):
        x = axes[-1].transData.transform((yr, 1.0))[0]
        if lastx is None or lastx - x >= 1.15 * year_w * px:
            shown.add(yr); lastx = x
    axes[-1].set_xticklabels([str(y) if y in shown else "" for y in all_years])
    if dense_from:
        fig.canvas.draw()
        bb = axes[-1].xaxis.label.get_window_extent(fig.canvas.get_renderer())
        fig.text(AX0 / Wp, (bb.y0 - 1 * px) / (Hp * px),
                 f"shaded: years before {dense_from} drawn on a compressed scale",
                 fontsize=NOTE_FS, color=M.INK2, ha="left", va="top", style="italic")

    n_lead = n_bad = n_chip = 0
    max_shift = 0.0
    for ax, row in zip(axes, rows):
        rr = by_row[row]
        xpos = spread_icons(ax, rr, chip, yof)
        max_shift = max([max_shift] + [abs(xpos[id(r)] - M.year_of(r)) for r in rr])
        pts = []
        for r in rr:
            ab = AnnotationBbox(icon_box(r["model_family"], TYPE_COLORS[r["research_type"]], chip,
                                         est=r["ds_est"], sim=r["sim"], robot=r["robot"]),
                                (xpos[id(r)], yof(r)), xycoords="data", frameon=False, pad=0,
                                box_alignment=(0.5, 0.5), zorder=4, annotation_clip=False)
            ax.add_artist(ab)
            pts.append((id(r), xpos[id(r)], yof(r), chip))
        badges = {id(r): M.badge_spots(r["sim"], r["robot"]) for r in rr}
        nl, nb = M.place_labels(ax, pts, labels, LABEL_FS, badges=badges, scale=LABEL_FS / 10.5)
        n_lead += nl; n_bad += nb
        circ = []
        for rid, x, y, c in pts:
            X, Y = ax.transData.transform((x, y))
            circ.append((X, Y, c * px / 2, rid))
            circ += [(X + sx * o_b * px, Y + sy * o_b * px, b_r * px, rid) for sx, sy in badges[rid]]
        for a in range(len(circ)):
            for b_ in range(a + 1, len(circ)):
                p, q = circ[a], circ[b_]
                if p[3] != q[3] and math.hypot(p[0] - q[0], p[1] - q[1]) < p[2] + q[2]:
                    n_chip += 1
                    print(f"   icons touch: {labels[p[3]]!r} / {labels[q[3]]!r}")

    # ---- key: full page width ------------------------------------------------------
    KX0, full = X0 + KEY_PAD, X1 - X0 - 2 * KEY_PAD
    fr = add_axes(0, 0, Wp, Hp, zorder=0); fr.set_xlim(0, Wp); fr.set_ylim(0, Hp); fr.axis("off")
    fr.add_patch(FancyBboxPatch((X0, y_box - KEY_PAD), X1 - X0, y_type + TYPE_H + 2 * KEY_PAD - y_box,
                                boxstyle="round,pad=0,rounding_size=6", facecolor="white",
                                edgecolor=M.MUTED, linewidth=0.9))
    tx = add_axes(KX0, y_type, full, TYPE_H); tx.axis("off")       # colour = research type
    dsc = 0.78 * KEY_CHIP
    items = [("Colour:", None)] + [(t, c) for t, c in TYPE_COLORS.items()
                                   if any(r["research_type"] == t for r in recs)]
    xo = 0.0
    for text, col in items:
        if col:
            da = DrawingArea(dsc, dsc, 0, 0, clip=False)
            add_disc(da, dsc / 2, dsc / 2, dsc, col, False)
            tx.add_artist(AnnotationBbox(da, (0, 0.5), xycoords="axes fraction",
                                         xybox=(xo + dsc / 2, 0), boxcoords="offset points",
                                         frameon=False, pad=0))
            xo += dsc + 0.45 * KEY_FS
        tx.annotate(text, (0, 0.5), xycoords="axes fraction", xytext=(xo, 0),
                    textcoords="offset points", fontsize=KEY_FS, color=M.INK, ha="left",
                    va="center", fontweight="bold" if col else "normal")
        xo += (1.07 if col else 1.0) * M.text_w(text, KEY_FS) + (1.6 if col else 0.9) * KEY_FS

    kx = add_axes(KX0, y_key, full, nrow * KEY_ROW); kx.axis("off")   # pictogram = model type
    lead = 0.5 * KEY_FS                       # columns as wide as their longest entry
    col_w = [KEY_CHIP + lead + max(M.text_w(M.MODEL_LABELS[m], KEY_FS) for m in present[c::ncol])
             for c in range(ncol)]
    spare = (full - sum(col_w)) / max(ncol - 1, 1)
    assert spare >= KEY_FS, "model key does not fit in this many rows"
    col_x = [sum(col_w[:c]) + c * spare for c in range(ncol)]
    for k, m in enumerate(present):
        xy = (0.0, 1 - (k // ncol + 0.5) / nrow)
        kx.add_artist(AnnotationBbox(icon_box(m, NEUTRAL, KEY_CHIP), xy, xycoords="axes fraction",
                                     xybox=(col_x[k % ncol] + KEY_CHIP / 2, 0),
                                     boxcoords="offset points", frameon=False, pad=0))
        kx.annotate(M.MODEL_LABELS[m], xy, xycoords="axes fraction",
                    xytext=(col_x[k % ncol] + KEY_CHIP + lead, 0), textcoords="offset points",
                    fontsize=KEY_FS, color=M.INK, ha="left", va="center")

    d = 0.72 * KEY_CHIP                                           # two grey boxes, side by side
    size_items = [(d, lambda da, cx, cy: add_disc(da, cx, cy, d, NEUTRAL, False), "stated in paper"),
                  (d, lambda da, cx, cy: add_disc(da, cx, cy, d, NEUTRAL, True), "estimated")]
    bk = b_r_key()
    badge_items = ([(2 * bk, lambda da, cx, cy: M.add_badge(da, cx, cy, bk), "Trained on simulated data")] * any_sim
                   + [(2 * bk, lambda da, cx, cy: M.add_robot_badge(da, cx, cy, bk), "Self-driving lab")] * any_robot)
    specs = [("Dataset size:", size_items)] + ([("", badge_items)] if badge_items else [])
    nat = [box_width(t, it) for t, it in specs]
    bgap = 10.0
    extra = (full - sum(nat) - bgap * (len(specs) - 1)) / len(specs)
    assert extra >= 0, "key boxes do not fit side by side"
    bx = add_axes(KX0, y_box, full, BOX_H); bx.axis("off")
    xo = 0.0
    for (t, it), w in zip(specs, nat):
        da, W = key_box(t, it, BOX_H, min_w=w + extra)
        bx.add_artist(AnnotationBbox(da, (0.0, 0.5), xycoords="axes fraction", xybox=(xo, 0),
                                     boxcoords="offset points", box_alignment=(0.0, 0.5),
                                     frameon=False, pad=0))
        xo += W + bgap

    name = "dataset_size_by_application_" + cls.lower().replace("/", "_").replace(" ", "_")
    for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 300})) if save else ():
        fig.savefig(FIGURES / f"{name}.{ext}", **kw)
    plt.close(fig)
    print(f"{'Saved' if save else 'Tried'} {name}: {len(recs)} studies, icons {chip:.1f} pt "
          f"({mult or ICON_MULT}x), panels {'/'.join(f'{h:.0f}' for h in heights)} pt, {n_lead} leaders, "
          f"max sideways shift {max_shift:.2f} yr; {n_bad} label clashes, {n_chip} icon clashes")
    return n_bad, n_chip

def b_r_key():
    return 0.40 * KEY_CHIP

if __name__ == "__main__":
    if len(sys.argv) > 1:                         # sweep icon sizes without saving
        for mult in map(float, sys.argv[1:]):
            for cls in M.CLASSES:
                render(cls, save=False, mult=mult)
        sys.exit()
    for cls in M.CLASSES:
        render(cls)
