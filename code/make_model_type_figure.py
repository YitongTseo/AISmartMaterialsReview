#!/usr/bin/env python3
"""Dataset size by model type, as a grouped ridgeline.

Rows are model types, grouped into three blocks (classical, neural networks, search
& optimisation). Each ridge is a kernel density over log10(dataset size) with the
studies scattered inside it; ridge height scales with sqrt(number of studies) and a
tick marks the median. Blocks carry a hue and rows step light to dark within it.

Reads   dataset_sizes.csv (repository root); the model_type column sets the row
Writes  figures/dataset_size_by_model_type.{png,pdf,svg}

Run     python code/make_model_type_figure.py
"""
import colorsys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, LinearSegmentedColormap

from survey import TABLE, FIGURES

matplotlib.rcParams["pdf.fonttype"] = 42      # editable text in Illustrator
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["svg.fonttype"] = "none"
OUT_DPI = 600

# ---------------------------------------------------------------- grouping --
# Blocks are drawn top to bottom in this order, and rows appear in the order
# written here. A row with no studies is left out.
BLOCKS = [
    ("Classical", "#eb6834",
     ["Linear & kernel methods", "Tree ensembles", "Gaussian processes"]),
    ("Neural networks", "#2a78d6",
     ["Dense neural networks", "Recurrent networks", "Convolutional networks",
      "Graph neural networks", "Generative models", "Transformers & LLMs"]),
    ("Search & optimisation", "#1baf7a",
     ["Bayesian optimisation", "Evolutionary search",
      "Differentiable design", "Reinforcement learning"]),
]

T = dict(surface="#fcfcfb", ink="#0b0b0b", soft="#52514e", muted="#9a9994",
         grid="#e6e5e1", lo=1.34, hi=0.74, fill_lo=0.90, fill_hi=0.26)

XMIN, XMAX = 7.0, 9e6
LX0 = np.log10(XMIN)
RIDGE_MAX = 1.05
ROW_FS, BLOCK_FS, TICK_FS, AXIS_FS, NOTE_FS = 15, 21, 15, 17, 9.5
MIN_N_RIDGE = 3


# -------------------------------------------------------------------- KDE --
def kde(samples: np.ndarray, grid: np.ndarray, bw: float) -> np.ndarray:
    """Plain Gaussian KDE."""
    d = (grid[:, None] - samples[None, :]) / bw
    return np.exp(-0.5 * d * d).sum(axis=1) / (len(samples) * bw * np.sqrt(2 * np.pi))


def bandwidth(samples: np.ndarray) -> float:
    """Silverman, floored so small-n rows don't produce spiky nonsense."""
    n = len(samples)
    sd = samples.std(ddof=1) if n > 1 else 0.0
    iqr = np.subtract(*np.percentile(samples, [75, 25]))
    spread = min(sd, iqr / 1.349) if iqr > 0 else sd
    h = 0.9 * spread * n ** (-0.2) if spread > 0 else 0.0
    return float(np.clip(h, 0.14, 0.40))


# ------------------------------------------------------------ colour utils --
def luminance(rgb):
    c = np.array(to_rgb(rgb), dtype=float)
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])


def contrast(a, b):
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def ensure_contrast(rgb, surface, target):
    """Walk lightness away from the surface until the ratio clears target."""
    h, l, s = colorsys.rgb_to_hls(*rgb)
    step = -0.02 if luminance(surface) > 0.4 else 0.02
    for _ in range(60):
        if contrast(colorsys.hls_to_rgb(h, l, s), surface) >= target:
            break
        l = float(np.clip(l + step, 0.05, 0.95))
    return colorsys.hls_to_rgb(h, l, s)


def shades(base_hex, k):
    """k steps of one hue, light -> dark, each clearing 3:1 on the surface."""
    h, l, s = colorsys.rgb_to_hls(*to_rgb(base_hex))
    factors = [1.0] if k == 1 else np.linspace(T["lo"], T["hi"], k)
    out = []
    for f in factors:
        rgb = colorsys.hls_to_rgb(h, float(np.clip(l * f, 0.10, 0.86)), s)
        out.append(ensure_contrast(rgb, T["surface"], 3.0))
    return out


def mix(rgb, surface, amount):
    s = np.array(to_rgb(surface))
    return tuple(np.array(rgb) * (1 - amount) + s * amount)


# ------------------------------------------------------------------ figure --
def build(df, order, counts, row_colour, blocks_spans, subtitle=None):
    n_rows = len(order)
    fig_w, row_in = 12.0, 0.60
    left_in, right_in, bottom_in = 3.85, 0.48, 1.62
    fig_h = row_in * n_rows + bottom_in + 0.45
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=OUT_DPI)
    fig.patch.set_facecolor(T["surface"]); ax.set_facecolor(T["surface"])
    fig.subplots_adjust(left=left_in / fig_w, right=1 - right_in / fig_w,
                        top=1 - 0.45 / fig_h, bottom=bottom_in / fig_h)
    ax_w_in = fig_w - left_in - right_in

    rng = np.random.default_rng(23)
    # stop the axis at 10^6 when no paper in this subset lies beyond it
    xmax = XMAX if df["dataset_size"].max() > 1e6 else 1.25e6
    grid = np.linspace(LX0, np.log10(xmax), 700)
    nmax = counts.max()

    rows = []
    for i, label in enumerate(order):
        sub = df[df["model_type"] == label]
        vals = sub["logN"].to_numpy()
        h = RIDGE_MAX * np.sqrt(len(vals) / nmax)
        if len(vals) >= MIN_N_RIDGE:
            bw = bandwidth(vals)
            keep = (grid >= vals.min() - 0.6 * bw) & (grid <= vals.max() + 0.6 * bw)
            g = grid[keep]
            d = kde(vals, g, bw); d = d / d.max() * h
        else:
            g, d = np.array([vals.min(), vals.max()]), np.zeros(2)
        rows.append(dict(label=label, sub=sub, vals=vals, h=h, g=g, d=d,
                         colour=row_colour[label]))

    top_y = min(i - r["h"] for i, r in enumerate(rows))

    for i, r in enumerate(rows):
        colour, h, g, d = r["colour"], r["h"], r["g"], r["d"]
        vals, sub = r["vals"], r["sub"]
        z = 10 + i * 6

        if len(vals) >= MIN_N_RIDGE:
            poly = ax.fill_between(10 ** g, i, i - d, facecolor="none",
                                   edgecolor="none", zorder=z)
            cmap = LinearSegmentedColormap.from_list(
                f"r{i}", [mix(colour, T["surface"], T["fill_lo"]),
                          mix(colour, T["surface"], T["fill_hi"])])
            im = ax.imshow(np.linspace(0, 1, 256).reshape(-1, 1), cmap=cmap,
                           extent=[10 ** g[0], 10 ** g[-1], i - h, i],
                           origin="lower", aspect="auto", zorder=z,
                           interpolation="bilinear")
            im.set_clip_path(poly.get_paths()[0], transform=ax.transData)
            ax.plot(10 ** g, i - d, color=colour, lw=1.2, zorder=z + 1,
                    solid_joinstyle="round")
        ax.plot([10 ** g[0], 10 ** g[-1]], [i, i], color=colour, lw=1.2, zorder=z + 1)

        dens_at = np.interp(vals, g, d, left=0.0, right=0.0)
        y = i - dens_at * rng.uniform(0.10, 0.80, len(vals))
        ax.scatter(sub["dataset_size"], y, s=13, marker="o", facecolor=colour,
                   edgecolor=T["surface"], linewidth=0.5, zorder=z + 2, clip_on=False)

        if len(vals) >= MIN_N_RIDGE:              # a median tick would hide a lone dot
            med = 10 ** np.median(vals)
            ax.plot([med, med], [i, i - 0.22 * h - 0.04], color=T["surface"], lw=2.8,
                    zorder=z + 3, solid_capstyle="butt")
            ax.plot([med, med], [i, i - 0.22 * h - 0.04], color=colour, lw=1.4,
                    zorder=z + 4, solid_capstyle="butt")

    # ---- block rules + names, out in the left margin ---------------------
    rule_x = -(left_in - 0.95) / ax_w_in
    for name, base, span in blocks_spans:
        lo, hi = span
        ax.plot([rule_x, rule_x], [lo - 0.30, hi + 0.30],
                transform=ax.get_yaxis_transform(), color=base, lw=3.2,
                clip_on=False, solid_capstyle="round", zorder=300)
        # wrap names that would overrun their block's rule
        if len(name) * BLOCK_FS * 0.56 / 72 > (hi - lo + 0.6) * row_in:
            name = name.replace(" & ", " &\n")
        ax.text(rule_x - 0.12 / ax_w_in, (lo + hi) / 2, name,
                transform=ax.get_yaxis_transform(), rotation=90, ha="right",
                va="center", fontsize=BLOCK_FS, fontweight="bold", color=base,
                linespacing=1.05, multialignment="center", clip_on=False, zorder=300)

    # ------------------------------------------------------------- axes ---
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(order, fontsize=ROW_FS, color=T["ink"])
    ax.set_ylim(top_y - 0.32, n_rows - 0.45)
    ax.invert_yaxis()

    ax.set_xscale("log"); ax.set_xlim(XMIN, xmax)
    decades = [k for k in range(1, 8) if 10 ** k <= xmax * 1.2]
    ax.set_xticks([10 ** k for k in decades])
    ax.set_xticklabels([rf"$10^{{{k}}}$" for k in decades], fontsize=TICK_FS)
    ax.set_xlabel("Dataset size (N training examples)", fontsize=AXIS_FS,
                  color=T["ink"], labelpad=8)
    ax.xaxis.grid(True, which="major", color=T["grid"], lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(T["muted"])
    ax.tick_params(axis="y", length=0, pad=9)
    ax.tick_params(axis="x", colors=T["soft"], length=5)
    fig.text(left_in / fig_w, 0.60 / fig_h,
             "Each dot is one surveyed paper at its reported dataset size, scattered "
             "within its family's distribution.\n"
             "Ridge outline is a kernel density over log₁₀N; ridge height scales with "
             "√(number of papers). Tick marks the median."
             + (f"\n{subtitle}" if subtitle else ""),
             ha="left", va="top", fontsize=NOTE_FS, color=T["muted"], linespacing=1.5)

    FIGURES.mkdir(exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIGURES / f"dataset_size_by_model_type.{ext}",
                    facecolor=T["surface"], dpi=OUT_DPI)
    plt.close(fig)


def main():
    df = pd.read_csv(TABLE)
    df = df[df["dataset_size"] > 0].copy()
    df["logN"] = np.log10(df["dataset_size"])

    counts = df["model_type"].value_counts()
    known = {m for _, _, members in BLOCKS for m in members}
    assert set(counts.index) <= known, f"model_type not in BLOCKS: {set(counts.index) - known}"
    print(f"{len(df)} studies, {counts.size} model types")

    order, row_colour, spans = [], {}, []
    for name, base, members in BLOCKS:
        present = [m for m in members if m in counts.index]
        if not present:
            continue
        print("".join(f"  {name:22s} {m:26s} n={counts[m]}\n" for m in present), end="")
        start = len(order)
        for lab, col in zip(present, shades(base, len(present))):
            row_colour[lab] = col
            order.append(lab)
        spans.append((name, base, (start, len(order) - 1)))
    build(df, order, counts, row_colour, spans,
          subtitle="Restricted to hydrogel and emulsion/colloid papers.")


if __name__ == "__main__":
    main()
