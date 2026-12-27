"""
Figure: validation accuracy vs Laplace smoothing alpha, Flat NB vs Hierarchical NB
(overlaid line plot). Hierarchical uses the best scale C at each alpha (C printed
next to each marker). Panel (a) genus, panel (b) family (implied by predicted genus).

Usage: python scripts/plot_alpha_grid.py [--flat CSV] [--hier CSV] [--out PREFIX]
Default input : data/results/val_grid_{flat,hier}_gpu.csv
Default output: data/results/fig_alpha_grid.{pdf,png}
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import RES  # noqa: E402

# Validated default categorical slots 1-2 (dataviz reference palette, light mode)
C_FLAT, C_HIER = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def read(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flat", default=RES / "val_grid_flat_gpu.csv")
    ap.add_argument("--hier", default=RES / "val_grid_hier_gpu.csv")
    ap.add_argument("--out", default=RES / "fig_alpha_grid")
    a = ap.parse_args()

    flat = sorted(read(a.flat), key=lambda r: -float(r["alpha"]))
    hier_all = read(a.hier)
    best = {}
    for r in hier_all:  # best C per alpha, chosen by genus accuracy (as in the paper)
        k = float(r["alpha"])
        if k not in best or float(r["genus_acc"]) > float(best[k]["genus_acc"]):
            best[k] = r
    hier = [best[k] for k in sorted(best, reverse=True)]

    scales = [r["scale"] for r in hier]
    same_c = len(set(scales)) == 1
    hier_label = f"Hierarchical NB ($C$={scales[0]})" if same_c else "Hierarchical NB (best $C$ per $\\alpha$)"

    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": GRID,
                         "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), constrained_layout=True)
    for ax, key, title in zip(axes, ["genus_acc", "family_acc"], ["(a) Genus", "(b) Family"]):
        xf = [float(r["alpha"]) for r in flat]; yf = [100 * float(r[key]) for r in flat]
        xh = [float(r["alpha"]) for r in hier]; yh = [100 * float(r[key]) for r in hier]
        ax.plot(xf, yf, color=C_FLAT, lw=2, marker="o", ms=5, mec="white", mew=1.2,
                solid_capstyle="round", label="Flat NB", zorder=3)
        ax.plot(xh, yh, color=C_HIER, lw=2, marker="s", ms=5, mec="white", mew=1.2,
                solid_capstyle="round", label=hier_label, zorder=3)
        # C per alpha goes in the caption (labels on the line collide). Label only two places:
        # the default alpha=1 and each model's best alpha; combine the two series when close.
        ax.set_xscale("log")
        ax.invert_xaxis()  # default alpha=1 on the left, less smoothing to the right
        ax.set_xlabel(r"Laplace smoothing $\alpha$ (log scale)")
        ax.set_title(title, loc="left", fontsize=9.5, color=TEXT, fontweight="bold")
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
        lo, hi = ax.get_ylim()
        close = lambda u, v: abs(u - v) < 0.06 * (hi - lo)  # noqa: E731
        # (1) default alpha = 1 (left edge)
        if close(yf[0], yh[0]):
            ax.annotate(f"$\\alpha$=1: {yf[0]:.1f}% / {yh[0]:.1f}%", (xf[0], min(yf[0], yh[0])),
                        xytext=(8, 0), textcoords="offset points", va="center", fontsize=7.5, color=TEXT)
        else:
            for y, dy in ((yf[0], -13 if yf[0] < yh[0] else 9), (yh[0], 9 if yh[0] > yf[0] else -13)):
                ax.annotate(f"{y:.1f}%", (xf[0], y), xytext=(4, dy), textcoords="offset points",
                            ha="left", fontsize=7.5, color=TEXT)
        # (2) best alpha of each model, by genus accuracy (the selection rule)
        gf = [float(r["genus_acc"]) for r in flat]; gh = [float(r["genus_acc"]) for r in hier]
        bf, bh = gf.index(max(gf)), gh.index(max(gh))
        if close(yf[bf], yh[bh]):
            ax.annotate(f"best: {yf[bf]:.1f}% / {yh[bh]:.1f}%", (xf[bf], max(yf[bf], yh[bh])),
                        xytext=(0, 10), textcoords="offset points", ha="center", fontsize=7.5, color=TEXT)
        else:
            for x, y in ((xf[bf], yf[bf]), (xh[bh], yh[bh])):
                ax.annotate(f"{y:.1f}%", (x, y), xytext=(0, 9), textcoords="offset points",
                            ha="center", fontsize=7.5, color=TEXT)
        ax.margins(y=0.12)
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[0].legend(frameon=False, loc="center right", fontsize=8, labelcolor=TEXT)
    out = Path(a.out)
    fig.savefig(out.with_suffix(".pdf")); fig.savefig(out.with_suffix(".png"), dpi=200)
    print("saved", out.with_suffix(".pdf"), out.with_suffix(".png"))


if __name__ == "__main__":
    main()
