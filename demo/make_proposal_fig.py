"""Compact preliminary-results figure for the 2-page proposal.

Panels: (a) hidden-letter stimuli at three strengths, native vs. 16 px view;
(b) accuracy vs. strength (Qwen2-VL-2B native / 16 px, Claude native);
(c) accuracy vs. viewing scale, hidden letter vs. clean small letter;
(d) hybrid images: which frequency layer the model reports.
Reads demo/out/results.csv and demo/out/blind2/.
Usage: python make_proposal_fig.py [out.pdf]
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from plot_comparison import claude_acc
from stimuli import hidden_letter, view

HERE = Path(__file__).parent
DATA = HERE / "out"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "proposal" / "fig" / "prelim.pdf"
SCALES = [224, 64, 32, 16]
THUMB_S = [0.08, 0.12, 0.20]

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 5.5,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "font.family": "serif",
    "pdf.fonttype": 42, "axes.linewidth": 0.6, "lines.linewidth": 1.1, "lines.markersize": 3,
})

rows = list(csv.DictReader(open(DATA / "results.csv")))


def acc(task, scale, strength=None):
    sel = [r for r in rows if r["task"] == task and r["scale"] == str(scale)
           and (strength is None or float(r["strength"]) == strength)]
    return np.mean([r["pred"] == r["target"] for r in sel])


def seen(img, px):
    return view(img, px).resize(img.size, Image.BILINEAR)


fig = plt.figure(figsize=(7.0, 1.45))
outer = fig.add_gridspec(1, 4, width_ratios=[1.15, 1, 1, 1], wspace=0.42, left=0.035, right=0.995, bottom=0.22, top=0.87)

# (a) stimuli thumbnails
ga = outer[0].subgridspec(2, 3, wspace=0.05, hspace=0.08)
for c, s in enumerate(THUMB_S):
    img = hidden_letter("R", s, seed=0)
    for r, px in enumerate([224, 16]):
        ax = fig.add_subplot(ga[r, c])
        ax.imshow(seen(img, px))
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.4)
        if r == 0:
            ax.set_title(f"$s$={s:.2f}", pad=2)
        if c == 0:
            ax.set_ylabel(f"{px} px", labelpad=2)
fig.text(0.005, 0.93, "(a)", fontweight="bold")

# (b) accuracy vs strength
ax = fig.add_subplot(outer[1])
strengths = sorted({float(r["strength"]) for r in rows if r["task"] == "hidden"})
ax.plot(strengths, [acc("hidden", 224, s) for s in strengths], "o-", c="tab:blue", label="Qwen2-VL-2B, native")
ax.plot(strengths, [acc("hidden", 16, s) for s in strengths], "o--", c="tab:blue", alpha=0.55, label="Qwen2-VL-2B, 16 px view")
cl = claude_acc(DATA / "blind2", "native")
ax.plot(list(cl), [v[0] for v in cl.values()], "s-", c="tab:orange", label="Claude, native ($n$=3/pt)")
ax.axhline(0.1, ls=":", c="gray", lw=0.8)
ax.set(xlabel="hidden-signal strength $s$", ylabel="accuracy", ylim=(-0.03, 1.05))
ax.legend(loc="upper left", frameon=False, handlelength=1.6)
ax.set_title("(b) hidden letter", loc="left", fontweight="bold")

# (c) accuracy vs viewing scale
ax = fig.add_subplot(outer[2])
x = np.arange(len(SCALES))
ax.plot(x, [acc("hidden", px, 0.20) for px in SCALES], "o-", c="tab:blue", label="hidden letter ($s$=0.2)")
ax.plot(x, [acc("small", px) for px in SCALES], "s-", c="tab:green", label="clean small letter")
ax.axhline(0.1, ls=":", c="gray", lw=0.8)
ax.set_xticks(x, [str(p) for p in SCALES])
ax.set(xlabel="viewing scale (px), coarser $\\rightarrow$", ylim=(-0.03, 1.05))
ax.legend(loc="center left", frameon=False, handlelength=1.6)
ax.set_title("(c) zoom-out trade-off", loc="left", fontweight="bold")

# (d) hybrid: which layer is reported
ax = fig.add_subplot(outer[3])
hyb = [r for r in rows if r["task"] == "hybrid"]
for choice, mk, col in [("high", "o-", "tab:red"), ("low", "s-", "tab:purple")]:
    frac = [np.mean([r["hybrid_choice"] == choice for r in hyb if r["scale"] == str(px)]) for px in SCALES]
    ax.plot(x, frac, mk, c=col, label=f"reports {choice}-freq. letter")
ax.set_xticks(x, [str(p) for p in SCALES])
ax.set(xlabel="viewing scale (px), coarser $\\rightarrow$", ylim=(-0.03, 1.05))
ax.legend(loc="center left", frameon=False, handlelength=1.6)
ax.set_title("(d) hybrid images", loc="left", fontweight="bold")

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
fig.savefig(OUT.with_suffix(".png"), dpi=200)
print(f"saved {OUT}")
