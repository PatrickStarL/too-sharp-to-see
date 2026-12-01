"""Role B: final figures per the team plan (squintVLM 汇报分工.pdf), into out/figs_B/. CPU only.

Reuses slide_figs.py (same colours, fonts, calibration) and does not change it. Differences:
  - model sets follow the plan: E4, E5, E6 use 2B and 3B; E3 and E4b keep 7B (the plan quotes its numbers)
  - E5 and the E6 example pairs read the formal-set JPEGs (formal_jpg.zip), since the PNGs are not local
  - E6 example pairs are picked by eye (see README.md), not by strongest signal
Usage (from f2/): python b_figs.py --jpg E:/824_data/formal_jpg/formal_jpg [--pairs P26 P31 P05 P21]
  ids come from candidates.csv, made by pick_pairs.py (contact sheets, no model answers shown)
"""
import argparse
import csv
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--jpg", required=True, help="folder with formal-paint_sd15/ and formal-i2i0.7_sd15/ (JPEG)")
ap.add_argument("--candidates", default="E:/824_data/b_picks/candidates.csv")
ap.add_argument("--pairs", nargs="+", default=["P26", "P31", "P05", "P21"])
args = ap.parse_args()
sys.argv = sys.argv[:1]                      # slide_figs reads --bare from sys.argv

import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

import slide_figs as sf  # noqa: E402

sf.OUT = sf.QC_OUT / "figs_B"
ALL = sf.MODELS
TWO = [m for m in ALL if m[0] in ("qwen2vl2b", "qwen25vl3b")]
JPG = Path(args.jpg)


class _JpgDir:
    """Stands in for data/f2/<set>/: same file names, .png -> .jpg."""
    def __init__(self, p):
        self.p = p

    def exists(self):
        return self.p.exists()

    def __truediv__(self, f):
        return self.p / (Path(f).stem + ".jpg")


class _JpgRoot:
    def __truediv__(self, name):
        return _JpgDir(JPG / name)


sf.DATA = _JpgRoot()

# ------------------------------------------------------------------ look (B's final pass; numbers unchanged)
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "axes.titlepad": 8})
COL, INK, MUTED, SURFACE = sf.COL, sf.INK, sf.MUTED, sf.SURFACE


def chance(ax, y, x_text, ha="right"):
    """Dotted chance line; label just above it at the panel's right edge (x_text, ha kept for the call signature)."""
    ax.axhline(y, ls=(0, (2, 3)), color=MUTED, lw=1, zorder=1)
    ax.text(0.99, y + 0.012, f"chance {y:.2f}", color=MUTED, fontsize=9, va="bottom", ha="right",
            transform=ax.get_yaxis_transform())   # right edge of the panel, whatever the x range


def view_legend(fig, y=0.93, bars=False):
    """Native / 32 px key, top right under the subtitle; squares for bars, line + dot for lines."""
    if bars:
        h = [Patch(facecolor=COL[v], edgecolor="none") for v in COL]
    else:
        h = [Line2D([], [], color=COL[v], lw=sf.LW, marker="o", ms=sf.MS, mec=SURFACE, mew=1.5) for v in COL]
    fig.legend(h, [sf.LABEL[v] for v in COL], loc="lower right", ncol=2, bbox_to_anchor=(0.99, y),
               fontsize=10, handlelength=1.2 if bars else 2.2, columnspacing=1.6, borderaxespad=0)


sf.chance, sf.view_legend = chance, view_legend   # slide_figs looks these up at call time
_headline = sf.headline


def headline(fig, title, sub):
    """Same as slide_figs, but long subtitles break onto a second line instead of running off the figure."""
    if sub.startswith("Formal painted set"):
        sub = ("Formal painted set: a dark letter painted onto one fixed image at 7 amplitudes\n"
               "20 scenes x 10 letters, n = 200 per point; shaded = 95% interval; top row: forest, letter A")
    _headline(fig, title, sub)


sf.headline = headline


def thresholds():
    """E4b as a dumbbell: 32 px dot -> native dot on one line, 95% intervals as thin whiskers just below."""
    th = {(r["model"], r["view"]): r for r in csv.DictReader(open(sf.QC_OUT / "stats" / "thresholds.csv"))}
    lv = lambda s: 1 + (float(s) - 1.0) / 0.25          # noqa: E731
    short = {"Qwen2-VL-2B": "2B", "Qwen2.5-VL-3B": "3B", "Qwen2-VL-7B": "7B"}
    models = [m for _, m in sf.MODELS if (short[m], "native") in th]
    XMIN, XMAX, CAP = 2.5, 6.9, 6.45
    rows = []
    fig, ax = plt.subplots(figsize=(8, 1.2 + 0.85 * len(models)))
    ax.axvspan(6.0, XMAX, color=sf.SHADE, lw=0, zorder=0)
    ax.text(6.45, len(models) - 0.27, "beyond the\nstrongest level", fontsize=9, color=MUTED, ha="center", va="center")
    for i, m in enumerate(models):
        y = len(models) - 1 - i
        pts = {}
        for v in COL:
            r = th[(short[m], v)]
            t, lo, hi = lv(r["threshold"]), lv(r["lo"]), lv(r["hi"])
            rows.append(dict(model=m, view=v, threshold_level=round(t, 2), lo=round(lo, 2), hi=round(hi, 2)))
            pts[v] = min(t, CAP)
            if lo < CAP:                                       # whisker, offset below the dumbbell
                yw = y - 0.2
                ax.plot([lo, min(hi, XMAX)], [yw, yw], color=COL[v], lw=1.4, solid_capstyle="butt")
                for xe in (lo, hi):
                    if xe < XMAX:
                        ax.plot([xe, xe], [yw - 0.05, yw + 0.05], color=COL[v], lw=1.4)
            beyond = t > 6.0
            ax.plot(pts[v], y, marker=">" if beyond else "o", ms=sf.MS + 3, color=COL[v], mec=SURFACE, mew=1.8,
                    zorder=4)
            ax.text(pts[v], y + 0.17, ">6" if beyond else f"{t:.1f}", ha="center", va="bottom", fontsize=10.5,
                    weight="bold", color=INK)
        ax.plot([pts["32px"], pts["native"]], [y, y], color="#c9c9c9", lw=4, solid_capstyle="round", zorder=2)
    ax.set(yticks=range(len(models)), yticklabels=models[::-1], xlim=(XMIN, XMAX), ylim=(-0.5, len(models)),
           xticks=range(3, 7), xlabel="threshold level (accuracy 0.625; further left = seen earlier)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    sf.headline(fig, "The 32 px view needs a weaker letter than the native view",
                "Graded set; whisker = 95% interval from resampling the 200 scenes; "
                "'>6' = not reached by the strongest level")
    view_legend(fig, y=0.86)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    sf.save(fig, "e4b_thresholds", rows)


def rq3():
    """E6 bars: value printed inside the bar top (clear of the whisker), squares in the legend."""
    models = [(t, m) for t, m in sf.MODELS if sf.strict_pairs(t)]
    rows = []
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4.0), sharey=True)
    w, gap = 0.38, 0.02
    for ax, (tag, m) in zip(axes, models):
        sp = sf.strict_pairs(tag)
        for j, cond in enumerate(("paint", "illusion")):
            for d, (v, col) in enumerate((("native", "native"), ("32px", "px32"))):
                c = sf.acc_ci([int(r[f"{cond}_{col}"]) for r in sp])
                rows.append(dict(model=m, letter=("painted on", "disguised as objects")[j], view=v, **c))
                x = j + (d - 0.5) * (w + gap)
                ax.bar(x, c["acc"], w, color=COL[v], lw=0, zorder=2)
                ax.plot([x, x], [c["lo"], c["hi"]], color=INK, lw=1.1, zorder=3)
                ax.text(x, c["hi"] + 0.015, f"{c['acc']:.2f}", ha="center", va="bottom", fontsize=11,
                        weight="bold", color=INK, zorder=4)
        chance(ax, 0.25, 1.5)
        ax.set(title=m, xticks=[0, 1], xticklabels=["painted on", "disguised\nas objects"], ylim=(0, 1.07),
               xlim=(-0.6, 1.95), yticks=np.arange(0, 1.01, 0.2))
        ax.title.set_ha("left")
        ax.title.set_position((0, 1))
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("accuracy (4-way)")
    sf.headline(fig, "At equal signal, a letter disguised as objects is much harder, even at 32 px",
                f"Formal set, {len(sf.strict_pairs(models[0][0]))} matched pairs (same forest scene, letter and seed;"
                "\nnearly equal ideal-observer signal); black line = 95% interval")
    view_legend(fig, y=0.86, bars=True)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    sf.save(fig, "e6_rq3", rows)


_samebg = sf.samebg


def samebg():
    """E5: slide_figs' layout, with the legend lifted above the sample images' titles."""
    sf.view_legend = lambda fig, y=0.9, bars=False: view_legend(fig, y=0.925, bars=bars)
    try:
        _samebg()
    finally:
        sf.view_legend = view_legend


sf.thresholds, sf.rq3, sf.samebg = thresholds, rq3, samebg


def pairs(ids):
    """E6 example pairs chosen by eye; columns: painted native / 32 px, disguised native / 32 px."""
    cand = {r["id"]: r for r in csv.DictReader(open(args.candidates))}
    sp = {t: {(r["paint_file"], r["illusion_file"]): r for r in sf.strict_pairs(t)} for t, _ in TWO}
    short = {"qwen2vl2b": "2B", "qwen25vl3b": "3B"}
    heads = ["painted on\nnative view", "painted on\n32 px view", "disguised as objects\nnative view",
             "disguised as objects\n32 px view"]

    def view(img, px):
        b = img.resize((448, 448), Image.LANCZOS)
        return b if px is None else b.resize((px, px), Image.BOX).resize((448, 448), Image.BILINEAR)

    fig, axes = plt.subplots(len(ids), 4, figsize=(9, 2.45 * len(ids)), squeeze=False)
    rows = []
    for i, pid in enumerate(ids):
        r = cand[pid]
        key = (r["paint_file"], r["illusion_file"])
        imgs = [Image.open(JPG / sf.PAINT / (Path(key[0]).stem + ".jpg")).convert("RGB"),
                Image.open(JPG / sf.ILLU / (Path(key[1]).stem + ".jpg")).convert("RGB")]
        for j in range(4):
            cond, px, col = ("paint", "illusion")[j // 2], (None, 32)[j % 2], ("native", "px32")[j % 2]
            ax = axes[i, j]
            ax.imshow(view(imgs[j // 2], px))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(heads[j], fontsize=10, weight="normal")
            ax.set_xlabel("   ".join(f"{short[t]} {'✓' if sp[t][key][f'{cond}_{col}'] == '1' else '✗'}"
                                     for t in sp), fontsize=10)
        axes[i, 0].set_ylabel(f"letter {r['letter']}", fontsize=11)
        rows.append(dict(id=pid, letter=r["letter"], paint_file=key[0], illusion_file=key[1], paint_v=r["paint_v"],
                         illusion_v=r["illusion_v"], **{f"{short[t]}_{c}_{v}": sp[t][key][f"{c}_{v}"]
                                                        for t in sp for c in ("paint", "illusion")
                                                        for v in ("native", "px32")}))
    if not sf.BARE:
        fig.suptitle("Matched pairs: same scene, letter, seed and nearly equal signal\n"
                     "✓ / ✗ = model right / wrong (4-way, chance 0.25)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    sf.OUT.mkdir(parents=True, exist_ok=True)
    name = "e6_pairs" + ("_bare" if sf.BARE else "")
    fig.savefig(sf.OUT / f"{name}.png", dpi=150, bbox_inches="tight", facecolor=sf.SURFACE)
    plt.close(fig)
    with open(sf.OUT / "e6_pairs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(sf.OUT / f"{name}.png")


def curves():
    """E4 with two panels: the figure is too narrow for the legend above the plots, so it goes into the
    empty top-left corner of the first panel (levels 0-2 never reach 0.6)."""
    keep = sf.view_legend

    def inside(fig, y=None):
        h = [sf.Line2D([], [], color=sf.COL[v], lw=sf.LW, marker="o", ms=sf.MS, mec=sf.SURFACE, mew=1.5)
             for v in sf.COL]
        fig.axes[0].legend(h, [sf.LABEL[v] for v in sf.COL], loc="upper left", fontsize=10, handlelength=2.2)

    sf.view_legend = inside
    try:
        sf.curves()
    finally:
        sf.view_legend = keep


PLAN = [  # (function, models)
    (curves, TWO),           # E4: two models side by side
    (sf.thresholds, ALL),    # E4b: the plan quotes 7B too
    (sf.f1, None),           # E2: 2B, 3B (fixed inside)
    (sf.photo, ALL),         # E3: the plan says three models agree
    (sf.samebg, TWO),        # E5
    (sf.rq3, TWO),           # E6 bars: 2 models x 2 views x painted / disguised
]

for bare in (False, True):
    sf.BARE = bare
    for fn, models in PLAN:
        sf.MODELS = models or ALL
        fn()
    pairs(args.pairs)
