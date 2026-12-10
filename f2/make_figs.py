"""Draft figures for the presentation (CPU only), from the evaluation files in git. -> out/figures/

  curves      E4   graded set: accuracy by level, native vs 32 px, one panel per model (95% Wilson bands)
  thresholds  E4b  graded set: threshold level per model, native vs 32 px (95% CI: scenes resampled)
  f1          E2   F1 noise letters, strength 0.20: token count x detail (2B, 3B; 100 images per cell)
  photo       E3   graded set, levels 3-5 pooled: token count x detail (2B, 3B, 7B; 600 images per cell)
  samebg      E5   formal painted set: the background is the same image at every level, only the letter changes
  rq3         E6   166 strict matched pairs: letter painted on vs disguised as objects, at equal signal
  pairs       E6   example pairs, native and 32 px views (needs data/f2/formal-*)
  overview         README figure: four letter carriers (media/carriers.jpg) + E4 curves with thresholds
Usage (from f2/): python make_figs.py [--bare] [name ...]      default: all
  --bare  no headline or subtitle (the slide carries them); saved as <name>_bare.png
Every figure gets a CSV of the plotted numbers next to it. Native is blue and the 32 px view orange in
every figure. Accuracy is calibrated (per-letter bias removed on letter-free images), as in the reports.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import coco_screen as cs
from common import DATA, FIG_OUT, QC_OUT, REPO

OUT = FIG_OUT
MAIN, PAINT, ILLU = "land2-qsc1024_sdxl", "formal-paint_sd15", "formal-i2i0.7_sd15"
MODELS = [("qwen2vl2b", "Qwen2-VL-2B"), ("qwen25vl3b", "Qwen2.5-VL-3B"), ("qwen2vl7b", "Qwen2-VL-7B")]
FORMAL_OUT = {"qwen2vl2b": QC_OUT / "formal", "qwen25vl3b": QC_OUT / "formal_qwen25vl3b"}

INK, MUTED, GRID, SURFACE, SHADE = "#191919", "#666666", "#e3e3e3", "#ffffff", "#f3f3f3"
COL = {"native": "#257de0", "32px": "#f47230"}            # reference palette slots 1 and 2
LABEL = {"native": "native view (448 px)", "32px": "32 px view"}
SHORT = {"native": "native", "32px": "32 px"}
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd",
                                                "#1757ac", "#0e3d7e"])   # one-hue blue ramp, 100 -> 700
LW, MS = 2.0, 6.5
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.dpi": 200, "legend.frameon": False,
})


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def acc_ci(a):
    a = np.asarray(a)
    lo, hi = wilson(a.sum(), len(a))
    return dict(acc=round(a.mean(), 3), lo=round(lo, 3), hi=round(hi, 3), n=len(a))


def evals(name, tag):
    for t in (tag + "_e2", tag):
        if (QC_OUT / name / f"eval_{t}.csv").exists():
            return cs.load_eval(name, t)
    return None


BARE = "--bare" in sys.argv


def save(fig, name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}{'_bare' if BARE else ''}.png", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    with open(OUT / f"{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(OUT / f"{name}{'_bare' if BARE else ''}.png")


def headline(fig, title, sub):
    if BARE:
        return
    fig.text(0.01, 1.0, title, ha="left", va="bottom", fontsize=14, weight="bold")
    fig.text(0.01, 0.985, sub, ha="left", va="top", fontsize=10, color=MUTED)


def view_legend(fig, y=0.93):
    h = [Line2D([], [], color=COL[v], lw=LW, marker="o", ms=MS, mec=SURFACE, mew=1.5) for v in COL]
    fig.legend(h, [LABEL[v] for v in COL], loc="upper right", ncol=2, bbox_to_anchor=(0.99, y + 0.07),
               fontsize=10, handlelength=2.2)


def chance(ax, y, x_text, ha="right"):
    ax.axhline(y, ls=(0, (2, 3)), color=MUTED, lw=1)
    ax.text(x_text, y - 0.02, f"chance {y:.2f}", color=MUTED, fontsize=9, va="top", ha=ha)


# ------------------------------------------------------------------ E4: curves
def curves():
    rows = []
    models = [(t, m) for t, m in MODELS if evals(MAIN, t)]
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.9), sharey=True)
    for k, (ax, (tag, title)) in enumerate(zip(axes, models)):
        ev = evals(MAIN, tag)
        for v in COL:
            r = [dict(model=title, view=v, level=L, **acc_ci([e["correct"] for e in ev
                                                             if e["view"] == v and e["level"] == L])) for L in range(7)]
            rows += r
            x = np.arange(7)
            ax.fill_between(x, [q["lo"] for q in r], [q["hi"] for q in r], color=COL[v], alpha=0.14, lw=0)
            ax.plot(x, [q["acc"] for q in r], "-o", color=COL[v], lw=LW, ms=MS, mec=SURFACE, mew=1.5)
            ax.text(6.2, r[-1]["acc"], SHORT[v], va="center", fontsize=10, color=INK)   # direct label
        chance(ax, 0.25, 6.0)
        ax.set(title=title, xticks=range(7), xlim=(-0.3, 7.1), ylim=(0, 1), xlabel="level (0 = no letter)")
        ax.title.set_ha("left")
        ax.title.set_position((0, 1))
    axes[0].set_ylabel("accuracy (4-way)")
    headline(fig, "Shrinking the image lets every model see the hidden letter at a weaker level",
             "Graded set: 200 generated scenes x 7 levels (n = 200 per point); shaded = 95% interval")
    view_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "e4_curves", rows)


# ------------------------------------------------------------------ E4b: thresholds
def thresholds():
    src = QC_OUT / "stats" / "thresholds.csv"
    th = {(r["model"], r["view"]): r for r in csv.DictReader(open(src))}
    lv = lambda s: 1 + (float(s) - 1.0) / 0.25          # noqa: E731
    short = {"Qwen2-VL-2B": "2B", "Qwen2.5-VL-3B": "3B", "Qwen2-VL-7B": "7B"}
    models = [m for _, m in MODELS if (short[m], "native") in th]
    XMAX, CAP = 6.75, 6.35
    rows = []
    fig, ax = plt.subplots(figsize=(8, 0.9 + 0.75 * len(models)))
    ax.axvspan(6.0, XMAX, color=SHADE, lw=0)
    ax.text(6.05, -0.5, "beyond the\nstrongest level", fontsize=9, color=MUTED, va="bottom")
    for i, m in enumerate(models):
        y = len(models) - 1 - i
        pts = {}
        for v in COL:
            r = th[(short[m], v)]
            t, lo, hi = lv(r["threshold"]), lv(r["lo"]), lv(r["hi"])
            rows.append(dict(model=m, view=v, threshold_level=round(t, 2), lo=round(lo, 2), hi=round(hi, 2)))
            pts[v] = min(t, CAP)
            if lo < CAP:
                ax.plot([lo, min(hi, XMAX)], [y, y], color=COL[v], lw=LW, alpha=0.45, solid_capstyle="round")
            beyond = t > 6.0
            ax.plot(pts[v], y, marker=">" if beyond else "o", ms=MS + 2, color=COL[v], mec=SURFACE, mew=1.5, zorder=3)
            ax.text(pts[v], y + 0.2, ">6" if beyond else f"{t:.1f}", ha="center", fontsize=10, color=INK)
        ax.plot([pts["32px"], pts["native"]], [y, y], color=MUTED, lw=1, zorder=1)
    ax.set(yticks=range(len(models)), yticklabels=models[::-1], xlim=(1, XMAX), ylim=(-0.6, len(models) - 0.3),
           xticks=range(1, 7), xlabel="threshold level (accuracy 0.625; further left = seen earlier)")
    ax.grid(axis="y", visible=False)
    headline(fig, "The 32 px view needs a weaker letter than the native view",
             "Graded set; bar = 95% interval from resampling the 200 scenes; '>6' = not reached by the strongest level")
    view_legend(fig, y=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    save(fig, "e4b_thresholds", rows)


# ------------------------------------------------------------------ E2 / E3: 2x2 tiles
def tiles(ax, cells, title, cols, rows_lbl, note=None):
    """cells[i][j] = dict(acc, lo, hi); row 0 = 256 tokens (top), column 0 = detail kept."""
    for i in range(2):
        for j in range(2):
            c = cells[i][j]
            ax.add_patch(Rectangle((j + 0.025, 1 - i + 0.025), 0.95, 0.95, color=SEQ(c["acc"]), lw=0))
            tc = SURFACE if c["acc"] >= 0.55 else INK
            ax.text(j + 0.5, 1 - i + 0.57, f"{c['acc']:.2f}", ha="center", va="center", fontsize=21, weight="bold",
                    color=tc)
            ax.text(j + 0.5, 1 - i + 0.3, f"[{c['lo']:.2f}, {c['hi']:.2f}]", ha="center", va="center", fontsize=9,
                    color=tc)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_aspect("equal")
    ax.set_xticks([0.5, 1.5], cols, fontsize=10)
    ax.set_yticks([1.5, 0.5], rows_lbl, fontsize=10)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", pad=36)
    if note:
        ax.text(0, -0.08, note, transform=ax.transAxes, fontsize=9, color=MUTED, va="top")


def f1():
    runs = [("Qwen2-VL-2B", REPO / "f1" / "out" / "2x2_n100" / "results_2x2.csv"),
            ("Qwen2.5-VL-3B", REPO / "f1" / "out" / "2x2_n100_3b" / "results_2x2.csv")]
    runs = [(m, f) for m, f in runs if f.exists()]
    layout = [["A", "B"], ["D", "C"]]   # A 448 full, B 448 low-pass, D 112 full (nearest), C 112 low-pass
    rows = []
    fig, axes = plt.subplots(1, len(runs), figsize=(4.4 * len(runs), 4.4))
    for ax, (m, f) in zip(np.atleast_1d(axes), runs):
        res = [r for r in csv.DictReader(open(f)) if abs(float(r["strength"]) - 0.20) < 1e-9]
        cells = [[None, None], [None, None]]
        for i in range(2):
            for j in range(2):
                hit = [int(r["pred_cal"]) == int(r["target"]) for r in res if r["cond"].startswith(layout[i][j])]
                cells[i][j] = acc_ci(hit)
                rows.append(dict(model=m, cond=layout[i][j], tokens=(256, 16)[i], detail=("kept", "removed")[j],
                                 **cells[i][j]))
        tiles(ax, cells, m, ["detail kept\n(full spectrum)", "detail removed\n(low-pass)"],
              ["256 tokens\n(448 px)", "16 tokens\n(112 px)"])
    headline(fig, "Noise letters: what matters, fewer tokens or less detail?",
             "F1 procedural letters, strength 0.20, 10-way choice (chance 0.10), 100 images per cell; "
             "[ ] = 95% interval")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "e2_2x2_f1", rows)


def photo():
    layout = [["112px", "32px"], ["112px_16tok", "32px_16tok"]]
    models = [(t, m) for t, m in MODELS if (QC_OUT / MAIN / f"eval_{t}_e2.csv").exists()]
    rows = []
    fig, axes = plt.subplots(1, len(models), figsize=(4.4 * len(models), 4.6))
    for ax, (tag, m) in zip(axes, models):
        ev = [e for e in cs.load_eval(MAIN, tag + "_e2") if e["level"] in (3, 4, 5)]
        cells = [[acc_ci([e["correct"] for e in ev if e["view"] == layout[i][j]]) for j in range(2)] for i in range(2)]
        nat = acc_ci([e["correct"] for e in ev if e["view"] == "native"])
        for i in range(2):
            for j in range(2):
                rows.append(dict(model=m, view=layout[i][j], tokens=(256, 16)[i], detail=("kept", "removed")[j],
                                 **cells[i][j]))
        rows.append(dict(model=m, view="native", tokens=256, detail="full", **nat))
        tiles(ax, cells, m, ["detail kept\n(112 px content)", "detail removed\n(32 px content)"],
              ["256 tokens\n(448 px input)", "16 tokens\n(112 px input)"],
              note=f"native view (448 px, full detail): {nat['acc']:.2f}")
    headline(fig, "Generated scenes: removing detail helps; the token count matters little",
             "Graded set, levels 3-5 pooled, 4-way choice (chance 0.25), 600 images per cell; [ ] = 95% interval")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "e3_2x2_photo", rows)


# ------------------------------------------------------------------ E5: same background
def samebg(scene="forest", letter="A", seed=0, show=(0, 2, 4, 6)):
    from PIL import Image
    models = [(t, m) for t, m in MODELS if cs.load_eval(PAINT, t)]
    have_img = (DATA / PAINT).exists()
    rows = []
    fig = plt.figure(figsize=(4.4 * len(models), 6.6 if have_img else 3.9))
    gs = fig.add_gridspec(2 if have_img else 1, len(show) if have_img else len(models),
                          height_ratios=[1, 1.45] if have_img else None)
    if have_img:
        for k, L in enumerate(show):
            a = fig.add_subplot(gs[0, k])
            a.imshow(Image.open(DATA / PAINT / f"{scene}_{letter}_k{seed}_L{L}.png").convert("RGB"))
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
            for s in a.spines.values():
                s.set_visible(False)
            a.set_title(f"level {L}", fontsize=10, weight="normal", color=MUTED)
        sub = gs[1, :].subgridspec(1, len(models), wspace=0.08)
        axes = [fig.add_subplot(sub[0, i]) for i in range(len(models))]
    else:
        axes = [fig.add_subplot(gs[0, i]) for i in range(len(models))]
    for k, (ax, (tag, m)) in enumerate(zip(axes, models)):
        ev = cs.load_eval(PAINT, tag)
        amps = sorted({(e["level"], float(e["param"])) for e in ev})
        for v in COL:
            r = [dict(model=m, view=v, level=L, amp=amp, **acc_ci([e["correct"] for e in ev
                                                                   if e["view"] == v and e["level"] == L]))
                 for L, amp in amps]
            rows += r
            x = [q["level"] for q in r]
            ax.fill_between(x, [q["lo"] for q in r], [q["hi"] for q in r], color=COL[v], alpha=0.14, lw=0)
            ax.plot(x, [q["acc"] for q in r], "-o", color=COL[v], lw=LW, ms=MS, mec=SURFACE, mew=1.5)
            if k == 0:   # direct labels at level 3: 32 px above-left, native below-right
                up = v == "32px"
                ax.text(2.85 if up else 3.15, r[3]["acc"] + (0.04 if up else -0.04), SHORT[v], fontsize=10,
                        color=INK, ha="right" if up else "left", va="bottom" if up else "top")
        chance(ax, 0.25, 6.2)
        ax.set(title=m, ylim=(0, 1), xlim=(-0.3, 6.3), xticks=[L for L, _ in amps],
               xticklabels=[f"{L}\n{a:.2f}" for L, a in amps], xlabel="level / letter amplitude")
        ax.title.set_ha("left")
        ax.title.set_position((0, 1))
        if k:
            ax.tick_params(labelleft=False)
    axes[0].set_ylabel("accuracy (4-way)")
    headline(fig, "Same background, only the letter changes: the 32 px view still wins",
             "Formal painted set: a dark letter painted onto one fixed image at 7 amplitudes "
             f"(20 scenes x 10 letters, n = 200 per point); top: {scene}, letter {letter}")
    view_legend(fig, y=0.9 if have_img else 0.93)
    fig.tight_layout(rect=(0, 0, 1, 0.92 if have_img else 0.9))
    save(fig, "e5_same_background", rows)


# ------------------------------------------------------------------ E6: painted vs disguised
def strict_pairs(tag):
    f = FORMAL_OUT.get(tag, QC_OUT / "none") / "strict_pairs.csv"
    return list(csv.DictReader(open(f))) if f.exists() else None


def rq3():
    models = [(t, m) for t, m in MODELS if strict_pairs(t)]
    rows = []
    fig, axes = plt.subplots(1, len(models), figsize=(4.4 * len(models), 4.0), sharey=True)
    w = 0.36
    for k, (ax, (tag, m)) in enumerate(zip(axes, models)):
        sp = strict_pairs(tag)
        for j, cond in enumerate(("paint", "illusion")):
            for d, (v, col) in enumerate((("native", "native"), ("32px", "px32"))):
                c = acc_ci([int(r[f"{cond}_{col}"]) for r in sp])
                rows.append(dict(model=m, letter=("painted on", "disguised as objects")[j], view=v, **c))
                x = j + (d - 0.5) * w
                ax.bar(x, c["acc"], w, color=COL[v], edgecolor=SURFACE, lw=1.5, zorder=2)
                ax.errorbar(x, c["acc"], yerr=[[c["acc"] - c["lo"]], [c["hi"] - c["acc"]]], color=INK, lw=1,
                            capsize=0, zorder=3)
                ax.text(x, c["hi"] + 0.02, f"{c['acc']:.2f}", ha="center", fontsize=10)
        chance(ax, 0.25, 1.98)
        ax.set(title=m, xticks=[0, 1], xticklabels=["painted on", "disguised\nas objects"], ylim=(0, 1.08),
               xlim=(-0.55, 2.0))
        ax.title.set_ha("left")
        ax.title.set_position((0, 1))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("accuracy (4-way)")
    headline(fig, "At equal signal, a letter disguised as objects is much harder, even at 32 px",
             f"Formal set, {len(strict_pairs(models[0][0]))} matched pairs (same forest scene, letter and seed; "
             "nearly equal ideal-observer signal); bar = 95% interval")
    view_legend(fig, y=0.9)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save(fig, "e6_rq3", rows)


def pairs(n=5):
    """The strict pairs with the strongest disguised letter, one per letter; native and 32 px views."""
    from PIL import Image
    if not ((DATA / PAINT).exists() and (DATA / ILLU).exists()):
        print("pairs: needs data/f2/formal-paint_sd15 and formal-i2i0.7_sd15")
        return
    sp = {t: {(r["paint_file"], r["illusion_file"]): r for r in strict_pairs(t)} for t, _ in MODELS if strict_pairs(t)}
    base = sp["qwen2vl2b"]
    best = {}
    for key, r in base.items():
        if r["letter"] not in best or float(r["illusion_v"]) > float(best[r["letter"]][1]["illusion_v"]):
            best[r["letter"]] = (key, r)
    pick = sorted(best.values(), key=lambda kr: -float(kr[1]["illusion_v"]))[:n]

    def view(img, px):
        b = img.resize((448, 448), Image.LANCZOS)
        return b if px is None else b.resize((px, px), Image.BOX).resize((448, 448), Image.BILINEAR)

    short = {"qwen2vl2b": "2B", "qwen25vl3b": "3B"}
    fig, axes = plt.subplots(len(pick), 4, figsize=(9, 2.55 * len(pick)))
    heads = ["painted on\nnative", "painted on\n32 px view", "disguised as objects\nnative",
             "disguised as objects\n32 px view"]
    rows = []
    for i, (key, r) in enumerate(pick):
        imgs = [Image.open(DATA / PAINT / key[0]).convert("RGB"), Image.open(DATA / ILLU / key[1]).convert("RGB")]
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
            marks = "   ".join(f"{short[t]} {'✓' if sp[t][key][f'{cond}_{col}'] == '1' else '✗'}" for t in sp)
            ax.set_xlabel(marks, fontsize=10)
        axes[i, 0].set_ylabel(f"letter {r['letter']}", fontsize=11)
        rows.append(dict(letter=r["letter"], paint_file=key[0], illusion_file=key[1], paint_v=r["paint_v"],
                         illusion_v=r["illusion_v"], **{f"{short[t]}_{c}_{v}": sp[t][key][f"{c}_{v}"]
                                                        for t in sp for c in ("paint", "illusion")
                                                        for v in ("native", "px32")}))
    fig.suptitle("Matched pairs: same scene, letter, seed and signal strength (strongest disguised letter of each)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "e6_pairs.jpg", dpi=110, bbox_inches="tight", pil_kwargs=dict(quality=88))
    plt.close(fig)
    with open(OUT / "e6_pairs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(OUT / "e6_pairs.jpg")


# ------------------------------------------------------------------ yardstick: pixel observer vs models
def yardstick():
    """Graded set: the template observer (10-way, f1/ideal_observer.py: v > 0) vs the models, by level."""
    v = {}
    for r in csv.DictReader(open(QC_OUT / MAIN / "scores.csv")):
        v.setdefault(int(r["level"]), []).append(float(r["v"]) > 0)
    acc = {}
    for tag, m in MODELS:
        ev = evals(MAIN, tag)
        for e in ev:
            if e["view"] in COL:
                acc.setdefault((e["view"], e["level"]), {}).setdefault(m, []).append(e["correct"])
    x = np.arange(7)
    rows = [dict(series="pixel observer (10-way)", level=L, acc=round(np.mean(v[L]), 3), lo="", hi="") for L in x]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for view in COL:
        per = np.array([[np.mean(acc[(view, L)][m]) for m in acc[(view, L)]] for L in x])   # levels x models
        ax.fill_between(x, per.min(1), per.max(1), color=COL[view], alpha=0.16, lw=0)
        ax.plot(x, per.mean(1), "-o", color=COL[view], lw=LW, ms=MS, mec=SURFACE, mew=1.5)
        ax.text(6.2, per.mean(1)[-1], f"{SHORT[view]}\n(3 models)", va="center", fontsize=10)
        rows += [dict(series=f"{view}, mean of 3 models", level=L, acc=round(per.mean(1)[L], 3),
                      lo=round(per.min(1)[L], 3), hi=round(per.max(1)[L], 3)) for L in x]
    iv = [np.mean(v[L]) for L in x]
    ax.plot(x, iv, "-s", color=INK, lw=LW, ms=MS, mec=SURFACE, mew=1.5)
    ax.text(6.2, iv[-1] + 0.03, "pixel\nobserver", va="center", fontsize=10)
    chance(ax, 0.25, 6.0)
    ax.set(xticks=x, xlim=(-0.3, 7.4), ylim=(0, 1.04), xlabel="level (0 = no letter)", ylabel="accuracy")
    headline(fig, "The letter is in the pixels long before the models see it",
             "Graded set (n = 200 per level). Pixel observer: 10-way template match; models: 4-way; band = range over 3 models")
    fig.tight_layout(rect=(0, 0, 1, 0.9 if not BARE else 1))
    save(fig, "yardstick", rows)


# ------------------------------------------------------------------ icons vs letters (painted, same bases and amplitudes)
def icons():
    import eval_icons
    rows = []
    models = [(t, m) for t, m in MODELS if (QC_OUT / "icons-paint_sd15" / f"eval_{t}.csv").exists()]
    fig, axes = plt.subplots(1, len(models), figsize=(4.4 * len(models), 4.0), sharey=True)
    axes = np.atleast_1d(axes)
    for k, (ax, (tag, m)) in enumerate(zip(axes, models)):
        sets = {"letters": cs.load_eval(PAINT, tag), "icons": eval_icons.load_icons("icons-paint_sd15", tag)}
        for kind, ev in sets.items():
            if not ev:
                continue
            for v in COL:
                r = [dict(model=m, hidden=kind, view=v, level=L,
                          **acc_ci([e["correct"] for e in ev if e["view"] == v and e["level"] == L])) for L in range(7)]
                rows += r
                ls, mk, mfc = ("-", "o", COL[v]) if kind == "icons" else ((0, (4, 3)), "s", SURFACE)
                ax.plot(range(7), [q["acc"] for q in r], linestyle=ls, marker=mk, color=COL[v], lw=LW, ms=MS,
                        mfc=mfc, mec=COL[v], mew=1.5)
                if k == len(models) - 1:
                    ax.text(6.2, r[-1]["acc"], f"{kind}, {SHORT[v]}", va="center", fontsize=9)
        chance(ax, 0.25, 4.0)
        ax.set(title=m, xticks=range(7), xlim=(-0.3, 8.6 if k == len(models) - 1 else 6.3), ylim=(0, 1.04),
               xlabel="level (overlay amplitude)")
        ax.title.set_ha("left")
        ax.title.set_position((0, 1))
    axes[0].set_ylabel("accuracy (4-way)")
    from matplotlib.lines import Line2D as L2
    h = [L2([], [], color=MUTED, lw=LW, marker="o", ms=MS), L2([], [], color=MUTED, lw=LW, ls=(0, (4, 3)), marker="s",
                                                              ms=MS, mfc=SURFACE)]
    fig.legend(h, ["icons (solid)", "letters (dashed)"], loc="upper left", ncol=2, bbox_to_anchor=(0.01, 1.0 if BARE else 0.93),
               fontsize=10)
    view_legend(fig, y=0.93 if not BARE else 1.0)
    headline(fig, "Hidden icons: shrinking helps, but icons are harder than letters",
             "Painted on the same 20 scenes at the same 7 amplitudes; 200 images per point; calibrated")
    fig.tight_layout(rect=(0, 0, 1, 0.9 if not BARE else 0.93))
    save(fig, "icons", rows)


# ------------------------------------------------------------------ README overview
def overview():
    """Top: four of the five letter carriers, native and 32 px view (media/carriers.jpg, from the report; the
    structure set is left out because the licence of its source photos is not confirmed).
    Bottom: graded-set accuracy by level with the fitted thresholds (from e4_curves.csv, stats/thresholds.csv)."""
    acc = list(csv.DictReader(open(OUT / "e4_curves.csv")))
    th = {(r["model"], r["view"]): 1 + (float(r["threshold"]) - 1.0) / 0.25
          for r in csv.DictReader(open(QC_OUT / "stats" / "thresholds.csv"))}
    short = {"Qwen2-VL-2B": "2B", "Qwen2.5-VL-3B": "3B", "Qwen2-VL-7B": "7B"}
    fig = plt.figure(figsize=(12, 7.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[3.9, 2.5], hspace=0.3, wspace=0.08,
                          left=0.06, right=0.99, top=0.9, bottom=0.13)
    ax = fig.add_subplot(gs[0, :])
    img = plt.imread(OUT / "media" / "carriers.jpg")
    ax.imshow(img)
    ax.set_axis_off()
    h, w = img.shape[:2]
    cell = (w + 8) / 4
    for i, name in enumerate(["noise (F1)", "painted", "disguised", "graded"]):
        ax.text(i * cell + (cell - 8) / 2, -12, name, ha="center", va="bottom", fontsize=11, weight="bold")
    for j, name in enumerate(["native", "32 px view"]):
        ax.text(-14, (j + 0.5) * h / 2, name, ha="right", va="center", fontsize=11, rotation=90,
                color=COL["native" if j == 0 else "32px"], weight="bold")
    rows = []
    for k, (_, title) in enumerate(MODELS):
        a = fig.add_subplot(gs[1, k])
        for v in COL:
            r = [q for q in acc if q["model"] == title and q["view"] == v]
            x = np.array([int(q["level"]) for q in r])
            a.fill_between(x, [float(q["lo"]) for q in r], [float(q["hi"]) for q in r], color=COL[v], alpha=0.14, lw=0)
            a.plot(x, [float(q["acc"]) for q in r], "-o", color=COL[v], lw=LW, ms=5, mec=SURFACE, mew=1.2)
            t = th[(short[title], v)]
            rows.append(dict(model=title, view=v, threshold_level=round(t, 2)))
            if t <= 6:
                a.plot([t, t], [0, 0.625], ls=(0, (2, 2)), color=COL[v], lw=1.2)
        a.axhline(0.625, ls=(0, (2, 3)), color=MUTED, lw=1)
        tn, t32 = th[(short[title], "native")], th[(short[title], "32px")]
        a.set_title(f"{title}   threshold {'>6' if tn > 6 else f'{tn:.1f}'} → {t32:.1f}", fontsize=10.5)
        a.title.set_ha("left")
        a.title.set_position((0, 1))
        a.set(xticks=range(7), xlim=(-0.3, 6.3), ylim=(0, 1), xlabel="letter strength level (0 = no letter)")
        if k:
            a.tick_params(labelleft=False)
    fig.axes[1].set_ylabel("4-way accuracy")
    fig.axes[1].text(0.1, 0.645, "threshold 0.625", fontsize=9, color=MUTED)
    headline(fig, "Too sharp to see: shrinking the image to 32 px and enlarging it back reveals the hidden letter",
             "Top: four kinds of hidden letters, native and 32 px view. Bottom: graded set, 200 scenes per level, "
             "shaded = 95% interval")
    h = [Line2D([], [], color=COL[v], lw=LW, marker="o", ms=5, mec=SURFACE, mew=1.2) for v in COL]
    fig.legend(h, [LABEL[v] for v in COL], loc="lower center", ncol=2, bbox_to_anchor=(0.52, -0.01), fontsize=10)
    save(fig, "overview", rows)


FIGS = {"curves": curves, "thresholds": thresholds, "f1": f1, "photo": photo, "samebg": samebg, "rq3": rq3,
        "pairs": pairs, "yardstick": yardstick, "icons": icons, "overview": overview}

if __name__ == "__main__":
    for name in [a for a in sys.argv[1:] if a != "--bare"] or FIGS:
        FIGS[name]()
