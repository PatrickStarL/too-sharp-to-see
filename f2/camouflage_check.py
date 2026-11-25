"""Signal x camouflage: is the letter missed because it is weak, or because it is disguised as scene?

Uses the overlay-wide family: the same overlay amplitudes (method_overlay_wide.AMPS_WIDE), redrawn
with img2img at increasing strength (0 = plain overlay-wide). Redrawing turns the dark letter into
scene content, so strength is a camouflage knob at fixed input contrast.

Per image
  signal      tm_margin (visibility.py) and ideal_v (demo/ideal_observer.py)
  camouflage  tex_gap (visibility.py, texture) and sem_gap / feat_gap (semantic.py, CLIP); low = disguised
  Qwen        bias-calibrated correct, native and 32 px views

Outputs (out/camouflage/)
  sheet_<scene>_<letter>.png  rows = redraw strength, columns = amplitude; title shows signal,
                              sem_gap and Qwen answers. Which cells look like an illusion?
  heatmaps.png                amplitude x strength: median signal, median sem_gap, Qwen accuracy
  images.csv                  everything per image
Printed: logistic fits of Qwen correct on signal alone vs signal + camouflage (LR test).

Usage: python camouflage_check.py   (needs data/f2/<method>/ images and out/<method>/semantic.csv)
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.stats import chi2

from common import DATA, LETTER_FRAC, QC_OUT
from method_overlay_wide import AMPS_WIDE
from qc_report import load_eval

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
from ideal_observer import visibility  # noqa: E402

STRENGTHS = [0.0, 0.4, 0.55, 0.7, 0.85]
GUESS = 0.25
SHEETS = [("village", "R", 0), ("forest", "A", 0), ("snow", "K", 1)]


def method_for(s):
    return "overlay-wide_sd15" if s == 0 else f"overlay-wide-i2i{s:g}_sd15"


def load():
    rows = []
    for s in STRENGTHS:
        m = method_for(s)
        if not (QC_OUT / m / "semantic.csv").exists():
            print(f"  skip {m}: no semantic.csv")
            continue
        met = {r["file"]: r for r in csv.DictReader(open(QC_OUT / m / "metrics.csv"))}
        sem = {r["file"]: r for r in csv.DictReader(open(QC_OUT / m / "semantic.csv"))}
        ev = {}
        for e in load_eval(m):
            ev.setdefault(e["file"], {})[e["view"]] = e["correct"]
        for f, r in met.items():
            path = DATA / m / f
            rows.append(dict(method=m, strength=s, file=f, path=path, scene=r["scene"], letter=r["letter"],
                             seed=int(r["seed"]), level=int(r["level"]), amp=float(r["param"]),
                             tm_margin=float(r["tm_margin"]), tex_gap=float(r["tex_gap"]),
                             lp_signal=float(r["lp_signal"]),
                             ideal_v=visibility(Image.open(path), r["letter"], LETTER_FRAC)["v"],
                             sem_gap=float(sem[f]["sem_gap"]), feat_gap=float(sem[f]["feat_gap"]),
                             native=ev[f]["native"], px32=ev[f]["32px"]))
        print(f"  {m}: {len(met)} images", flush=True)
    return rows


def sheets(rows, out):
    have = sorted({r["strength"] for r in rows})
    for scene, letter, seed in SHEETS:
        fig, axes = plt.subplots(len(have), len(AMPS_WIDE), figsize=(len(AMPS_WIDE) * 1.7, len(have) * 1.95))
        for i, s in enumerate(have):
            for j in range(len(AMPS_WIDE)):
                r = next(r for r in rows if r["strength"] == s and r["scene"] == scene and r["letter"] == letter
                         and r["seed"] == seed and r["level"] == j)
                ax = axes[i, j]
                ax.imshow(Image.open(r["path"]).resize((192, 192), Image.LANCZOS))
                ax.set_xticks([])
                ax.set_yticks([])
                mk = lambda c: "✓" if c else "·"   # noqa: E731
                ax.set_title(f"v {r['ideal_v']:.2f}  sem {r['sem_gap']:+.1f}\nQwen nat {mk(r['native'])} 32 {mk(r['px32'])}",
                             fontsize=6.5, pad=2)
                if j == 0:
                    ax.set_ylabel(f"redraw {s:g}", fontsize=8)
                if i == len(have) - 1:
                    ax.set_xlabel(f"amp {AMPS_WIDE[j]:g}", fontsize=8)
        fig.suptitle(f"{scene}, letter {letter}, seed {seed}: overlay amplitude (columns) x img2img strength (rows)\n"
                     f"v = ideal-observer signal, sem = sem_gap (CLIP; ~0 = inside of letter still reads as scene)",
                     fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(out / f"sheet_{scene}_{letter}.png", dpi=110)
        plt.close(fig)


def heatmaps(rows, out):
    have = sorted({r["strength"] for r in rows})
    panels = [("ideal_v", "signal: ideal_v (median)", "viridis", np.median),
              ("sem_gap", "camouflage: sem_gap (median, low = disguised)", "magma_r", np.median),
              ("native", "Qwen accuracy, native", "Blues", np.mean),
              ("px32", "Qwen accuracy, 32 px", "Blues", np.mean)]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4))
    for ax, (key, title, cmap, agg) in zip(axes, panels):
        g = np.array([[agg([r[key] for r in rows if r["strength"] == s and r["level"] == j])
                       for j in range(1, len(AMPS_WIDE))] for s in have])
        kw = dict(vmin=0, vmax=1) if key in ("native", "px32") else {}
        im = ax.imshow(g, cmap=cmap, aspect="auto", **kw)
        for (i, j), v in np.ndenumerate(g):
            ax.text(j, i, f"{v:.2f}" if abs(v) < 10 else f"{v:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if im.norm(v) > 0.6 else "black")
        ax.set_xticks(range(len(AMPS_WIDE) - 1), [f"{a:g}" for a in AMPS_WIDE[1:]], fontsize=7)
        ax.set_yticks(range(len(have)), [f"{s:g}" for s in have], fontsize=7)
        ax.set(xlabel="overlay amplitude", title=title)
        ax.title.set_fontsize(8.5)
    axes[0].set_ylabel("img2img redraw strength")
    fig.tight_layout()
    fig.savefig(out / "heatmaps.png", dpi=120)
    plt.close(fig)


def nll(theta, X, y):
    p = GUESS + (1 - GUESS) / (1 + np.exp(-(theta[0] + X @ theta[1:])))
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit(rows, cols, view):
    X = np.array([[r[c] for c in cols] for r in rows], float)
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    y = np.array([r[view] for r in rows], float)
    f = minimize(nll, np.zeros(len(cols) + 1), args=(X, y), method="BFGS")
    return f.fun, f.x[1:]


def main():
    out = QC_OUT / "camouflage"
    out.mkdir(parents=True, exist_ok=True)
    rows = load()
    with open(out / "images.csv", "w", newline="") as fh:
        cols = [k for k in rows[0] if k != "path"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    sheets(rows, out)
    heatmaps(rows, out)

    data = [r for r in rows if r["level"] > 0]
    print(f"\n{len(data)} images with a letter. Does camouflage predict Qwen beyond signal? "
          f"(standardized slopes; LR test of adding the camouflage term)")
    for view in ("native", "px32"):
        for sig in ("tm_margin", "ideal_v"):
            n0, b0 = fit(data, [sig], view)
            for camo in ("tex_gap", "sem_gap", "feat_gap"):
                n1, b1 = fit(data, [sig, camo], view)
                lr = 2 * (n0 - n1)
                print(f"  {view:6s} {sig:9s} alone {b0[0]:+.2f} | + {camo:8s}: signal {b1[0]:+.2f}  camo {b1[1]:+.2f}  "
                      f"LR {lr:5.1f}  p {chi2.sf(lr, 1):.4f}")
    print("saved", out)


if __name__ == "__main__":
    main()
