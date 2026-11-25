"""Eye check of the F2 difficulty metrics: do equal metric values look (and score) equally hard?

Candidates
  lp_signal  visibility.py: letter-shaped low-frequency signal, relative to the letter-free base
  tm_margin  visibility.py: 32 px template match, true letter minus best wrong letter
  ideal_v    demo/ideal_observer.py: best template margin over blur levels (no base image needed)

Figures (out/metric_check/)
  grid.png    one block per metric: rows = scenes, columns = evenly spaced metric values. Each cell is
              the image of that scene whose value is closest to the column's. A good metric makes
              every column look equally visible from top to bottom.
  curves.png  Qwen2-VL-2B accuracy (bias-calibrated) against each metric, one line per scene.
              A good metric puts the three scenes on one curve.
Printed: likelihood-ratio test for scene offsets (does scene still matter at equal metric value?).

Usage: python metric_check.py [methods ...]   (needs the images in data/f2/<method>/)
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from common import DATA, LETTER_FRAC, QC_OUT, SCENES
from qc_report import load_eval
from validate_metric import lr_test, wilson

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
from ideal_observer import visibility  # noqa: E402

DEFAULT = ["overlay-wide_sd15", "overlay-inpaint0.5_sd15", "inpaint-blend_sd15", "inpaint-str_sd15"]
METRICS = [("lp_signal", "lp_signal"), ("tm_margin", "tm_margin (32 px)"), ("ideal_v", "ideal observer v")]
N_COLS = 7
N_BINS = 6
SHORT = {"overlay-wide_sd15": "ovl", "overlay-inpaint0.5_sd15": "ovl+inp", "inpaint-blend_sd15": "inp-bl",
         "inpaint-str_sd15": "inp-str"}
SCENE_COLOR = {"forest": "#2a78d6", "village": "#e8623a", "snow": "#1aa37a"}


def load(methods):
    """One row per image: metrics, ideal_v, Qwen correct per view. Level 0 kept once per base."""
    imgs, seen_base = [], set()
    for m in methods:
        ev = {}
        for e in load_eval(m):
            ev.setdefault(e["file"], {})[e["view"]] = e["correct"]
        for r in csv.DictReader(open(QC_OUT / m / "metrics.csv")):
            lvl = int(r["level"])
            if lvl == 0 and m.startswith("inpaint-"):   # identical to the base, already in overlay-wide
                continue
            path = DATA / m / r["file"]
            v = visibility(Image.open(path), r["letter"], LETTER_FRAC)["v"]
            imgs.append(dict(method=m, file=r["file"], path=path, scene=r["scene"], letter=r["letter"],
                             level=lvl, lp_signal=float(r["lp_signal"]), tm_margin=float(r["tm_margin"]),
                             ideal_v=v, native=ev[r["file"]]["native"], px32=ev[r["file"]]["32px"]))
        print(f"  {m}: loaded", flush=True)
    return imgs


def grid(imgs, out):
    scenes = list(SCENES)
    fig, axes = plt.subplots(len(METRICS) * len(scenes), N_COLS,
                             figsize=(N_COLS * 1.55, len(METRICS) * len(scenes) * 1.72))
    for bi, (key, label) in enumerate(METRICS):
        vals = np.array([r[key] for r in imgs])
        targets = np.linspace(np.percentile(vals, 2), np.percentile(vals, 98), N_COLS)
        for si, scene in enumerate(scenes):
            pool = [r for r in imgs if r["scene"] == scene]
            for ci, t in enumerate(targets):
                ax = axes[bi * len(scenes) + si, ci]
                r = min(pool, key=lambda r: abs(r[key] - t))
                ax.imshow(Image.open(r["path"]).resize((160, 160), Image.LANCZOS))
                ax.set_xticks([])
                ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                mark = lambda c: "✓" if c else "·"   # noqa: E731
                ax.set_title(f"{r[key]:.2f}  {r['letter']} {SHORT[r['method']]}\n"
                             f"Qwen nat {mark(r['native'])} 32 {mark(r['px32'])}", fontsize=6.5, pad=2)
                if ci == 0:
                    ax.set_ylabel(f"{label}\n{scene}" if si == 1 else scene, fontsize=8)
    fig.suptitle("Equal metric value, equal visibility?  columns = target value, rows = scene", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out / "grid.png", dpi=110)
    plt.close(fig)


def curves(imgs, out):
    fig, axes = plt.subplots(2, len(METRICS), figsize=(4 * len(METRICS), 6.4), sharey=True)
    for ci, (key, label) in enumerate(METRICS):
        edges = np.percentile([r[key] for r in imgs], np.linspace(0, 100, N_BINS + 1))
        for vi, view in enumerate(["native", "px32"]):
            ax = axes[vi, ci]
            for scene, col in SCENE_COLOR.items():
                xs, ys, lo, hi = [], [], [], []
                for a, b in zip(edges, edges[1:]):
                    sel = [r for r in imgs if r["scene"] == scene and a <= r[key] <= b]
                    if len(sel) < 3:
                        continue
                    k = sum(r[view] for r in sel)
                    xs.append(np.mean([r[key] for r in sel]))
                    ys.append(k / len(sel))
                    w = wilson(k, len(sel))
                    lo.append(max(0.0, ys[-1] - w[0]))
                    hi.append(max(0.0, w[1] - ys[-1]))
                ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o-", ms=4, lw=1.6, color=col, ecolor=col,
                            elinewidth=0.8, alpha=0.9, capsize=0, label=scene)
            ax.axhline(0.25, ls=":", c="gray", lw=1)
            ax.set(ylim=(-0.03, 1.05), xlabel=label)
            ax.set_title(f"{'native' if view == 'native' else '32 px'} view", fontsize=9)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        axes[0, ci].legend(fontsize=7, frameon=False) if ci == 0 else None
    axes[0, 0].set_ylabel("Qwen accuracy (calibrated)")
    axes[1, 0].set_ylabel("Qwen accuracy (calibrated)")
    fig.suptitle("Does a metric value mean the same difficulty in every scene?  (bins = metric sextiles)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="*", default=DEFAULT)
    imgs = load(ap.parse_args().methods)
    out = QC_OUT / "metric_check"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "images.csv", "w", newline="") as fh:
        cols = ["method", "file", "scene", "letter", "level", "lp_signal", "tm_margin", "ideal_v", "native", "px32"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(imgs)
    grid(imgs, out)
    curves(imgs, out)

    scenes = list(SCENES)
    print(f"\n{len(imgs)} images. Scene offsets at equal metric value (LR test; small p = scene still matters):")
    for key, label in METRICS:
        for view in ["native", "px32"]:
            rows = [dict(method=r["scene"], correct=r[view], **{key: r[key]}) for r in imgs]
            t = lr_test(rows, key, scenes)
            print(f"  {label:20s} {view:6s} slope {t['slope']:+.2f}  LR {t['lr']:5.1f}  p {t['p']:.3f}  "
                  f"offsets vs forest {t['offsets']}")
    print("saved", out)


if __name__ == "__main__":
    main()
