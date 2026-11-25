"""Is a difficulty metric valid? Check that Qwen accuracy depends on the metric, not on the method.

If a metric (e.g. lp_signal) really measures how hard the hidden letter is, images with the same
metric value should give the same Qwen accuracy, whichever generation method made them. This
script pools the scored methods, bins images by metric value, and compares methods inside a bin.

Reads only committed outputs: f2/out/<method>/metrics.csv and eval_qwen2vl2b.csv
(no images, no GPU). Qwen correctness is the bias-calibrated one from qc_report.load_eval.

Fit per view and metric (levels 1-6 only, 4-way task):
    p(correct) = 0.25 + 0.75 * sigmoid(a + b * z + offset[method])      z = standardized metric
A likelihood-ratio test asks whether the method offsets add anything once the metric is known.
Small p = the metric misses something that differs between methods.

Usage: python validate_metric.py [method ...]          -> out/validity/
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

from common import QC_OUT
from qc_report import INK, INK2, MUTED, SCENE_COLOR, load_eval, style

DEFAULT = ["overlay_sd15", "overlay-i2i0.3_sd15", "controlnet-v0_sd15"]
METRICS = [("lp_signal", "letter signal (lp_signal)"), ("tm_margin", "32 px template margin (tm_margin)")]
VIEWS = [("native", "-"), ("32px", "--")]
N_BINS = 5
GUESS = 0.25
COLORS = list(SCENE_COLOR.values())  # 3 validated categorical slots, reused for methods


def load(methods):
    rows = []
    for m in methods:
        met = {r["file"]: r for r in csv.DictReader(open(QC_OUT / m / "metrics.csv"))}
        ev = load_eval(m)
        if ev is None:
            print(f"  skip {m}: no eval_qwen2vl2b.csv")
            continue
        for e in ev:
            r = met[e["file"]]
            rows.append(dict(method=m, view=e["view"], level=int(r["level"]), correct=e["correct"],
                             tm_correct=int(r["tm_correct"]),
                             **{k: float(r[k]) for k, _ in METRICS}))
    return rows


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def nll(theta, z, y, D):
    eta = theta[0] + theta[1] * z + (D @ theta[2:] if D.shape[1] else 0)
    p = GUESS + (1 - GUESS) / (1 + np.exp(-eta))
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


def lr_test(rows, key, methods):
    x = np.array([r[key] for r in rows])
    z = (x - x.mean()) / (x.std() + 1e-12)
    y = np.array([r["correct"] for r in rows], float)
    D = np.array([[r["method"] == m for m in methods[1:]] for r in rows], float).reshape(len(rows), -1)
    f0 = minimize(nll, [0.0, 1.0], args=(z, y, D[:, :0]), method="BFGS")
    f1 = minimize(nll, np.r_[f0.x, np.zeros(D.shape[1])], args=(z, y, D), method="BFGS")
    lr = 2 * (f0.fun - f1.fun)
    return dict(slope=f0.x[1], lr=lr, df=D.shape[1], p=float(chi2.sf(lr, D.shape[1])),
                offsets=dict(zip(methods[1:], np.round(f1.x[2:], 2))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="*", default=DEFAULT)
    args = ap.parse_args()
    out = QC_OUT / "validity"
    out.mkdir(parents=True, exist_ok=True)
    rows = load(args.methods)
    methods = [m for m in args.methods if any(r["method"] == m for r in rows)]
    lettered = [r for r in rows if r["level"] > 0]

    # level-0 sanity: calibrated accuracy on letter-free images should sit near chance
    for v, _ in VIEWS:
        acc0 = {m: np.mean([r["correct"] for r in rows if r["level"] == 0 and r["view"] == v and r["method"] == m])
                for m in methods}
        print(f"level 0 ({v}) calibrated acc: " + ", ".join(f"{m} {a:.2f}" for m, a in acc0.items()))

    binned, fits = [], []
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    fig.patch.set_facecolor("white")
    for ax, (key, label) in zip(axes[:2], METRICS):
        style(ax)
        edges = np.quantile([r[key] for r in lettered if r["view"] == "native"], np.linspace(0, 1, N_BINS + 1))
        edges[-1] += 1e-9
        for (v, ls) in VIEWS:
            for m, col in zip(methods, COLORS):
                sel = [r for r in lettered if r["method"] == m and r["view"] == v]
                xs, ys, lo, hi = [], [], [], []
                for b in range(N_BINS):
                    inb = [r for r in sel if edges[b] <= r[key] < edges[b + 1]]
                    if len(inb) < 4:
                        continue
                    k = sum(r["correct"] for r in inb)
                    l, h = wilson(k, len(inb))
                    xs.append(np.mean([r[key] for r in inb])), ys.append(k / len(inb)), lo.append(l), hi.append(h)
                    binned.append(dict(metric=key, view=v, method=m, bin=b, n=len(inb), x=xs[-1], acc=ys[-1],
                                       ci_lo=l, ci_hi=h))
                ax.plot(xs, ys, ls, color=col, lw=1.6, marker="o", ms=4,
                        label=f"{m} ({v})" if key == METRICS[0][0] else None)
                if v == "native":
                    ax.fill_between(xs, lo, hi, color=col, alpha=0.10, lw=0)
            f = lr_test([r for r in lettered if r["view"] == v], key, methods)
            fits.append(dict(metric=key, view=v, **{k: f[k] for k in ("slope", "lr", "df", "p")},
                             offsets=f["offsets"]))
            print(f"{key:9s} {v:6s}: slope {f['slope']:+.2f}  method effect LR={f['lr']:.1f} "
                  f"df={f['df']} p={f['p']:.3f}  offsets vs {methods[0]}: {f['offsets']}")
        ax.axhline(GUESS, color=MUTED, ls=":", lw=1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(label, fontsize=8, color=INK2)
        ax.set_ylabel("Qwen2-VL-2B accuracy (4-way, calibrated)", fontsize=8, color=INK2)
        ax.set_title(f"Qwen accuracy vs {key}\nsame curve for every method = valid axis", fontsize=9, color=INK)
    axes[0].legend(fontsize=6.5, frameon=False, loc="upper left")

    # template matcher vs lp_signal: is the physics consistent across methods?
    ax = axes[2]
    style(ax)
    edges = np.quantile([r["lp_signal"] for r in lettered if r["view"] == "native"], np.linspace(0, 1, N_BINS + 1))
    edges[-1] += 1e-9
    for m, col in zip(methods, COLORS):
        sel = [r for r in lettered if r["method"] == m and r["view"] == "native"]
        pts = [(np.mean([r["lp_signal"] for r in inb]), np.mean([r["tm_correct"] for r in inb]))
               for b in range(N_BINS) if len(inb := [r for r in sel if edges[b] <= r["lp_signal"] < edges[b + 1]]) >= 4]
        if pts:
            ax.plot(*zip(*pts), "-", color=col, lw=1.6, marker="o", ms=4, label=m)
    ax.axhline(0.10, color=MUTED, ls=":", lw=1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("letter signal (lp_signal)", fontsize=8, color=INK2)
    ax.set_ylabel("32 px template match accuracy (10-way)", fontsize=8, color=INK2)
    ax.set_title("Reference observer vs lp_signal", fontsize=9, color=INK)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(out / "validity.png", dpi=130)
    plt.close(fig)
    for name, tab in (("binned.csv", binned), ("fits.csv", fits)):
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(tab[0].keys()))
            w.writeheader()
            w.writerows(tab)
    print("saved", out)


if __name__ == "__main__":
    main()
