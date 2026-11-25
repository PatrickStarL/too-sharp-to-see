"""Ideal-observer visibility score for hidden-letter images (F1 procedural, F2 ControlNet).

Idea: we know where the hidden letter sits and what each of the 10 candidate letters looks
like. Blur the image and every letter template by the same amount and correlate them. If the
true letter's template matches clearly better than all wrong ones, the letter is physically
present in the image at that blur level. No GPU, no training, no VLM involved.

Per image it returns
  v           low-frequency visibility: over blur levels, the best margin
              corr(true letter) - max corr(wrong letters). Larger = letter stands out more.
  sigma_star  blur level (fraction of image width) where that margin peaks:
              the physically best "squint" for this image.
  h           high-frequency visibility: the same margin on the high-pass image (edges at the
              native view). Large h means the letter is visible without squinting (not hidden).
  pred_*      the letter this observer would answer at each blur level (uses no label).

Usage:
  python ideal_observer.py                    # demo on F1 + F2 contact-sheet thumbnails -> out/ideal/
  python ideal_observer.py --f2-dir E:/824_data/controlnet_sweep   # also audit the full F2 set
"""
import argparse
import csv
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from stimuli import LETTERS, hidden_letter, letter_mask

SIGMAS = (0.0, 0.005, 0.01, 0.02, 0.04, 0.08)  # blur sigma as a fraction of image width
HP_SIGMA = 0.01                                 # high-pass = image - blur(image, 0.01 * width)
BG_SIGMA = 0.15                                 # remove shading/gradients larger than the letter
CRITERION = 0.55                                # halfway between chance (0.10) and 1, 10-way
NULL_PCT = 95                                   # "present" = above the 95th pct of letter-free images
NULL_PCT_H = 99                                 # stricter for "visible at native" (edge match is weak)
F1_FRAC, F2_FRAC = 0.8, 0.7                     # letter height / image size in each generator
F1_STRENGTHS = [0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12, 0.16, 0.20, 0.30]
CN_SCALES = [0.0, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0]  # = gen_controlnet.STRENGTHS
HERE = Path(__file__).parent


# ---------------------------------------------------------------- core scorer
def blur(a, s_frac):
    """Gaussian blur done in the Fourier domain (fast, circular boundary); s_frac * width = sigma px."""
    if s_frac <= 0:
        return a
    n0, n1 = a.shape
    fy = np.fft.fftfreq(n0)[:, None]
    fx = np.fft.rfftfreq(n1)[None, :]
    s = s_frac * n1
    return np.fft.irfft2(np.fft.rfft2(a) * np.exp(-2 * np.pi ** 2 * s ** 2 * (fx ** 2 + fy ** 2)), s=a.shape)


def unit(a):
    a = a - a.mean()
    return a / (np.linalg.norm(a) + 1e-8)


@lru_cache(maxsize=None)
def templates(n, frac, s_frac, highpass=False):
    """(10, n, n) unit-norm letter templates, blurred (or high-passed) the same way as the image."""
    out = []
    for L in LETTERS:
        m = letter_mask(L, n, frac=frac).astype(np.float64)
        m = m - blur(m, BG_SIGMA)
        m = m - blur(m, s_frac) if highpass else blur(m, s_frac)
        out.append(unit(m))
    return np.stack(out)


def gray(img):
    g = np.asarray(img.convert("L"), dtype=np.float64) / 255.0
    n = min(g.shape)
    return g[:n, :n]


def scores(g, frac):
    """|corr| with each letter: low-pass (len(SIGMAS), 10) and high-pass (10,)."""
    n = g.shape[0]
    g = g - blur(g, BG_SIGMA)
    lp = np.stack([np.abs(np.tensordot(templates(n, frac, s), unit(blur(g, s)), axes=([1, 2], [0, 1])))
                   for s in SIGMAS])
    hp = np.abs(np.tensordot(templates(n, frac, HP_SIGMA, True), unit(g - blur(g, HP_SIGMA)),
                             axes=([1, 2], [0, 1])))
    return lp, hp


def margin(row, k):
    return float(row[k] - np.delete(row, k).max())


def visibility(img, letter, frac):
    lp, hp = scores(gray(img), frac)
    k = LETTERS.index(letter)
    m = [margin(r, k) for r in lp]
    i = int(np.argmax(m))
    out = dict(v=m[i], sigma_star=SIGMAS[i], h=margin(hp, k), pred_hp=LETTERS[int(hp.argmax())])
    out.update({f"pred_s{s}": LETTERS[int(r.argmax())] for s, r in zip(SIGMAS, lp)})
    return out


def null_margins(img, frac):
    """Margins for every candidate letter on a letter-free image: the 'nothing there' distribution."""
    lp, hp = scores(gray(img), frac)
    return ([max(margin(r, k) for r in lp) for k in range(len(LETTERS))],
            [margin(hp, k) for k in range(len(LETTERS))])


def threshold(xs, accs, crit=CRITERION):
    """First strength where accuracy crosses the criterion (linear interpolation); nan if never."""
    for x0, a0, x1, a1 in zip(xs, accs, xs[1:], accs[1:]):
        if a0 < crit <= a1:
            return x0 + (crit - a0) * (x1 - x0) / (a1 - a0)
    return xs[0] if accs and accs[0] >= crit else float("nan")


# ---------------------------------------------------------------- F1
def run_f1(n_seeds, size=448):
    """Same generator settings as run_2x2.py (size 448, 4-px noise cells, seed 1000 + 100*seed + letter)."""
    rows = []
    for s in F1_STRENGTHS:
        for seed in range(n_seeds):
            for li, L in enumerate(LETTERS):
                img = hidden_letter(L, s, size=size, seed=1000 + seed * 100 + li, cell=4)
                rows.append(dict(strength=s, seed=seed, letter=L, **visibility(img, L, F1_FRAC)))
    return rows


def load_qwen_2x2():
    p = HERE / "out" / "2x2" / "results_2x2.csv"
    if not p.exists():
        return {}
    acc = {}
    for r in csv.DictReader(open(p)):
        key = (r["cond"], float(r["strength"]))
        acc.setdefault(key, []).append(int(r["pred_cal"]) == int(r["target"]))
    return acc


# ---------------------------------------------------------------- F2
def _runs(mask):
    ix = np.where(mask)[0]
    if len(ix) == 0:
        return []
    out, start, prev = [], ix[0], ix[0]
    for i in ix[1:]:
        if i != prev + 1:
            out.append((start, prev))
            start = i
        prev = i
    out.append((start, prev))
    return out


def thumbs_from_sheet(path):
    """Cut the native-view thumbnails out of a gen_controlnet contact sheet (rows 0 and 2)."""
    rgb = Image.open(path).convert("RGB")
    a = np.asarray(rgb.convert("L"), np.float32)
    cols = [c for c in _runs((a[60:-10] < 240).mean(0) > 0.5) if c[1] - c[0] > 50]
    rows = [r for r in _runs((a[:, 60:-10] < 240).mean(1) > 0.5) if r[1] - r[0] > 50]
    if len(cols) != len(CN_SCALES) or len(rows) != 4:
        print(f"  skip {path.name}: found {len(cols)} columns x {len(rows)} rows")
        return []
    out = []
    for scene, ri in ((0, 0), (1, 2)):
        r0, r1 = rows[ri]
        for ci, (c0, c1) in enumerate(cols):
            n = min(r1 - r0, c1 - c0) - 3
            out.append((scene, CN_SCALES[ci], rgb.crop((c0 + 2, r0 + 2, c0 + 2 + n, r0 + 2 + n))))
    return out


def audit_f2(items):
    """items: (letter, scene, scale, img). Null = letter-free scale-0 images, all 10 letters as labels."""
    null_v, null_h = [], []
    for L, scene, s, img in items:
        if s == 0.0:
            nv, nh = null_margins(img, F2_FRAC)
            null_v += nv
            null_h += nh
    tv, th = np.percentile(null_v, NULL_PCT), np.percentile(null_h, NULL_PCT_H)
    rows = []
    for L, scene, s, img in items:
        r = dict(letter=L, scene=scene, scale=s, **visibility(img, L, F2_FRAC))
        r["class"] = ("visible_at_native" if r["h"] > th else
                      "hidden_lowfreq_only" if r["v"] > tv else "absent")
        rows.append(r)
    return rows, tv, th


# ---------------------------------------------------------------- figure
def figure(f1, sig_best, qwen, f2, f2_thr, path):
    fig = plt.figure(figsize=(15, 9.6))
    gs = fig.add_gridspec(4, 6, height_ratios=[1, 1, 0.15, 2.3], hspace=0.35, wspace=0.55)

    # (a) example strip: native vs blurred at the best sigma, letter R
    ex_s = [0.01, 0.02, 0.04, 0.08, 0.20]
    for j, s in enumerate(ex_s):
        img = hidden_letter("R", s, size=448, seed=1000 + LETTERS.index("R"), cell=4)
        vis = visibility(img, "R", F1_FRAC)
        for i, (im, lab) in enumerate([(gray(img), "native"), (blur(gray(img), sig_best), f"blur {sig_best}")]):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(im, cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(f"strength {s}\nv = {vis['v']:.3f}", fontsize=9)
            if j == 0:
                ax.set_ylabel(lab, fontsize=9)
    axt = fig.add_subplot(gs[0:2, 5])
    axt.axis("off")
    axt.text(0, 0.95, "(a) F1 hidden letter R\n\ntop: what the model gets\nbottom: same image blurred\n"
             "(ideal observer's 'squint')\n\nv = how much the true letter\nbeats the best wrong letter",
             va="top", fontsize=9)

    xs = [s for s in F1_STRENGTHS if s > 0]

    # (b) visibility v vs strength
    ax = fig.add_subplot(gs[3, 0:2])
    v_by = [[r["v"] for r in f1 if r["strength"] == s] for s in xs]
    ax.errorbar(xs, [np.mean(v) for v in v_by], yerr=[np.std(v) for v in v_by], fmt="o-", c="k", capsize=2)
    v0 = np.percentile([r["v"] for r in f1 if r["strength"] == 0.0], NULL_PCT)
    ax.axhline(v0, ls="--", c="gray", lw=1)
    ax.text(xs[0], v0, f" no-letter images, {NULL_PCT}th pct", va="bottom", fontsize=8, color="gray")
    ax.set(xscale="log", xlabel="F1 strength (generator knob)", ylabel="visibility v",
           title="(b) v grows monotonically with strength")

    # (c) psychometric curves on the same axis
    ax = fig.add_subplot(gs[3, 2:4])

    def acc_ideal(sig):
        return [np.mean([r[f"pred_s{sig}"] == r["letter"] for r in f1 if r["strength"] == s]) for s in xs]

    curves = [("ideal observer, no blur", xs, acc_ideal(0.0), "0.6", "o-"),
              (f"ideal observer, blur {sig_best}", xs, acc_ideal(sig_best), "k", "o-")]
    for cond, lab, col, mk in [("A: 448 full", "Qwen2-VL-2B native", "tab:red", "s-"),
                               ("B: 448 low-pass", "Qwen2-VL-2B low-pass, same tokens", "tab:blue", "s-"),
                               ("C: 112 low-pass", "Qwen2-VL-2B 112 px low-pass", "tab:green", "^--")]:
        qx = sorted(s for (c, s) in qwen if c == cond and s > 0)
        if qx:
            curves.append((lab, qx, [np.mean(qwen[(cond, s)]) for s in qx], col, mk))
    for lab, x, a, col, mk in curves:
        t = threshold(x, a)
        ax.plot(x, a, mk, c=col, ms=4, label=f"{lab}  (thr {'> %.2f' % x[-1] if np.isnan(t) else '%.3f' % t})")
    ax.axhline(CRITERION, ls="--", c="gray", lw=1)
    ax.axhline(0.1, ls=":", c="gray", lw=1)
    ax.set(xscale="log", xlabel="F1 strength", ylabel="accuracy (10-way)", ylim=(0, 1.03),
           title="(c) threshold = where accuracy\ncrosses 0.55 (dashed line)", )
    ax.legend(fontsize=7, loc="upper left")

    # (d) F2 audit heatmap (contact-sheet thumbnails)
    ax = fig.add_subplot(gs[3, 4:6])
    if f2:
        keys = sorted({(r["letter"], r["scene"]) for r in f2})
        M = np.full((len(keys), len(CN_SCALES)), np.nan)
        for r in f2:
            M[keys.index((r["letter"], r["scene"])), CN_SCALES.index(r["scale"])] = r["v"]
        im = ax.imshow(M, cmap="viridis", aspect="auto")
        for r in f2:
            i, j = keys.index((r["letter"], r["scene"])), CN_SCALES.index(r["scale"])
            mark = {"visible_at_native": "N", "hidden_lowfreq_only": "H", "absent": ""}[r["class"]]
            ax.text(j, i, mark, ha="center", va="center", fontsize=8, color="w" if M[i, j] < np.nanmax(M) * 0.6 else "k")
        ax.set_xticks(range(len(CN_SCALES)), [str(s) for s in CN_SCALES], fontsize=7, rotation=90)
        ax.set_yticks(range(len(keys)), [f"{L} {'forest' if s == 0 else 'village'}" for L, s in keys], fontsize=8)
        ax.set(xlabel="ControlNet conditioning scale",
               title="(d) F2 audit, rough (thumbnails, 1 seed)\n"
                     "color = v;  H = hidden;  N = visible at native")
        fig.colorbar(im, ax=ax, fraction=0.04)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "no F2 contact sheets found", ha="center")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--f2-dir", default=None, help="folder with the full F2 images and meta.csv")
    ap.add_argument("--out", default=str(HERE / "out" / "ideal"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("F1: scoring", len(F1_STRENGTHS) * args.seeds * len(LETTERS), "images ...")
    f1 = run_f1(args.seeds)
    with open(out / "f1_ideal.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(f1[0].keys()))
        w.writeheader()
        w.writerows(f1)
    xs = [s for s in F1_STRENGTHS if s > 0]
    acc = {sig: [np.mean([r[f"pred_s{sig}"] == r["letter"] for r in f1 if r["strength"] == s]) for s in xs]
           for sig in SIGMAS}
    sig_best = max(SIGMAS, key=lambda sg: np.mean(acc[sg]))
    print(f"  ideal observer: best blur sigma = {sig_best} x width")
    for sig in SIGMAS:
        print(f"    sigma {sig:<6} acc by strength: " + " ".join(f"{a:.2f}" for a in acc[sig])
              + f"   threshold {threshold(xs, acc[sig]):.3f}")

    qwen = load_qwen_2x2()
    for cond in ["A: 448 full", "B: 448 low-pass", "C: 112 low-pass", "D: 112 full"]:
        qx = sorted(s for (c, s) in qwen if c == cond and s > 0)
        if qx:
            qa = [np.mean(qwen[(cond, s)]) for s in qx]
            print(f"  Qwen2-VL-2B {cond:16s} acc: " + " ".join(f"{a:.2f}" for a in qa)
                  + f"   threshold {threshold(qx, qa):.3f}  (n={len(qwen[(cond, qx[0])])}/strength)")

    items = []
    for sheet in sorted((HERE / "out" / "controlnet").glob("sheet_*.png")):
        L = sheet.stem.split("_")[1]
        items += [(L, scene, s, img) for scene, s, img in thumbs_from_sheet(sheet)]
    f2, tv, th = audit_f2(items) if items else ([], None, None)
    if f2:
        print(f"F2 thumbnails: {len(f2)} images, null thresholds v>{tv:.3f}, h>{th:.3f}")
        for L in sorted({r["letter"] for r in f2}):
            for scene in (0, 1):
                cls = [r["class"][0].upper() for r in f2 if r["letter"] == L and r["scene"] == scene]
                print(f"  {L} scene{scene}: " + " ".join(cls) + "   (A=absent, H=hidden, V=visible at native)")
        with open(out / "f2_thumbnail_audit.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(f2[0].keys()))
            w.writeheader()
            w.writerows(f2)

    if args.f2_dir:
        d = Path(args.f2_dir)
        full = [(r["letter"], int(r["scene"]), float(r["strength"]), Image.open(d / r["file"]))
                for r in csv.DictReader(open(d / "meta.csv"))]
        rows, tv2, th2 = audit_f2(full)
        with open(out / "f2_full_audit.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        counts = {c: sum(r["class"] == c for r in rows) for c in ["absent", "hidden_lowfreq_only", "visible_at_native"]}
        print(f"F2 full set: {len(rows)} images -> {counts}  (null thresholds v>{tv2:.3f}, h>{th2:.3f})")

    figure(f1, sig_best, qwen, f2, (tv, th), out / "ideal_observer_demo.png")
    print("saved", out)


if __name__ == "__main__":
    main()
