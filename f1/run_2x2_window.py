"""Does Qwen2.5-VL-3B's window attention explain its F1 2x2? (run_2x2.py stimuli and scoring; nothing is edited)

Qwen2.5-VL-3B's vision encoder attends only within 112 x 112 px windows in 28 of its 32 layers (the whole image
only in layers 7, 15, 23, 31). Qwen2-VL-2B has no windows. In the F1 2x2 (100 images per cell, strength 0.20)
3B read the low-pass letter 1.00 at 112 px (C: the image is one window, so every layer sees all of it) but only
0.18 at 448 px (B: 16 windows), while 2B read B 0.72.
Conditions (the same images as run_2x2 --seeds 10; calibrated per condition on strength 0):
  A448        448 px, full spectrum, as the model ships        16 windows, 256 tokens
  B448        448 px, low-pass                                  16 windows, 256 tokens   (= B of run_2x2)
  B224        224 px, low-pass                                   4 windows,  64 tokens
  C112        112 px, low-pass                                   1 window,   16 tokens   (= C of run_2x2)
  A448-glob   A448 with whole-image attention in all 32 layers
  B448-glob   B448 with whole-image attention in all 32 layers
If the windows are the cause: B448-glob well above B448, and B224 between B448 and C112.
The model was never trained with whole-image attention everywhere, so a gain is evidence, not proof; the
clean-letter check below must still pass with it.
Usage: python run_2x2_window.py [--seeds 10] [--out out/2x2_window_3b]
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import binomtest
from transformers import Qwen2_5_VLForConditionalGeneration

import run_2x2 as R
from stimuli import LETTERS, hidden_letter, letter_mask

R.MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
R.Qwen2VLForConditionalGeneration = Qwen2_5_VLForConditionalGeneration   # looked up by run_2x2.Scorer

CONDS = {
    "A448": (lambda im: im, False),
    "B448": (R.lowpass, False),
    "B224": (lambda im: R.lowpass(im).resize((224, 224), Image.BOX), False),
    "C112": (lambda im: R.lowpass(im).resize((112, 112), Image.BOX), False),
    "A448-glob": (lambda im: im, True),
    "B448-glob": (R.lowpass, True),
}
REF = 0.20


def vision(model):
    return next(m for m in model.modules() if hasattr(m, "fullatt_block_indexes") and hasattr(m, "blocks"))


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=str(Path(__file__).parent / "out" / "2x2_window_3b"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    sc = R.Scorer("cuda" if torch.cuda.is_available() else "cpu")
    vis = vision(sc.model)
    shipped, every = list(vis.fullatt_block_indexes), list(range(len(vis.blocks)))
    say(f"{R.MODEL}: {len(vis.blocks)} vision layers, whole-image attention as shipped in {shipped}, "
        f"window {getattr(vis, 'window_size', '?')} px")

    def logp(im, glob):
        vis.fullatt_block_indexes = every if glob else shipped
        try:
            return sc.logp(im)
        finally:
            vis.fullatt_block_indexes = shipped

    # the switch must change a 448 px input and must not change a 112 px one (a single window)
    ex = R.lowpass(hidden_letter("R", REF, size=448, seed=0, cell=4))
    for im in (ex, ex.resize((112, 112), Image.BOX)):
        d = np.abs(logp(im, False)[0] - logp(im, True)[0]).max()
        say(f"switch check, {im.width} px input: max |log-prob change| over the 10 letters = {d:.4f}")
    # clean letters must still be read with whole-image attention everywhere
    for glob in (False, True):
        ok = []
        for L in LETTERS:
            for frac in (0.7, 0.5):
                m = letter_mask(L, 448, frac=frac)
                lp, _ = logp(Image.fromarray(((1 - m) * 255).astype(np.uint8)).convert("RGB"), glob)
                ok.append(LETTERS[int(lp.argmax())] == L)
        say(f"clean letters, 448 px, {'whole-image attention everywhere' if glob else 'as shipped':34s}: "
            f"{np.mean(ok):.2f} (n={len(ok)}, raw 10-way)")

    rows, t0 = [], time.time()
    for s in R.STRENGTHS:
        for seed in range(args.seeds):
            for li, L in enumerate(LETTERS):
                base = hidden_letter(L, s, size=448, seed=1000 + seed * 100 + li, cell=4)   # as run_2x2
                for c, (f, glob) in CONDS.items():
                    lp, n_tok = logp(f(base), glob)
                    rows.append(dict(cond=c, strength=s, seed=seed, target=li, n_tok=n_tok,
                                     **{f"lp{k}": float(v) for k, v in enumerate(lp)}))
        print(f"  strength {s:.2f} done [{time.time() - t0:.0f}s]", flush=True)

    prior = {c: np.mean([[r[f"lp{k}"] for k in range(10)] for r in rows if r["cond"] == c and r["strength"] == 0.0], 0)
             for c in CONDS}
    for r in rows:
        lp = np.array([r[f"lp{k}"] for k in range(10)])
        r["pred_raw"], r["pred_cal"] = int(lp.argmax()), int((lp - prior[r["cond"]]).argmax())
    with open(out / "results_window.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def hits(c, s):
        sel = sorted((r for r in rows if r["cond"] == c and r["strength"] == s), key=lambda r: (r["seed"], r["target"]))
        return np.array([r["pred_cal"] == r["target"] for r in sel], int)

    say(f"\ncalibrated accuracy, 10-way (chance 0.10), {args.seeds * 10} images per cell; {len(rows)} passes "
        f"in {time.time() - t0:.0f}s")
    say(f"{'condition':12s} {'tokens':>6s}  " + " ".join(f"{s:5.2f}" for s in R.STRENGTHS) + f"   at {REF}: 95% CI")
    for c in CONDS:
        tok = next(r["n_tok"] for r in rows if r["cond"] == c)
        h = hits(c, REF)
        lo, hi = wilson(h.sum(), len(h))
        say(f"{c:12s} {tok:6d}  " + " ".join(f"{hits(c, s).mean():5.2f}" for s in R.STRENGTHS)
            + f"   [{lo:.2f}, {hi:.2f}]")
    say(f"\npaired differences at strength {REF} (same images, McNemar):")
    for a, b, label in [("B448", "B448-glob", "whole-image attention, low-pass"),
                        ("A448", "A448-glob", "whole-image attention, full spectrum"),
                        ("B448", "B224", "16 -> 4 windows (448 -> 224 px)"),
                        ("B224", "C112", "4 -> 1 window (224 -> 112 px)"),
                        ("B448-glob", "C112", "whole-image 448 vs 112 px")]:
        x, y = hits(a, REF), hits(b, REF)
        n10, n01 = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
        p = binomtest(n01, n10 + n01).pvalue if n10 + n01 else 1.0
        say(f"  {label:38s} {b} - {a} = {y.mean() - x.mean():+.2f}   (only {b} right {n01}, only {a} right {n10}, "
            f"p = {p:.2g})")
    prev = Path(__file__).parent / "out" / "2x2_n100_3b" / "results_2x2.csv"
    if prev.exists():
        old = [r for r in csv.DictReader(open(prev)) if float(r["strength"]) == REF]
        acc = {k: np.mean([int(r["pred_cal"]) == int(r["target"]) for r in old if r["cond"].startswith(k)]) for k in "ABC"}
        say(f"earlier run (run_2x2_3b.py, same images): A {acc['A']:.2f}, B {acc['B']:.2f}, C {acc['C']:.2f} "
            "-- A448, B448, C112 here should match")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
