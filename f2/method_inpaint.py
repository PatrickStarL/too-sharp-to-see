"""F2 method: redraw the letter region of the base scene as darker real content, then blend it in.

Modes (all start from the shared bases in data/f2/bases/<model>/, run gen_bases.py first):

  blend (default)  For each group (scene, letter, seed), inpaint the letter region of the base ONCE
                   with darker scene content (same noise seed for the whole group) and paste only
                   that region back through a soft letter mask. Level k is then
                       base + alpha_k * soft_mask * (inpainted - base).
                   Outside the letter every level equals the base pixel for pixel, difficulty rises
                   smoothly with alpha, and level 0 (alpha 0) is the base itself.
                   -> data/f2/inpaint-blend_<model>

  --lp-targets T1 .. T6
                   Same images as blend, but alpha is chosen per group (bisection) so that lp_signal
                   (visibility.py, measured against the base) hits the targets. Every group then has
                   the same measured difficulty per level, whatever its scene or letter. meta.csv
                   stores the target as the level value; the alpha actually used, and any target that
                   was out of reach at alpha = 1, go to f2/out/<name>/alpha_log.csv.
                   -> data/f2/inpaint-lp_<model>

  --mode strength  Level k is a fresh inpaint at strength STRENGTHS[k] (same seed), pasted back the
                   same way. This is the raw diffusion knob, kept to show how jumpy it is.
                   -> data/f2/inpaint-str_<model>

Usage:
  python method_inpaint.py --model sd15
  python method_inpaint.py --model sd15 --lp-targets 0.05 0.1 0.2 0.3 0.45 0.6
  python method_inpaint.py --model sd15 --mode strength
then, as for every method: check_data.py <name>, eval_f2.py <name>, qc_report.py <name>.

Note for qc_report: this method changes the texture inside the letter on purpose, so its
whole-image hp_drift is not "only one variable changed"; read it together with the contact sheet.
"""
import argparse
import csv

import numpy as np
from PIL import Image

from common import QC_OUT, SCENES, gen_seed, mask, method_name, run_grid
from visibility import metrics

MASK_BLUR = 0.03              # soft edge of the pasted region, as in method_overlay (fraction of size)
REDRAW_THRESHOLD = 0.1        # the pipeline redraws where the soft mask > this (a slightly dilated letter)
INPAINT_STRENGTH = 1.0        # blend / lp modes: redraw the letter region completely, once per group
ALPHAS = [0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0]
STRENGTHS = [0.0, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0]
DARK = {                      # what the letter region turns into: the same kind of content, darker
    "forest": "dense dark pine trees in deep shadow",
    "village": "dark slate roofs and dark trees in deep shadow",
    "snow": "dark bare rock and dark scree in shadow",
}


def lum(img):
    """Same luminance as common.load_lum, from an in-memory image."""
    return (np.asarray(img.convert("RGB"), np.float32) / 255.0) @ np.array([0.299, 0.587, 0.114], np.float32)


def soft_mask(letter):
    return mask(letter, blur=MASK_BLUR)[..., None]


def redraw(pipe, generate, base, scene, letter, seed, strength):
    """Inpaint the (slightly dilated) letter region and paste it back through the soft mask."""
    from_pipe = generate(pipe, f"{DARK[scene]}, {SCENES[scene]}", gen_seed(scene, letter, seed),
                         image=base, mask_image=Image.fromarray(
                             ((mask(letter, blur=MASK_BLUR) > REDRAW_THRESHOLD) * 255).astype(np.uint8)),
                         strength=strength)
    m = soft_mask(letter)
    b = np.asarray(base, np.float32)
    return b + m * (np.asarray(from_pipe.convert("RGB"), np.float32) - b)


def blend(base, composite, letter, alpha):
    b = np.asarray(base, np.float32)
    x = b + alpha * (composite - b)          # composite already differs from base only inside the mask
    return Image.fromarray(np.clip(x, 0, 255).round().astype(np.uint8))


def alpha_for(base, composite, letter, target, iters=20):
    """Smallest alpha in [0, 1] whose (uint8-rounded) image reaches lp_signal = target; capped at 1."""
    ref = lum(base)

    def lp(a):
        return metrics(lum(blend(base, composite, letter, a)), ref, letter)["lp_signal"]

    top = lp(1.0)
    if target >= top:
        return 1.0, top, True
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if lp(mid) < target else (lo, mid)
    return hi, lp(hi), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sd15")
    ap.add_argument("--mode", choices=["blend", "strength"], default="blend")
    ap.add_argument("--lp-targets", type=float, nargs=6, default=None,
                    help="six increasing lp_signal targets for levels 1-6 (blend mode only)")
    args = ap.parse_args()
    from models import MODELS, generate, load
    if args.model not in MODELS:
        raise SystemExit(f"unknown model {args.model!r}")
    pipe = load(args.model, "inpaint")

    if args.mode == "strength":
        name = method_name("inpaint-str", args.model)

        def make(scene, letter, seed, level, param, base):
            if param == 0:
                return base
            return blend(base, redraw(pipe, generate, base, scene, letter, seed, param), letter, 1.0)

        run_grid(name, make, STRENGTHS, "strength", base_model=args.model)
        return

    cache, log = {}, []
    lp_mode = args.lp_targets is not None
    name = method_name("inpaint-lp" if lp_mode else "inpaint-blend", args.model)
    levels = [0.0] + list(args.lp_targets) if lp_mode else ALPHAS

    def make(scene, letter, seed, level, param, base):
        key = (scene, letter, seed)
        if key not in cache:
            cache.clear()   # run_grid finishes one group before the next, keep one composite in memory
            cache[key] = redraw(pipe, generate, base, scene, letter, seed, INPAINT_STRENGTH)
        comp = cache[key]
        alpha, reached, capped = param, None, False
        if lp_mode:
            alpha, reached, capped = (0.0, 0.0, False) if param == 0 else alpha_for(base, comp, letter, param)
            log.append(dict(scene=scene, letter=letter, seed=seed, level=level, target=param,
                            alpha=round(alpha, 4), lp_signal=round(reached, 4), capped=capped))
        return blend(base, comp, letter, alpha)

    run_grid(name, make, levels, "lp_target" if lp_mode else "alpha", base_model=args.model)
    if log:
        d = QC_OUT / name
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "alpha_log.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(log[0]))
            w.writeheader()
            w.writerows(log)
        n_cap = sum(r["capped"] for r in log)
        print(f"alpha log -> {d / 'alpha_log.csv'}; {n_cap} of {len(log)} images could not reach their target")


if __name__ == "__main__":
    main()
