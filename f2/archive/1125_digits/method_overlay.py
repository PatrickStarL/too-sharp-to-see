"""F2 method: darken a blurred letter shape on a fixed base scene, optionally followed by a light
img2img redraw so the scene re-forms around the letter.

Level k uses amplitude --amps[k] (level 0 = no letter). Two optional base edits, applied identically
to every level of a group (level 0 included), so only the letter differs between levels:
  --keep-coarse c   keep a fraction c of the scene's coarse structure (blobs that survive a 32 px view,
                    Gaussian sigma 8 px, per colour channel); the fine texture is kept as is.
                    c = 0 leaves only fine texture, like F1 but with real texture.
  --center v        shift mean brightness to v (e.g. 0.5) so the darkened letter does not clip to black.
With --i2i, every level of a group is redrawn with the same noise seed (common.gen_seed).

Usage:
  python method_overlay.py --model sd15                                  -> overlay_sd15
  python method_overlay.py --model sd15 --i2i 0.3                        -> overlay-i2i0.3_sd15
  python method_overlay.py --model sd15 --keep-coarse 0 --center 0.5     -> overlay-coarse0-mid0.5_sd15
"""
import argparse

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from common import SCENES, SIZE, gen_seed, mask, method_name, run_grid

AMPS = [0.0, 0.02, 0.04, 0.07, 0.11, 0.17, 0.25]
BLUR = 0.03             # Gaussian sigma of the letter edge, fraction of image size
SIG_COARSE = SIZE / 64  # 8 px: same scale as visibility.SIG_LP


def edit_base(base, keep_coarse=1.0, center=None):
    """Base scene with its coarse structure scaled by keep_coarse and mean brightness moved to center.
    Returns float RGB in [0, 1] (not clipped)."""
    x = np.asarray(base, np.float32) / 255.0
    if keep_coarse == 1.0 and center is None:
        return x
    lp = gaussian_filter(x, (SIG_COARSE, SIG_COARSE, 0))
    mu = x.mean((0, 1))
    new_mu = mu if center is None else mu - mu.mean() + center   # keep the colour cast, move brightness
    return new_mu + keep_coarse * (lp - mu) + (x - lp)


def overlay(base, letter, amp, keep_coarse=1.0, center=None, clip_report=None):
    """Darken a blurred letter on the (edited) base. If clip_report is a list, the fraction of
    letter pixels with a channel clipped to 0 or 1 is appended to it."""
    m = mask(letter, blur=BLUR)
    x = edit_base(base, keep_coarse, center) - (2 * amp * (m - m.mean()))[..., None]
    if clip_report is not None:
        inside = m > 0.5
        clip_report.append(float(((x[inside] < 0) | (x[inside] > 1)).any(-1).mean()))
    return Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8))


def name_for(model, keep_coarse=1.0, center=None, i2i=0.0):
    parts = ["overlay"]
    if keep_coarse != 1.0:
        parts.append(f"coarse{keep_coarse:g}")
    if center is not None:
        parts.append(f"mid{center:g}")
    if i2i:
        parts.append(f"i2i{i2i:g}")
    return method_name("-".join(parts), model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sd15", help="model of the base scenes, and of the redraw")
    ap.add_argument("--i2i", type=float, default=0.0, help="img2img strength; 0 = no redraw")
    ap.add_argument("--keep-coarse", type=float, default=1.0, help="fraction of coarse scene structure kept")
    ap.add_argument("--center", type=float, default=None, help="mean brightness of the edited base")
    ap.add_argument("--amps", default=",".join(f"{a:g}" for a in AMPS), help="7 comma-separated amplitudes")
    args = ap.parse_args()
    amps = [float(a) for a in args.amps.split(",")]
    name = name_for(args.model, args.keep_coarse, args.center, args.i2i)

    pipe = None
    if args.i2i:
        from models import generate, load
        pipe = load(args.model, "img2img")

    def make(scene, letter, seed, level, param, base):
        img = overlay(base, letter, param, args.keep_coarse, args.center)
        if pipe is not None:
            img = generate(pipe, SCENES[scene], gen_seed(scene, letter, seed), image=img, strength=args.i2i)
        return img

    run_grid(name, make, amps, "amp", base_model=args.model)


if __name__ == "__main__":
    main()
