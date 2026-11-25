"""F2 method: darken a blurred letter shape on a fixed base scene, optionally followed by a light
img2img redraw so the scene re-forms around the letter.

Level k uses amplitude AMPS[k] (level 0 = no letter). With --i2i, every level of a group is redrawn
with the same noise seed (common.gen_seed), level 0 included, so only the letter differs.

Usage:
  python method_overlay.py --model sd15              -> data/f2/overlay_sd15
  python method_overlay.py --model sd15 --i2i 0.3    -> data/f2/overlay-i2i0.3_sd15
"""
import argparse

import numpy as np
from PIL import Image

from common import SCENES, gen_seed, mask, method_name, run_grid

AMPS = [0.0, 0.02, 0.04, 0.07, 0.11, 0.17, 0.25]
BLUR = 0.03  # Gaussian sigma of the letter edge, fraction of image size


def overlay(base, letter, amp):
    x = np.asarray(base, np.float32) / 255.0
    m = mask(letter, blur=BLUR)
    x = x - 2 * amp * (m - m.mean())[..., None]
    return Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sd15", help="model of the base scenes, and of the redraw")
    ap.add_argument("--i2i", type=float, default=0.0, help="img2img strength; 0 = no redraw")
    args = ap.parse_args()
    name = method_name("overlay" if not args.i2i else f"overlay-i2i{args.i2i:g}", args.model)

    pipe = None
    if args.i2i:
        from models import generate, load
        pipe = load(args.model, "img2img")

    def make(scene, letter, seed, level, param, base):
        img = overlay(base, letter, param)
        if pipe is not None:
            img = generate(pipe, SCENES[scene], gen_seed(scene, letter, seed), image=img, strength=args.i2i)
        return img

    run_grid(name, make, AMPS, "amp", base_model=args.model)


if __name__ == "__main__":
    main()
