"""F2 method (planned "controlnet-v1"): redraw a fixed base scene with img2img, guided by the letter
through QR Code Monster ControlNet. The redraw keeps the scene realistic; the ControlNet makes the
scene's own elements (trees, roofs, rocks) arrange into the letter.

Difficulty knob: ControlNet conditioning scale. Level 0 (scale 0) is the same redraw with the same
noise seed but no letter guidance, so all 7 levels share everything except the letter strength.
Optional --overlay darkens a blurred letter on the input first (default 0 = off).

Usage:
  python method_cn_redraw.py --model sd15 --strength 0.6       -> data/f2/cnredraw-s0.6_sd15
  python method_cn_redraw.py --model rv51 --strength 0.6       -> data/f2/cnredraw-s0.6_rv51
  python method_cn_redraw.py --model sd15 --strength 0.6 --end 0.6   (ControlNet only in the first 60% of steps)
"""
import argparse

import numpy as np
from PIL import Image

from common import SCENES, gen_seed, mask, method_name, run_grid
from models import MODELS, generate, load

LEVELS = [0.0, 0.3, 0.5, 0.7, 0.9, 1.1, 1.4]   # controlnet_conditioning_scale


def control_image(letter):
    """Black letter on mid-gray (#808080), as recommended for QR Code Monster v2."""
    m = mask(letter)
    return Image.fromarray((128 * (1 - m)).astype(np.uint8)).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sd15", choices=list(MODELS))
    ap.add_argument("--strength", type=float, default=0.6, help="img2img strength of the redraw")
    ap.add_argument("--end", type=float, default=1.0, help="control_guidance_end (fraction of steps with ControlNet)")
    ap.add_argument("--levels", default=",".join(f"{a:g}" for a in LEVELS), help="7 comma-separated scales")
    args = ap.parse_args()
    levels = [float(a) for a in args.levels.split(",")]
    tag = f"cnredraw-s{args.strength:g}" + (f"-e{args.end:g}" if args.end < 1 else "")
    name = method_name(tag, args.model)
    pipe = load(args.model, "cn_img2img")

    def make(scene, letter, seed, level, param, base):
        return generate(pipe, SCENES[scene], gen_seed(scene, letter, seed), image=base,
                        control_image=control_image(letter), strength=args.strength,
                        controlnet_conditioning_scale=param, control_guidance_end=args.end)

    run_grid(name, make, levels, "cn_scale", base_model=args.model)


if __name__ == "__main__":
    main()
