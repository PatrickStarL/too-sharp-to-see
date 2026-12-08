"""F2 method: redraw only the letter region of a fixed base scene with an inpainting model, so the
letter is made of scene content (e.g. darker trees) instead of a painted-on shadow.

The letter region is first darkened by `dark` (the difficulty knob, one value per level), then that
region is redrawn with a fixed inpainting strength. The mask is the letter shape with a blurred edge.
After generation, everything outside the mask is pasted back from the base, so the rest of the
image is exactly the base scene. Level 0 (dark 0) is inpainted the same way, without darkening.

Usage:
  python method_inpaint_darken.py --model sd15               -> data/f2/inpaint-s0.5_sd15
  python method_inpaint_darken.py --model sd15 --strength 0.75 --mask-blur 0.04
"""
import argparse

import numpy as np
from PIL import Image

from common import SCENES, gen_seed, mask, method_name, run_grid
from models import MODELS, generate, load

LEVELS = [0.0, 0.03, 0.06, 0.1, 0.15, 0.22, 0.3]   # darkening of the letter region before inpainting


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sd15", choices=list(MODELS))
    ap.add_argument("--strength", type=float, default=0.5, help="inpainting strength inside the letter")
    ap.add_argument("--mask-blur", type=float, default=0.02, help="Gaussian sigma of the mask edge, fraction of size")
    args = ap.parse_args()
    tag = f"inpaint-s{args.strength:g}" + (f"-b{args.mask_blur:g}" if args.mask_blur != 0.02 else "")
    name = method_name(tag, args.model)
    pipe = load(args.model, "inpaint")

    def make(scene, letter, seed, level, param, base):
        # level 0 (dark 0) is inpainted too, with the same mask and seed, so every level goes through the
        # same processing. If level 0 is already recognisable, the inpainting itself leaks the shape
        # (see qwen_raw_level0_* and tm_acc_level0 in the QC summary).
        m = mask(letter, blur=args.mask_blur)
        m = np.clip(m / max(m.max(), 1e-6), 0, 1)
        b = np.asarray(base, np.float32) / 255.0
        init = Image.fromarray((np.clip(b - param * m[..., None], 0, 1) * 255).round().astype(np.uint8))
        out = generate(pipe, SCENES[scene], gen_seed(scene, letter, seed), image=init,
                       mask_image=Image.fromarray((m * 255).astype(np.uint8)), strength=args.strength)
        g = np.asarray(out.convert("RGB"), np.float32) / 255.0
        x = m[..., None] * g + (1 - m[..., None]) * b          # paste back everything outside the letter
        return Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8))

    run_grid(name, make, LEVELS, "dark", base_model=args.model)


if __name__ == "__main__":
    main()
