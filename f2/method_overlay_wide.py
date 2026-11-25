"""F2 method: method_overlay with amplitudes up to 1.0, plus a pre-darkened inpainting variant.

method_overlay.AMPS stops at 0.25, where Qwen2-VL-2B is still near chance in both views. This script
reuses method_overlay.overlay unchanged and only widens the levels, to find where Qwen starts to read
the letter.

  wide (default)   overlay(base, letter, amp) at AMPS_WIDE        -> data/f2/overlay-wide_sd15
  --inpaint        the same overlay, then the letter region is inpainted at strength 0.5 with the
                   scene prompt and pasted back through the soft mask. Level 0 is redrawn too, with
                   the same seed, so only the amplitude differs between levels.
                                                                   -> data/f2/overlay-inpaint0.5_sd15
                   (Plain inpainting, method_inpaint.py, leaves no visible letter: SD inpainting
                   matches the brightness around the hole. Starting from a darkened letter keeps the
                   low frequencies; in the 11-25 pilot the result looked and scored like plain overlay.)

  --i2i S          the same overlay, then the whole image is redrawn with img2img at strength S
                   (as method_overlay --i2i). Higher S turns the dark letter into scene content:
                   same contrast in, more camouflage out.  -> data/f2/overlay-wide-i2i<S>_sd15

Usage:
  python method_overlay_wide.py --model sd15
  python method_overlay_wide.py --model sd15 --inpaint
  python method_overlay_wide.py --model sd15 --i2i 0.55
then, as for every method: check_data.py <name>, eval_f2.py <name>, qc_report.py <name>.

At amp >= 0.55 the letter is clipped to black, so it is no longer hidden; the informative range for
Qwen in the 11-25 pilot was about 0.1-0.55.
"""
import argparse

import numpy as np
from PIL import Image

from common import SCENES, gen_seed, mask, method_name, run_grid
from method_overlay import BLUR, overlay

AMPS_WIDE = [0.0, 0.11, 0.25, 0.4, 0.55, 0.75, 1.0]
INPAINT_STRENGTH = 0.5
REDRAW_THRESHOLD = 0.1        # the pipeline redraws where the soft mask > this, as in method_inpaint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sd15", help="model of the base scenes, and of the inpainting")
    ap.add_argument("--inpaint", action="store_true", help="inpaint the darkened letter region")
    ap.add_argument("--i2i", type=float, default=0.0,
                    help="img2img strength for the whole image after the overlay, as in method_overlay "
                         "(0 = no redraw); every level of a group, level 0 included, uses the same seed")
    args = ap.parse_args()

    if args.i2i:
        from models import generate, load
        pipe = load(args.model, "img2img")

        def make_i2i(scene, letter, seed, level, param, base):
            return generate(pipe, SCENES[scene], gen_seed(scene, letter, seed),
                            image=overlay(base, letter, param), strength=args.i2i)

        run_grid(method_name(f"overlay-wide-i2i{args.i2i:g}", args.model), make_i2i, AMPS_WIDE, "amp",
                 base_model=args.model)
        return

    if not args.inpaint:
        run_grid(method_name("overlay-wide", args.model),
                 lambda scene, letter, seed, level, param, base: overlay(base, letter, param),
                 AMPS_WIDE, "amp", base_model=args.model)
        return

    from models import generate, load
    pipe = load(args.model, "inpaint")

    def make(scene, letter, seed, level, param, base):
        dark = overlay(base, letter, param)
        m = mask(letter, blur=BLUR)
        red = generate(pipe, SCENES[scene], gen_seed(scene, letter, seed), image=dark,
                       mask_image=Image.fromarray(((m > REDRAW_THRESHOLD) * 255).astype(np.uint8)),
                       strength=INPAINT_STRENGTH)
        d = np.asarray(dark, np.float32)
        x = d + m[..., None] * (np.asarray(red.convert("RGB"), np.float32) - d)
        return Image.fromarray(np.clip(x, 0, 255).round().astype(np.uint8))

    run_grid(method_name(f"overlay-inpaint{INPAINT_STRENGTH:g}", args.model), make, AMPS_WIDE, "amp",
             base_model=args.model)


if __name__ == "__main__":
    main()
