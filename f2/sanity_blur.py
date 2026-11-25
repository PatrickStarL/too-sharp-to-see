"""Ceiling check: can Qwen read a SOFT-EDGED letter at all, with no scene around it?

On F2 overlay images, 32 px template matching finds the letter 94% of the time at the top level,
but Qwen2-VL-2B stays at 0.3-0.4. This test removes the scene: the same blurred letter, darkened
on plain mid-gray with the overlay formula, at several edge blurs and amplitudes.

  - If Qwen fails here too at the current blur (0.03), the soft letter edge is the bottleneck:
    no generation method will lift F2 off chance until the letter is rendered differently.
  - If Qwen reads it here, the scene texture is what hides it, and choosing a method makes sense.

Same model, prompt, views and 4-way letter options as eval_f2.py.
Usage: python sanity_blur.py        -> out/sanity_blur/{sanity_blur.csv, sanity_blur.png}
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from common import LETTERS, QC_OUT, mask, options_for
from eval_f2 import VIEWS, Qwen, pick, view

BLURS = [0.0, 0.01, 0.02, 0.03, 0.05]          # 0.03 = method_overlay.BLUR
AMPS = [0.0, 0.02, 0.04, 0.07, 0.11, 0.17, 0.25, 0.35]  # overlay_sd15 levels, plus one stronger
GRAY = 0.5


def stimulus(letter, blur, amp):
    m = mask(letter, blur=blur)
    x = GRAY - 2 * amp * (m - m.mean())          # the overlay formula, on a flat gray base
    return Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8)).convert("RGB")


def main():
    model = Qwen()
    rows = []
    for blur in BLURS:
        for amp in AMPS:
            for L in LETTERS:
                opts, _ = options_for(f"grayblur_{L}_{blur}_{amp}", L)
                img = stimulus(L, blur, amp)
                for vname, px in VIEWS.items():
                    lp, mass, _, _ = model.ask(view(img, px), opts)
                    rows.append(dict(blur=blur, amp=amp, letter=L, view=vname, options="".join(opts),
                                     pred=pick(lp, opts), correct=int(pick(lp, opts) == L), mass=round(mass, 4)))
        print(f"  blur {blur} done")
    out = QC_OUT / "sanity_blur"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sanity_blur.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\nraw 4-way accuracy (chance 0.25), rows = edge blur, columns = amplitude " + " ".join(map(str, AMPS)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (vname, _) in zip(axes, VIEWS.items()):
        for blur in BLURS:
            acc = [np.mean([r["correct"] for r in rows if r["blur"] == blur and r["amp"] == a and r["view"] == vname])
                   for a in AMPS]
            print(f"  {vname:6s} blur {blur:<5} " + " ".join(f"{a:.2f}" for a in acc))
            ax.plot(AMPS, acc, "o-", ms=4, lw=1.5, label=f"edge blur {blur}" + ("  (overlay)" if blur == 0.03 else ""))
        ax.axhline(0.25, ls=":", c="gray", lw=1)
        ax.set(title=f"blurred letter on gray, {vname} view", xlabel="amplitude (overlay formula)", ylim=(0, 1.03))
    axes[0].set_ylabel("Qwen2-VL-2B accuracy (4-way, raw)")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "sanity_blur.png", dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()
