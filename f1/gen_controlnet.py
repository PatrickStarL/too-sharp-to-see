"""Generate a ControlNet (SD1.5 + QR-Code-Monster v2) hidden-letter strength sweep (stimulus family F2).

For each (scene, letter) the seed and prompt are fixed, and only controlnet_conditioning_scale
changes, so images along the strength axis are matched. Strength 0 disables the ControlNet and
gives content-free images (one per scene x letter) for bias calibration.
Writes PNGs + meta.csv to --out (default data/controlnet_sweep in the repository) and a contact sheet to
f1/out/controlnet/. Existing files are skipped, so the script can be resumed.

Usage:
  python gen_controlnet.py --pilot          # 1 letter x all scenes x all strengths, quick check
  python gen_controlnet.py                  # full sweep
"""
import argparse
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from diffusers import ControlNetModel, DPMSolverMultistepScheduler, StableDiffusionControlNetPipeline
from PIL import Image

from stimuli import LETTERS, letter_mask

SD = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CN = "monster-labs/control_v1p_sd15_qrcode_monster"
SCENES = [
    "a dense pine forest seen from above, highly detailed photograph",
    "a medieval village with stone houses, trees and winding streets, aerial view, highly detailed photograph",
]
NEG = "text, letters, words, typography, watermark, signature, lowres, blurry, deformed"
STRENGTHS = [0.0, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0]
N_SEEDS = 2
SIZE, STEPS, CFG = 512, 25, 7.5
HERE = Path(__file__).parent


def control_image(letter, size=SIZE):
    """Black letter on mid-gray (#808080), as recommended for QR-Code-Monster v2 blending."""
    m = letter_mask(letter, size, frac=0.7)
    return Image.fromarray((128 * (1 - m)).astype(np.uint8)).convert("RGB")


def load_pipe():
    cn = ControlNetModel.from_pretrained(CN, subfolder="v2", torch_dtype=torch.float16)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        SD, controlnet=cn, torch_dtype=torch.float16, variant="fp16",
        safety_checker=None, requires_safety_checker=False)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to("cuda")


def fname(si, L, k, s):
    return f"scene{si}_{L}_k{k}_s{s:.1f}.png"


def seed_of(si, L, k):
    return 1000 * si + 100 * k + LETTERS.index(L)


def contact_sheet(out_dir, letter, path):
    """Rows: each scene at native view and at a 32 px step-back view. Columns: strengths."""
    fig, axes = plt.subplots(2 * len(SCENES), len(STRENGTHS), figsize=(1.35 * len(STRENGTHS), 1.45 * 2 * len(SCENES)))
    for si in range(len(SCENES)):
        for ci, s in enumerate(STRENGTHS):
            im = Image.open(out_dir / fname(si, letter, 0, s))
            for r, view in enumerate([im, im.resize((32, 32), Image.BOX).resize(im.size, Image.BILINEAR)]):
                ax = axes[2 * si + r, ci]
                ax.imshow(view)
                ax.set_xticks([]), ax.set_yticks([])
                if 2 * si + r == 0:
                    ax.set_title(f"scale {s:.1f}", fontsize=8)
                if ci == 0:
                    ax.set_ylabel(f"scene{si}\n{'native' if r == 0 else '32px view'}", fontsize=7)
    fig.suptitle(f"QR-Code-Monster v2 strength sweep, hidden letter '{letter}'", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--out", default=str(HERE.parent / "data" / "controlnet_sweep"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (HERE / "out" / "controlnet").mkdir(parents=True, exist_ok=True)
    letters = ["R"] if args.pilot else LETTERS
    seeds = [0] if args.pilot else list(range(N_SEEDS))

    jobs = [(si, L, k, s) for si in range(len(SCENES)) for L in letters for k in seeds for s in STRENGTHS
            if not (out / fname(si, L, k, s)).exists()]
    print(f"{len(jobs)} images to generate -> {out}")
    if jobs:
        pipe = load_pipe()
        t0 = time.time()
        for n, (si, L, k, s) in enumerate(jobs, 1):
            seed = seed_of(si, L, k)
            img = pipe(SCENES[si], negative_prompt=NEG, image=control_image(L), controlnet_conditioning_scale=s,
                       num_inference_steps=STEPS, guidance_scale=CFG, height=SIZE, width=SIZE,
                       generator=torch.Generator("cuda").manual_seed(seed)).images[0]
            img.save(out / fname(si, L, k, s))
            if n == 1 or n % 40 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"  {n}/{len(jobs)}  {el / n:.1f} s/img  eta {el / n * (len(jobs) - n) / 60:.1f} min", flush=True)

    with open(out / "meta.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "scene", "letter", "seed_idx", "seed", "strength"])
        for si in range(len(SCENES)):
            for L in LETTERS:
                for k in range(N_SEEDS):
                    for s in STRENGTHS:
                        f = out / fname(si, L, k, s)
                        if f.exists():
                            w.writerow([f.name, si, L, k, seed_of(si, L, k), s])
    for L in letters[:3]:
        contact_sheet(out, L, HERE / "out" / "controlnet" / f"sheet_{L}.png")
    print("contact sheet(s) saved to", HERE / "out" / "controlnet")


if __name__ == "__main__":
    main()
