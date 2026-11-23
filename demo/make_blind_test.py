"""Blind test set for a human or a large VLM looking at the images directly.

Writes shuffled, neutrally named images plus a key file. Look at native/ first
and record answers, then coarse/ (same images viewed at 16 px), then score.
Images are upscaled 3x with NEAREST so no viewer-side resize blurs them.
Usage: python make_blind_test.py [out_dir] [seed]
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from stimuli import LETTERS, hidden_letter, hybrid_letters, small_letter, view

UPSCALE = 3


def save(img, path, coarse_px=None):
    if coarse_px:
        img = view(img, coarse_px).resize(img.size, Image.BILINEAR)
    img.resize((img.size[0] * UPSCALE, img.size[1] * UPSCALE), Image.NEAREST).save(path)


def main(out, seed):
    rng = np.random.default_rng(seed)
    trials = []
    for s in [0.04, 0.08, 0.12, 0.2]:
        for _ in range(3):
            L = str(rng.choice(LETTERS))
            trials.append(dict(kind="hidden", strength=s, answer=L,
                               img=hidden_letter(L, s, seed=int(rng.integers(1e6)))))
    for _ in range(2):  # catch trials: no letter at all
        trials.append(dict(kind="hidden", strength=0.0, answer="none",
                           img=hidden_letter("A", 0.0, seed=int(rng.integers(1e6)))))
    for _ in range(4):
        lo, hi = rng.choice(len(LETTERS), 2, replace=False)
        trials.append(dict(kind="hybrid", low=LETTERS[lo], high=LETTERS[hi],
                           answer=f"low={LETTERS[lo]} high={LETTERS[hi]}",
                           img=hybrid_letters(LETTERS[lo], LETTERS[hi])))
    for _ in range(2):
        L = str(rng.choice(LETTERS))
        trials.append(dict(kind="small", answer=L, img=small_letter(L, seed=int(rng.integers(1e6)))))

    order = rng.permutation(len(trials))
    (out / "native").mkdir(parents=True, exist_ok=True)
    (out / "coarse").mkdir(parents=True, exist_ok=True)
    key = {}
    for i, idx in enumerate(order, 1):
        t = trials[idx]
        name = f"img_{i:02d}.png"
        save(t["img"], out / "native" / name)
        save(t["img"], out / "coarse" / name, coarse_px=16)
        key[name] = {k: v for k, v in t.items() if k != "img"}
    (out / "key.json").write_text(json.dumps(key, indent=1))
    print(f"wrote {len(key)} images to {out} (key in key.json, do not open before answering)")


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "out" / "blind"
    main(out, int(sys.argv[2]) if len(sys.argv) > 2 else 2026)
