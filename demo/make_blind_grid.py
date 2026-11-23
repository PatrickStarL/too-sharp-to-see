"""Blind test as two labeled grids (native + coarse) so ordering is unambiguous.

Each cell is shown at 1:1 (224 px) with its number drawn above it. Answer the
native grid first, then look at the coarse grid. Key goes to key.json.
Usage: python make_blind_grid.py [out_dir] [seed] [coarse_px]
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from stimuli import LETTERS, _font, hidden_letter, hybrid_letters, small_letter, view

CELL, PAD, LABEL, COLS = 224, 8, 22, 4


def build_trials(rng):
    trials = []
    for s in [0.04, 0.08, 0.12, 0.2]:
        for _ in range(3):
            L = str(rng.choice(LETTERS))
            trials.append(dict(kind="hidden", strength=s, answer=L, img=hidden_letter(L, s, seed=int(rng.integers(1e6)))))
    for _ in range(2):  # catch trials: texture only
        trials.append(dict(kind="hidden", strength=0.0, answer="none", img=hidden_letter("A", 0.0, seed=int(rng.integers(1e6)))))
    for _ in range(2):
        lo, hi = rng.choice(len(LETTERS), 2, replace=False)
        trials.append(dict(kind="hybrid", answer=f"low={LETTERS[lo]} high={LETTERS[hi]}", img=hybrid_letters(LETTERS[lo], LETTERS[hi])))
    return [trials[i] for i in rng.permutation(len(trials))]


def grid(imgs):
    rows = (len(imgs) + COLS - 1) // COLS
    W, H = COLS * (CELL + PAD) + PAD, rows * (CELL + PAD + LABEL) + PAD
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for i, im in enumerate(imgs):
        r, c = divmod(i, COLS)
        x, y = PAD + c * (CELL + PAD), PAD + r * (CELL + PAD + LABEL)
        d.text((x, y), f"#{i + 1}", fill=(200, 0, 0), font=_font(18))
        canvas.paste(im, (x, y + LABEL))
    return canvas


def main(out, seed, coarse_px):
    out.mkdir(parents=True, exist_ok=True)
    trials = build_trials(np.random.default_rng(seed))
    grid([t["img"] for t in trials]).save(out / "grid_native.png")
    grid([view(t["img"], coarse_px).resize((CELL, CELL), Image.BILINEAR) for t in trials]).save(out / "grid_coarse.png")
    key = {f"#{i + 1}": {k: v for k, v in t.items() if k != "img"} for i, t in enumerate(trials)}
    (out / "key.json").write_text(json.dumps(key, indent=1))
    print(f"wrote {len(trials)} trials to {out}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(Path(a[0]) if a else Path(__file__).parent / "out" / "blind2",
         int(a[1]) if len(a) > 1 else 777, int(a[2]) if len(a) > 2 else 16)
