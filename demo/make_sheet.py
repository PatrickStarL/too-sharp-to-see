"""Render a contact sheet of the stimuli (no model needed).

Rows: strength / condition. Columns: viewing scale. Each cell is upsampled
back to the same display size so you can compare what a model would see.
Usage: python make_sheet.py [out_dir]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from stimuli import hidden_letter, hybrid_letters, small_letter, view

SCALES = [224, 64, 32, 16]


def show(ax, img, px, title=None):
    ax.imshow(view(img, px).resize((224, 224), Image.NEAREST if px < 32 else Image.BILINEAR))
    ax.set_xticks([]), ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8)


def main(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        ("hidden 'R' s=0.04 noise", hidden_letter("R", 0.04, kind="noise")),
        ("hidden 'R' s=0.12 noise", hidden_letter("R", 0.12, kind="noise")),
        ("hidden 'K' s=0.12 grating", hidden_letter("K", 0.12, kind="grating")),
        ("hybrid low='O' high='X'", hybrid_letters("O", "X")),
        ("control: small 'M'", small_letter("M")),
    ]
    fig, axes = plt.subplots(len(rows), len(SCALES), figsize=(2 * len(SCALES), 2.1 * len(rows)))
    for r, (name, img) in enumerate(rows):
        for c, px in enumerate(SCALES):
            show(axes[r, c], img, px, f"view {px}px" if r == 0 else None)
        axes[r, 0].set_ylabel(name, fontsize=8)
    fig.tight_layout()
    path = out_dir / "stimuli_sheet.png"
    fig.savefig(path, dpi=110)
    print(f"saved {path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "out")
