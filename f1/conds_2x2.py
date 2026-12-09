"""The four F1 2x2 conditions and the stimulus grid, without torch, so CPU analyses can rebuild the exact
images that run_2x2.py, run_2x2_3b.py and run_2x2_window.py showed the models (see snr_2x2.py)."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from stimuli import LETTERS, hidden_letter

STRENGTHS = [0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.30]
LP_SIGMA = 4.0  # px at 448; removes the 4-px binary texture (fundamental 1/8 cyc/px), keeps the letter


def lowpass(im, sigma=LP_SIGMA):
    a = np.asarray(im.convert("L"), dtype=np.float32)
    return Image.fromarray(np.clip(gaussian_filter(a, sigma), 0, 255).astype(np.uint8), "L").convert("RGB")


CONDS = {
    "A: 448 full": lambda im: im,
    "B: 448 low-pass": lambda im: lowpass(im),
    "C: 112 low-pass": lambda im: lowpass(im).resize((112, 112), Image.BOX),
    "D: 112 full": lambda im: im.resize((112, 112), Image.NEAREST),
}


def stimulus(letter_index, strength, seed):
    """The 448 px base image of one trial: seed = 0 .. n_seeds-1, as in run_2x2.main."""
    return hidden_letter(LETTERS[letter_index], strength, size=448, seed=1000 + seed * 100 + letter_index, cell=4)


def hf_fraction(img):
    """Share of pixel variance at scales finer than 1/56 of the image width (same relative scale for all sizes)."""
    a = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    hp = a - gaussian_filter(a, sigma=a.shape[0] / 56)
    return float(hp.var() / max(a.var(), 1e-8))
