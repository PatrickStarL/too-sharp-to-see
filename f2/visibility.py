"""Difficulty and quality metrics for one hidden-letter image.

All metrics compare the image with the letter mask; `ref` is the letter-free image of the same
(scene, letter, seed) group, i.e. its level 0. Luminance arrays are 512 x 512 floats in [0, 1].

  lp_corr     corr(low-pass image, low-pass mask). Negative = letter darker than surroundings.
  lp_signal   |lp_corr - lp_corr(ref)|. MAIN DIFFICULTY AXIS: how much letter-shaped low-frequency
              signal was added, relative to the scene's own clutter. (Correlating the difference
              image img - ref with the mask instead would be ~1 at every level for the overlay
              method, so it measures shape, not visibility.)
  edge_corr   |corr(high-pass image, high-pass mask)|: a sharp letter outline in the fine detail.
  tex_gap     |log texture energy inside vs outside the letter| minus the same for ref: the letter
              shows up as different texture (typical for inpainting).
  hp_drift    rms(high-pass img - high-pass ref) / rms(high-pass ref): how much of the fine detail
              changed compared with level 0. ~0 means "only the hidden letter changed".
  tm_correct  1 if template matching on a 32 px view picks the right symbol among its set
              (10 letters, chance 0.10; or 8 digits, chance 0.125).
  tm_margin   |corr with true template| - best |corr| with any other template.
"""
from functools import lru_cache

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from common import SIZE, mask, symbol_set

SIG_LP = SIZE / 64   # 8 px: keeps roughly what survives a 32 px view
SIG_HP = SIZE / 256  # 2 px: fine texture
TM_PX = 32


def _corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12))


def _hp(x):
    return x - gaussian_filter(x, SIG_HP)


def _small(x, px=TM_PX):
    return np.asarray(Image.fromarray(np.asarray(x, np.float32)).resize((px, px), Image.BOX), np.float32)


@lru_cache(maxsize=None)
def _tmpl(letter):
    m = mask(letter)
    return dict(lp=gaussian_filter(m, SIG_LP), hp=_hp(m), inside=m > 0.5, small=_small(m))


def _tex_log_ratio(x, inside):
    e = _hp(x) ** 2
    return float(np.log((e[inside].mean() + 1e-8) / (e[~inside].mean() + 1e-8)))


def template_match(x, letter):
    v = _small(x)
    scores = {L: abs(_corr(v, _tmpl(L)["small"])) for L in symbol_set(letter)}
    best = max(scores, key=scores.get)
    other = max(s for L, s in scores.items() if L != letter)
    return int(best == letter), scores[letter] - other


def metrics(img, ref, letter):
    t = _tmpl(letter)
    lp_img = _corr(gaussian_filter(img, SIG_LP), t["lp"])
    lp_ref = _corr(gaussian_filter(ref, SIG_LP), t["lp"])
    hp_img, hp_ref = _hp(img), _hp(ref)
    tm_ok, tm_margin = template_match(img, letter)
    return dict(
        lp_corr=lp_img,
        lp_signal=abs(lp_img - lp_ref),
        edge_corr=abs(_corr(hp_img, t["hp"])),
        tex_gap=abs(_tex_log_ratio(img, t["inside"])) - abs(_tex_log_ratio(ref, t["inside"])),
        hp_drift=float(np.sqrt(((hp_img - hp_ref) ** 2).mean() / ((hp_ref ** 2).mean() + 1e-12))),
        tm_correct=tm_ok,
        tm_margin=tm_margin,
    )
