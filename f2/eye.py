"""Naked-eye visibility of the hidden letter, in detection-threshold units (no human data needed).

Idea (standard contrast-masking model): a person at normal viewing distance notices the letter when its
luminance contrast is well above their detection threshold, and fine texture around the letter raises that
threshold (contrast masking: Legge & Foley 1980; Foley 1994; the same rule that just-noticeable-difference maps
use to hide watermarks, e.g. Chou & Li 1995). Squinting, or the 32 px view, removes that texture, which is why a
well-hidden letter appears. The image is compared with its letter-free twin (level 0, same seed), so only the
letter-shaped contrast that the method added counts.

  C       Weber contrast: linear luminance / local mean luminance - 1
  a       letter contrast: least-squares weight of the zero-mean letter template in the low-passed C
          (low pass ~ what survives the 32 px view). Negative = darker letter. contrast = a(image) - a(twin)
  tex     local texture contrast: RMS of the band-passed C (detail between 1 px and the 32 px view's cut-off,
          i.e. what squinting removes) in a 16 px window
  thr     local threshold: sqrt(C0^2 + (K * tex)^2), C0 = threshold on a flat field
  eye     |contrast| * sqrt(mean over the letter's edges of 1 / thr^2)
          (Minkowski pooling with beta 2: the least masked parts of the outline dominate)
          ~1 = at threshold; >3 = obvious at a glance

C0 and K are fixed constants, not fitted to our data: C0 = 0.02 (2 % contrast, a large low-frequency pattern on
a flat field) and K = 1 (threshold proportional to the masking contrast).
Limit: the model assumes the texture is unrelated to the letter (it masks the letter). When the texture itself
draws the letter, as in ControlNet QR images (letter-shaped hedges, rocks, colour regions), eye badly underrates
visibility (land-qr_sdxl u099 X: eye 1.0, obvious at a glance). Use eye only for shading-type letters.
Check: python eye.py FOLDER ...   -> per-level medians of eye, contrast and tex
"""
import sys
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter

from common import DATA, SIZE, load_rgb, mask, read_meta

C0 = 0.02
K = 1.0
SIG_LP = SIZE / 64        # 8 px: roughly what survives the 32 px view
SIG_FINE = 1.0            # finer than this is pixel noise, not texture
SIG_WIN = SIZE / 32       # 16 px: neighbourhood over which texture masks
SIG_ADAPT = 0.15 * SIZE   # local adaptation luminance


def linear_lum(path):
    a = np.asarray(load_rgb(path), np.float32) / 255.0
    a = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    return a @ np.array([0.2126, 0.7152, 0.0722], np.float32)


@lru_cache(maxsize=None)
def template(letter):
    """Zero-mean letter template, its energy, and weights along the letter's (soft) outline."""
    m = mask(letter, blur=0.03)
    t = m - m.mean()
    gy, gx = np.gradient(gaussian_filter(m, SIG_LP))
    w = np.hypot(gx, gy)
    return t, float((t * t).sum()), w / w.sum()


def parts(path, letter):
    y = linear_lum(path)
    c = y / (gaussian_filter(y, SIG_ADAPT) + 1e-3) - 1
    t, tt, w = template(letter)
    a = float((gaussian_filter(c, SIG_LP) * t).sum() / tt)
    band = gaussian_filter(c, SIG_FINE) - gaussian_filter(c, SIG_LP)
    tex = np.sqrt(gaussian_filter(band ** 2, SIG_WIN))
    thr = np.sqrt(C0 ** 2 + (K * tex) ** 2)
    return a, float(np.sqrt((w / thr ** 2).sum())), float(np.sqrt((w * tex ** 2).sum()))


def visibility(path, letter, twin_path):
    a, inv_thr, tex = parts(path, letter)
    a0 = parts(twin_path, letter)[0]
    return dict(eye=abs(a - a0) * inv_thr, eye_contrast=a - a0, eye_tex=tex)


def for_rows(rows, root):
    """{file: dict(eye, eye_contrast, eye_tex)} for rows (file, scene, letter, level) of one folder;
    each scene's level 0 is the twin. Every image is read once."""
    p = {r["file"]: parts(root / r["file"], r["letter"]) for r in rows}
    twin = {r["scene"]: p[r["file"]][0] for r in rows if r["level"] == 0}
    return {r["file"]: dict(eye=abs(p[r["file"]][0] - twin[r["scene"]]) * p[r["file"]][1],
                            eye_contrast=p[r["file"]][0] - twin[r["scene"]], eye_tex=p[r["file"]][2])
            for r in rows}


def main():
    for name in sys.argv[1:]:
        rows = read_meta(DATA / name)
        es = for_rows(rows, DATA / name)
        by = {}
        for r in rows:
            if r["level"]:
                by.setdefault(r["level"], []).append(es[r["file"]])
        print(name)
        for L, es in sorted(by.items()):
            print(f"  level {L}: eye {np.median([e['eye'] for e in es]):5.1f}   "
                  f"|contrast| {np.median([abs(e['eye_contrast']) for e in es]):.3f}   "
                  f"tex {np.median([e['eye_tex'] for e in es]):.3f}   (n={len(es)})")


if __name__ == "__main__":
    main()
