"""Hidden icons instead of hidden letters.

Icons: Google Material Symbols, filled (Apache License 2.0; https://fonts.google.com/icons), fetched as SVG
through the Iconify API into data/icons/material_symbols/. Each class is a one-word object name that is a
single token for Qwen2-VL and Qwen2.5-VL, so the evaluation reads the answer exactly as for letters.

  icon_mask(name, n, frac, center)   like stimuli.letter_mask: a filled silhouette in [0, 1], scaled so that
                                     its area equals the mean area of the 10 letters at the same frac
  python icons.py fetch              download the candidate SVGs (CANDIDATES)
  python icons.py png                save 1024 px PNG renders (used where cairosvg is missing, e.g. AWS)
  python icons.py screen             contact sheet of all candidates (silhouette, 32 px view) and the
                                     pairwise similarity after blurring -> out/icons/screen.jpg, similarity.csv
  python icons.py paint              the painted pilot set: the formal set's 20 SD1.5 bases x ICONS x 7
                                     overlay amplitudes -> data/f2/icons-paint_sd15/ (CPU, a few minutes)
"""
import csv
import sys
from pathlib import Path
from functools import lru_cache

import numpy as np
from PIL import Image

from common import DATA, QC_OUT, SIZE, write_meta

SRC = DATA.parent / "icons" / "material_symbols"
OUT = QC_OUT / "icons"
# class name -> Material Symbols icon name (filled); a class name must be a single Qwen token
CANDIDATES = {
    "star": "star", "heart": "favorite", "house": "home", "car": "directions-car", "tree": "park",
    "fish": "set-meal", "bird": "raven", "bell": "notifications", "apple": "nutrition", "moon": "dark-mode",
    "anchor": "anchor", "cup": "local-cafe", "hand": "front-hand", "boat": "sailing", "leaf": "eco",
    "cloud": "cloud", "rabbit": "cruelty-free", "flower": "local-florist", "plane": "flight", "sun": "sunny",
    "bolt": "bolt", "key": "key", "rocket": "rocket", "castle": "castle", "paw": "pets", "bulb": "lightbulb",
}
ICONS = ["heart", "house", "car", "bird", "apple", "moon", "anchor", "plane", "key", "rocket"]   # lowest worst-pair similarity (screen)
BACKUP = ["star", "sun", "leaf", "hand"]                # replacements if a class fails the clean-icon check


PNG = SRC.parent / "material_symbols_png"   # 1024 px renders of the SVGs, for machines without cairosvg


@lru_cache(maxsize=None)
def _raw(name, n):
    """Silhouette of a class at n x n, alpha in [0, 1], as drawn in the SVG's 24 x 24 box."""
    import io
    try:
        import cairosvg
    except ImportError:   # use the render saved by `python icons.py png` (identical at n = 1024)
        a = Image.open(PNG / f"{CANDIDATES[name]}.png").getchannel("A")
        return np.asarray(a if a.size == (n, n) else a.resize((n, n), Image.LANCZOS), np.float64) / 255.0
    svg = (SRC / f"{CANDIDATES[name]}.svg").read_text().replace('fill="currentColor"', 'fill="#000"')
    png = cairosvg.svg2png(bytestring=svg.encode(), output_width=n, output_height=n)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"), np.float64)[..., 3] / 255.0


def save_png():
    """Save 1024 px renders of every candidate, so icons work where cairosvg is not installed."""
    import io

    import cairosvg
    PNG.mkdir(parents=True, exist_ok=True)
    for icon in sorted(set(CANDIDATES.values())):
        svg = (SRC / f"{icon}.svg").read_text().replace('fill="currentColor"', 'fill="#000"')
        Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg.encode(), output_width=1024, output_height=1024))
                   ).convert("RGBA").save(PNG / f"{icon}.png")
    print(f"{len(set(CANDIDATES.values()))} renders -> {PNG}")


@lru_cache(maxsize=None)
def _letter_area(n, frac):
    from stimuli import LETTERS, letter_mask
    return float(np.mean([letter_mask(L, n, frac=frac).sum() for L in LETTERS]))


@lru_cache(maxsize=None)
def icon_mask(name, n, frac=0.7, center=(0.5, 0.5)):
    """Filled silhouette in [0, 1] on n x n, centered (bounding box) at `center`, with the mean letter area."""
    big = _raw(name, 1024)
    ys, xs = np.nonzero(big > 0.5)
    crop = big[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    s = np.sqrt(_letter_area(n, frac) / (crop.mean() * h * w))          # area of the scaled crop = target
    s = min(s, 0.92 * n / max(h, w))                                     # keep it inside the image
    hh, ww = max(1, round(h * s)), max(1, round(w * s))
    small = np.asarray(Image.fromarray((crop * 255).astype(np.uint8)).resize((ww, hh), Image.LANCZOS),
                       np.float64) / 255.0
    out = np.zeros((n, n))
    y0, x0 = round(center[1] * n - hh / 2), round(center[0] * n - ww / 2)
    ys0, xs0 = max(0, y0), max(0, x0)
    out[ys0:min(n, y0 + hh), xs0:min(n, x0 + ww)] = small[ys0 - y0:min(n, y0 + hh) - y0,
                                                          xs0 - x0:min(n, x0 + ww) - x0]
    return out


def fetch():
    import urllib.request
    SRC.mkdir(parents=True, exist_ok=True)
    for icon in sorted(set(CANDIDATES.values())):
        f = SRC / f"{icon}.svg"
        if not f.exists():
            urllib.request.urlretrieve(f"https://api.iconify.design/material-symbols/{icon}.svg", f)
    print(f"{len(CANDIDATES)} classes in {SRC}")


def similarity(names, n=256, s_frac=0.04):
    """Correlation of every pair of silhouettes after the pixel observer's background removal and blur."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f1"))
    from ideal_observer import BG_SIGMA, blur, unit
    t = []
    for name in names:
        m = icon_mask(name, n)
        m = m - blur(m, BG_SIGMA)
        t.append(unit(blur(m, s_frac)).ravel())
    t = np.stack(t)
    return t @ t.T


def screen():
    from PIL import ImageDraw
    names = list(CANDIDATES)
    OUT.mkdir(parents=True, exist_ok=True)
    tok = {}
    try:
        from transformers import AutoTokenizer
        for m in ("Qwen/Qwen2-VL-2B-Instruct", "Qwen/Qwen2.5-VL-3B-Instruct"):
            tk = AutoTokenizer.from_pretrained(m, local_files_only=True)
            for w in names:
                tok[w] = tok.get(w, True) and all(len(tk.encode(x, add_special_tokens=False)) == 1
                                                  for x in (w, w.capitalize()))
    except OSError:
        pass
    S = similarity(names)
    with open(OUT / "similarity.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow([""] + names)
        for a, row in zip(names, S):
            w.writerow([a] + [f"{x:.3f}" for x in row])
    t, cols = 150, 9
    im = Image.new("RGB", (cols * (2 * t + 12), ((len(names) + cols - 1) // cols) * (t + 34)), "white")
    d = ImageDraw.Draw(im)
    for k, name in enumerate(names):
        x0, y0 = (k % cols) * (2 * t + 12), (k // cols) * (t + 34)
        m = icon_mask(name, 448)
        sil = Image.fromarray((255 - 200 * m).astype(np.uint8)).convert("RGB")
        im.paste(sil.resize((t, t), Image.LANCZOS), (x0, y0))
        im.paste(sil.resize((32, 32), Image.BOX).resize((t, t), Image.BILINEAR), (x0 + t + 2, y0))
        j = np.argsort(S[k])[-2]
        d.text((x0, y0 + t + 2), f"{name} ({CANDIDATES[name]})" + ("" if tok.get(name, True) else " MULTI-TOKEN"),
               fill="black")
        d.text((x0, y0 + t + 16), f"nearest {names[j]} {S[k, j]:.2f}", fill="black")
    im.save(OUT / "screen.jpg", quality=88)
    print(OUT / "screen.jpg")
    sel = [names.index(x) for x in ICONS]
    sub = S[np.ix_(sel, sel)] - np.eye(len(sel)) * 9
    i, j = np.unravel_index(sub.argmax(), sub.shape)
    print(f"ICONS {ICONS}: most similar pair {ICONS[i]}-{ICONS[j]} {sub[i, j]:.3f}; "
          f"mean pairwise {np.mean(sub[sub > -1]):.3f}")
    for k, name in enumerate(names):
        j = np.argsort(S[k])[-2]
        print(f"  {name:8s} nearest {names[j]:8s} {S[k, j]:.3f}" + ("" if tok.get(name, True) else "  multi-token"))


def overlay(base, m, amp):
    """method_overlay.overlay with a given mask (same edge blur, same amplitude scale)."""
    from scipy.ndimage import gaussian_filter
    from method_overlay import BLUR
    m = gaussian_filter(m, BLUR * m.shape[0])
    x = np.asarray(base, np.float32) / 255.0
    x = x - 2 * amp * (m - m.mean())[..., None]
    return Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8))


def paint(name="icons-paint_sd15"):
    """Same grid as formal-paint_sd15 (formal_camo.py), with icons for letters."""
    from common import image_name, load_rgb
    from formal_camo import F_SCENES, F_SEEDS
    from method_overlay_wide import AMPS_WIDE
    bases = DATA / "bases" / "sd15"   # the formal set's bases (AWS); a local copy is data/f2/bases_aws_sd15
    if not (bases / "forest_k0.png").exists():
        bases = DATA / "bases_aws_sd15"
    out, rows = DATA / name, []
    out.mkdir(parents=True, exist_ok=True)
    for scene in F_SCENES:
        for seed in F_SEEDS:
            base = load_rgb(bases / f"{scene}_k{seed}.png")
            for icon in ICONS:
                m = icon_mask(icon, SIZE)
                for level, amp in enumerate(AMPS_WIDE):
                    f = image_name(scene, icon, seed, level)
                    if not (out / f).exists():
                        overlay(base, m, amp).save(out / f)
                    rows.append(dict(file=f, method=name, scene=scene, letter=icon, seed=seed, level=level,
                                     param=amp, param_name="amp", base=f"bases/sd15/{scene}_k{seed}.png"))
    write_meta(rows, out)
    print(f"{name}: {len(rows)} images -> {out}")


if __name__ == "__main__":
    {"fetch": fetch, "png": save_png, "screen": screen, "paint": paint}[sys.argv[1]]()
