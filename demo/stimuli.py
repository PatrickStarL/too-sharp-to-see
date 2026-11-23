"""Parametric stimuli whose content lives only in low spatial frequencies.

hidden_letter: a large letter carried by a smooth low-frequency luminance
    modulation, buried under a high-contrast high-frequency texture.
    `strength` controls how visible the letter is.
hybrid_letters: low-frequency letter A + high-frequency letter B
    (classic hybrid image). `sigma` sets the frequency split.
small_letter: control set where the content is fine detail (a small,
    clean letter), so aggressive downscaling should hurt.
view: simulate viewing at a coarser scale (squinting / stepping back).
"""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

LETTERS = list("AEHKMORSTX")  # 10 classes with distinct shapes -> chance = 10%
FONT_CANDIDATES = ["C:/Windows/Fonts/arialbd.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"]


@lru_cache(maxsize=None)
def _font(px):
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, px)
        except OSError:
            continue
    return ImageFont.load_default(size=px)


def letter_mask(letter, size, frac=0.8, center=(0.5, 0.5)):
    """Binary mask (float32, 0..1) of `letter` with height ~ frac * size."""
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    font = _font(max(4, int(size * frac)))
    x0, y0, x1, y1 = draw.textbbox((0, 0), letter, font=font)
    cx, cy = center[0] * size, center[1] * size
    draw.text((cx - (x0 + x1) / 2, cy - (y0 + y1) / 2), letter, fill=255, font=font)
    return np.asarray(img, dtype=np.float32) / 255.0


def texture(size, kind, rng, cell=2):
    """Zero-mean high-frequency texture in [-1, 1]."""
    if kind == "noise":
        n = (size + cell - 1) // cell
        t = rng.choice([-1.0, 1.0], size=(n, n)).repeat(cell, 0).repeat(cell, 1)
        return t[:size, :size].astype(np.float32)
    if kind == "grating":
        # patchwork of randomly oriented fine gratings (period ~4 px)
        yy, xx = np.mgrid[:size, :size].astype(np.float32)
        out = np.zeros((size, size), np.float32)
        patch = 16
        for i in range(0, size, patch):
            for j in range(0, size, patch):
                th = rng.uniform(0, np.pi)
                ph = rng.uniform(0, 2 * np.pi)
                sl = np.s_[i:i + patch, j:j + patch]
                out[sl] = np.sign(np.sin(2 * np.pi / 4 * (xx[sl] * np.cos(th) + yy[sl] * np.sin(th)) + ph))
        return out
    raise ValueError(kind)


def hidden_letter(letter, strength, size=224, kind="noise", tex_amp=0.4, seed=0, cell=2):
    """Letter visible only through low-frequency luminance; strength in [0, ~0.5].
    `cell` is the noise-texture cell size in px (scale it with `size` to keep the look fixed)."""
    rng = np.random.default_rng(seed)
    m = gaussian_filter(letter_mask(letter, size), sigma=size * 0.02)
    img = 0.5 + tex_amp * texture(size, kind, rng, cell=cell) - strength * (m - m.mean()) * 2
    return to_pil(img)


def hybrid_letters(low_letter, high_letter, size=224, sigma=6.0, w_low=0.35, w_high=0.6):
    """Low-pass of low_letter + high-pass of high_letter."""
    lo = gaussian_filter(letter_mask(low_letter, size), sigma)
    hi_m = letter_mask(high_letter, size, frac=0.8)
    hi = hi_m - gaussian_filter(hi_m, sigma)
    img = 0.5 - w_low * (lo - lo.mean()) - w_high * hi
    return to_pil(img)


def small_letter(letter, size=224, frac=0.12, seed=0):
    """Control: small clean letter at a random position (fine-detail content)."""
    rng = np.random.default_rng(seed)
    c = tuple(rng.uniform(0.25, 0.75, size=2))
    m = letter_mask(letter, size, frac=frac, center=c)
    return to_pil(1.0 - m)


def view(img, px):
    """Area-downsample to px x px (what the model 'sees' when stepping back)."""
    if px >= img.size[0]:
        return img
    return img.resize((px, px), Image.BOX)


def to_pil(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), "L").convert("RGB")
