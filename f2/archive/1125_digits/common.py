"""F2 data standard and shared helpers. Every F2 method must produce data in this format;
build the images with run_grid() and it will. See f2/README.md.

Layout under DATA (= data/f2, or the F2_DATA environment variable):
  bases/<model>/<scene>_k<seed>.png                 letter-free base scenes
  <method>_<model>/<scene>_<symbol>_k<seed>_L<level>.png
  <method>_<model>/meta.csv                         one row per image, columns META_COLS
`file` in meta.csv is relative to the method folder; `base` is relative to DATA (or absolute).

A "symbol" is a capital letter (LETTERS) or a digit (DIGITS). For backward compatibility the meta.csv
column and most argument names are still called `letter`; they hold digits too. Letters and digits are
never mixed in one question: the 4 options always come from the same set as the target.
"""
import csv
import os
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]          # archived in f2/archive/1125_digits/; the repository root is three levels up
sys.path.insert(0, str(REPO / "demo"))
from stimuli import LETTERS, letter_mask  # noqa: E402  (reuse the F1 letter renderer; it draws digits too)

DIGITS = list("23456789")       # 0 and 1 left out: they look like O and I, and 1 is too thin
SYMBOLS = LETTERS + DIGITS      # letters first, so seeds of existing letter images do not change

DATA = Path(os.environ.get("F2_DATA", REPO / "data" / "f2"))
QC_OUT = REPO / "f2" / "out"    # results stay in f2/out/, where the 11-25 run wrote them

# ---- pilot spec: do not change without telling the team ----
SIZE = 512                      # every saved image is 512 x 512 RGB PNG
SCENES = {
    "forest": "a dense pine forest seen from directly above, aerial photograph, highly detailed",
    "village": "an old european village with stone houses, red roofs, trees and winding streets, "
               "aerial photograph, highly detailed",
    "snow": "a snowy mountain range with rocky ridges and glaciers, aerial photograph, highly detailed",
}
PILOT_LETTERS = ["A", "K", "R"]
PILOT_DIGITS = ["3", "5", "8"]
PILOT_SYMBOLS = PILOT_LETTERS + PILOT_DIGITS
SEEDS = [0, 1]
N_LEVELS = 7                    # level 0 = no letter, levels 1..6 = increasingly visible
LETTER_FRAC = 0.7               # letter height as a fraction of the image
NEGATIVE = "text, letters, words, numbers, typography, watermark, signature, logo, lowres, blurry, deformed"
MODEL_KEYS = ("sd15", "rv51", "sdxl", "flux")
META_COLS = ["file", "method", "scene", "letter", "seed", "level", "param", "param_name", "base"]
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9.\-]*_(%s)$" % "|".join(MODEL_KEYS))


def check_name(name):
    """Folder name must be <method>_<model>, e.g. overlay_sd15 or overlay-i2i0.3_sd15."""
    if not NAME_RE.match(name):
        raise ValueError(f"bad method name {name!r}: use <method>_<model>, lowercase, '-' inside the method "
                         f"part, model one of {MODEL_KEYS}")
    return name


def method_name(method, model):
    """Build and validate a folder name from a method part and a model key."""
    return check_name(f"{method}_{model}")


def model_of(name):
    return name.rsplit("_", 1)[1]


def symbol_set(symbol):
    """The set a symbol's options come from: LETTERS for a letter, DIGITS for a digit."""
    if symbol in LETTERS:
        return LETTERS
    if symbol in DIGITS:
        return DIGITS
    raise ValueError(f"unknown symbol {symbol!r}")


def kind_of(symbol):
    return "letter" if symbol in LETTERS else "digit"


def image_name(scene, letter, seed, level):
    return f"{scene}_{letter}_k{seed}_L{level}.png"


def base_rel(model, scene, seed):
    return f"bases/{model}/{scene}_k{seed}.png"


def base_seed(scene, seed):
    """Noise seed for a base scene."""
    return 1000 * list(SCENES).index(scene) + seed


def gen_seed(scene, letter, seed):
    """Noise seed for one (scene, letter, seed) group. All 7 levels of a group must use it,
    so that only the difficulty parameter differs between levels."""
    return 10_000 * list(SCENES).index(scene) + 100 * seed + SYMBOLS.index(letter)


def mask(letter, size=SIZE, blur=0.0):
    """Letter mask in [0, 1]; `blur` is the Gaussian sigma as a fraction of the image size."""
    m = letter_mask(letter, size, frac=LETTER_FRAC)
    return gaussian_filter(m, blur * size) if blur else m


def options_for(key, letter):
    """4-way choice: target + 3 distractors from the same set (letters or digits), fixed per key so every
    method and model gets the same question."""
    rng = np.random.default_rng(zlib.crc32(str(key).encode()))
    pool = [l for l in symbol_set(letter) if l != letter]
    opts = [letter] + [str(x) for x in rng.choice(pool, 3, replace=False)]
    rng.shuffle(opts)
    return opts, opts.index(letter)


def load_rgb(path, size=SIZE):
    im = Image.open(path).convert("RGB")
    return im if im.size == (size, size) else im.resize((size, size), Image.LANCZOS)


def load_lum(path, size=SIZE):
    """Luminance in [0, 1] as float32."""
    a = np.asarray(load_rgb(path, size), np.float32) / 255.0
    return a @ np.array([0.299, 0.587, 0.114], np.float32)


def resolve(p, root):
    p = Path(p)
    return p if p.is_absolute() else root / p


def write_meta(rows, method_dir):
    method_dir = Path(method_dir)
    method_dir.mkdir(parents=True, exist_ok=True)
    with open(method_dir / "meta.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=META_COLS)
        w.writeheader()
        w.writerows(rows)


def read_meta(method_dir):
    method_dir = Path(method_dir)
    rows = list(csv.DictReader(open(method_dir / "meta.csv")))
    for r in rows:
        r["seed"], r["level"], r["param"] = int(r["seed"]), int(r["level"]), float(r["param"])
        r["path"] = resolve(r["file"], method_dir)
        r["base_path"] = resolve(r["base"], DATA)
    return rows


def run_grid(name, make, levels, param_name, base_model=None, symbols=None):
    """Generate the full pilot grid for one method and write its meta.csv.

    name        folder name, <method>_<model>
    make        make(scene, letter, seed, level, param, base) -> PIL image (any size; saved as 512 x 512)
    levels      N_LEVELS difficulty values, increasing; levels[0] must give an image with no letter
    param_name  what the values mean, e.g. "amp" or "cn_scale"
    base_model  model key of the shared base scenes, if the method starts from them (base is then a
                512 x 512 PIL image, else None)
    symbols     subset of PILOT_SYMBOLS for a quick pilot (the folder then fails check_data until a
                full run fills it in)
    Existing images are skipped, so an interrupted run can be resumed.
    """
    symbols = symbols or PILOT_SYMBOLS
    check_name(name)
    if len(levels) != N_LEVELS or any(b <= a for a, b in zip(levels, levels[1:])):
        raise ValueError(f"levels must be {N_LEVELS} increasing values, got {levels}")
    out = DATA / name
    out.mkdir(parents=True, exist_ok=True)
    rows, n_new, t0 = [], 0, time.time()
    for scene in SCENES:
        for seed in SEEDS:
            base = None
            if base_model:
                bp = DATA / base_rel(base_model, scene, seed)
                if not bp.exists():
                    raise FileNotFoundError(f"{bp} missing: run  python gen_bases.py --model {base_model}")
                base = load_rgb(bp)
            for letter in symbols:
                for level, p in enumerate(levels):
                    f = image_name(scene, letter, seed, level)
                    if not (out / f).exists():
                        img = make(scene=scene, letter=letter, seed=seed, level=level, param=p, base=base)
                        if img.size != (SIZE, SIZE):
                            img = img.resize((SIZE, SIZE), Image.LANCZOS)
                        img.convert("RGB").save(out / f)
                        n_new += 1
                        if n_new % 20 == 0:
                            print(f"  {n_new} new images [{time.time() - t0:.0f}s]", flush=True)
                    ref = base_rel(base_model, scene, seed) if base_model else f"{name}/{image_name(scene, letter, seed, 0)}"
                    rows.append(dict(file=f, method=name, scene=scene, letter=letter, seed=seed, level=level,
                                     param=p, param_name=param_name, base=ref))
    write_meta(rows, out)
    print(f"{name}: {len(rows)} images ({n_new} new) in {out} [{time.time() - t0:.0f}s]")
