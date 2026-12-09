"""Pictures and short videos for the slides (CPU only). -> out/figures/media/

  squint.mp4 / squint_still.png   one graded-set image shrinking from full detail to 24 px and back, as the model
                                  gets it (always a 448 px input); at full detail and at 32 px the three models'
                                  answers (calibrated, from the eval files) are shown
  levels.mp4 / levels_still.png   the same scene at levels 0-6 (each level is generated anew, so the scene changes too)
  hook.png                        the image itself, 1024 px
  tok_<256|16>_<kept|removed>.png the 2x2 views as the model gets them, with the 28 px token grid drawn on
  win_448.png / win_112.png       an F1 low-pass letter at 448 px with Qwen2.5-VL's 112 px attention windows drawn on,
                                  and the same letter at 112 px (one window)
Usage (from f2/): python make_media.py [FILE]      FILE: a graded-set image, default u003b_T_k0_L4.png
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

import coco_screen as cs
from common import DATA, FIG_OUT, LETTERS, QC_OUT

MAIN = "land2-qsc1024_sdxl"
OUT = FIG_OUT / "media"
MODELS = [("qwen2vl2b", "2B"), ("qwen25vl3b", "3B"), ("qwen2vl7b", "7B")]
INK, GOOD, BAD, BAND = (25, 25, 25), (20, 120, 60), (190, 50, 40), (251, 251, 248)
FONT = font_manager.findfont("DejaVu Sans")
BOLD = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))


def answers(file):
    """{(short, view): (pred letter, right?)} with the same per-letter calibration as coco_screen.load_eval."""
    import csv
    out = {}
    for tag, short in MODELS:
        f = QC_OUT / MAIN / f"eval_{tag}_e2.csv"
        ev = [e for e in csv.DictReader(open(f)) if e["view"] in ("native", "32px")]
        for v in ("native", "32px"):
            rows = [e for e in ev if e["view"] == v]
            lp4 = lambda e: {L: float(e[f"lp{L}"]) for L in e["options"]}   # noqa: E731
            norm = lambda d: {L: x - np.logaddexp.reduce(list(d.values())) for L, x in d.items()}   # noqa: E731
            offers = {}
            for e in rows:
                if e["level"] == "0":
                    for L, x in norm(lp4(e)).items():
                        offers.setdefault(L, []).append(x)
            prior = {L: np.mean(x) for L, x in offers.items()}
            e = next(e for e in rows if e["file"] == file)
            cal = {L: x - prior[L] for L, x in norm(lp4(e)).items()}
            p = max(cal, key=cal.get)
            out[(short, v)] = (p, p == e["letter"])
    return out


def view(img, content, size=448):
    x = img.resize((448, 448), Image.LANCZOS)
    if content < 448:
        x = x.resize((content, content), Image.BOX)
    return x.resize((size, size), Image.BILINEAR)


def frame(img, content, label, ans=None, side=800, band=96):
    """One video frame: the view (shown at `side` px) over a band with the size and, if given, the answers."""
    f = Image.new("RGB", (side, side + band), BAND)
    f.paste(view(img, content).resize((side, side), Image.BILINEAR), (0, 0))
    d = ImageDraw.Draw(f)
    d.text((24, side + 24), label, fill=INK, font=ImageFont.truetype(BOLD, 34))
    if ans:
        x = side - 24
        for short in reversed([s for _, s in MODELS]):
            p, ok = ans[short]
            t = f"{short}: {p} {'✓' if ok else '✗'}"
            fnt = ImageFont.truetype(BOLD, 34)
            w = d.textlength(t, font=fnt)
            x -= w
            d.text((x, side + 24), t, fill=GOOD if ok else BAD, font=fnt)
            x -= 34
    return f


def squint(file, fps=24):
    img = Image.open(DATA / MAIN / file).convert("RGB")
    letter = file.split("_")[1]
    ans = answers(file)
    full = {s: ans[(s, "native")] for _, s in MODELS}
    small = {s: ans[(s, "32px")] for _, s in MODELS}
    sizes = np.geomspace(448, 24, int(2.5 * fps)).round().astype(int)
    frames = [frame(img, 448, "full detail", full)] * int(1.6 * fps)
    frames += [frame(img, s, f"{s} px") for s in sizes]
    frames += [frame(img, 32, "32 px", small)] * int(2.2 * fps)
    frames += [frame(img, s, f"{s} px") for s in sizes[::-1]]
    OUT.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(OUT / "squint.mp4", fps=fps, codec="libx264", quality=8, pixelformat="yuv420p",
                            macro_block_size=16) as w:
        for fr in frames:
            w.append_data(np.asarray(fr))
    frame(img, 448, "full detail", full).save(OUT / "squint_still.png")
    frame(img, 32, "32 px", small).save(OUT / "squint_32.png")
    img.resize((1024, 1024), Image.LANCZOS).save(OUT / "hook.png")
    print("answers:", {k: v for k, v in ans.items()}, "target", letter)


def levels(file, fps=24, hold=0.9, fade=0.35):
    stem = file.rsplit("_L", 1)[0]
    imgs = [Image.open(DATA / MAIN / f"{stem}_L{L}.png").convert("RGB").resize((800, 800), Image.LANCZOS)
            for L in range(7)]

    def fr(a, L):
        f = Image.new("RGB", (800, 896), BAND)
        f.paste(a, (0, 0))
        d = ImageDraw.Draw(f)
        d.text((24, 824), f"level {L}" + ("  (no letter)" if L == 0 else ""), fill=INK, font=ImageFont.truetype(BOLD, 34))
        return f

    frames = []
    for L in range(7):
        frames += [fr(imgs[L], L)] * int(hold * fps)
        if L < 6:
            for k in range(int(fade * fps)):
                frames.append(fr(Image.blend(imgs[L], imgs[L + 1], (k + 1) / (fade * fps + 1)), L + 1))
    frames += [fr(imgs[6], 6)] * int(0.8 * fps)
    with imageio.get_writer(OUT / "levels.mp4", fps=fps, codec="libx264", quality=8, pixelformat="yuv420p",
                            macro_block_size=16) as w:
        for f in frames:
            w.append_data(np.asarray(f))
    fr(imgs[4], 4).save(OUT / "levels_still.png")


def grid(img, n, color=(255, 255, 255), alpha=150, width=2):
    """Draw an n x n grid on a square image (a copy)."""
    x = img.convert("RGBA")
    ov = Image.new("RGBA", x.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    s = x.width / n
    for k in range(1, n):
        d.line([(k * s, 0), (k * s, x.height)], fill=color + (alpha,), width=width)
        d.line([(0, k * s), (x.width, k * s)], fill=color + (alpha,), width=width)
    d.rectangle([0, 0, x.width - 1, x.height - 1], outline=color + (alpha,), width=width)
    return Image.alpha_composite(x, ov).convert("RGB")


def tokens(file, side=600):
    """The four cells of the photo 2x2 as the model gets them, with one square per visual token (28 px)."""
    img = Image.open(DATA / MAIN / file).convert("RGB")
    for name, content, size, n in [("256_kept", 112, 448, 16), ("256_removed", 32, 448, 16),
                                   ("16_kept", 112, 112, 4), ("16_removed", 32, 112, 4)]:
        v = view(img, content, size).resize((side, side), Image.NEAREST if size == 112 else Image.BILINEAR)
        grid(v, n, width=1 if n == 16 else 3).save(OUT / f"tok_{name}.png")


def windows(letter="T", strength=0.20, side=600):
    """F1 low-pass letter: 448 px with 4 x 4 attention windows of 112 px (orange), and at 112 px (one window)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f1"))
    import run_2x2 as R
    from stimuli import hidden_letter
    b = R.lowpass(hidden_letter(letter, strength, size=448, seed=1000 + LETTERS.index(letter), cell=4))
    grid(b.resize((side, side), Image.BILINEAR), 4, color=(244, 114, 48), alpha=255, width=5).save(OUT / "win_448.png")
    c = b.resize((112, 112), Image.BOX).resize((side, side), Image.NEAREST)
    grid(c, 1, color=(244, 114, 48), alpha=255, width=10).save(OUT / "win_112.png")
    hidden_letter(letter, strength, size=448, seed=1000 + LETTERS.index(letter), cell=4).resize(
        (side, side), Image.NEAREST).save(OUT / "f1_full.png")


def pair_strip(letter="T", t=520, gap=16):
    """One matched pair from out/figures/e6_pairs.csv: painted native, painted 32 px, disguised native, disguised 32 px."""
    import csv
    r = next(r for r in csv.DictReader(open(FIG_OUT / "e6_pairs.csv")) if r["letter"] == letter)
    imgs = [Image.open(DATA / "formal-paint_sd15" / r["paint_file"]).convert("RGB"),
            Image.open(DATA / "formal-i2i0.7_sd15" / r["illusion_file"]).convert("RGB")]
    out = Image.new("RGB", (4 * t + 3 * gap, t), BAND)
    for j in range(4):
        tile = view(imgs[j // 2], (448, 32)[j % 2]).resize((t, t), Image.BILINEAR)
        out.paste(tile, (j * (t + gap), 0))
        tile.save(OUT / f"pair_{letter}_{('paint', 'disguise')[j // 2]}_{('native', '32px')[j % 2]}.png")
    out.save(OUT / f"pair_{letter}.png")


def data_thumbs(file="u003b_T_k0_L4.png", formal="forest_T_k7", t=176, gap=8):
    """Thumbnails for the data slide (2 x 2 composites) and the yardstick slide."""
    import subtle_screen as ss
    stem = file.rsplit("_L", 1)[0]

    def grid2(imgs):
        out = Image.new("RGB", (2 * t + gap, 2 * t + gap), BAND)
        for k, im in enumerate(imgs):
            out.paste(im.convert("RGB").resize((t, t), Image.LANCZOS), ((k % 2) * (t + gap), (k // 2) * (t + gap)))
        return out

    ctrl = ss.control_soft(file.split("_")[1], 128)
    grid2([ctrl] + [Image.open(DATA / MAIN / f"{stem}_L{L}.png") for L in (2, 4, 6)]).save(OUT / "data_graded.png")
    grid2([Image.open(DATA / d / f"{formal}_L{L}.png") for d in ("formal-paint_sd15", "formal-i2i0.7_sd15")
           for L in (3, 5)]).save(OUT / "data_formal.png")
    img = Image.open(DATA / MAIN / file).convert("RGB")
    view(img, 32).resize((360, 360), Image.BILINEAR).save(OUT / "hook_32.png")
    # the 10 letter templates, blurred as the observer uses them; the true letter framed in orange
    from scipy.ndimage import gaussian_filter
    from common import letter_mask
    tt, g = 104, 10
    out = Image.new("RGB", (5 * tt + 4 * g, 2 * tt + g), BAND)
    for k, L in enumerate(LETTERS):
        m = gaussian_filter(letter_mask(L, tt, frac=0.7), 0.04 * tt)
        tile = Image.fromarray((235 - 170 * m / m.max()).astype(np.uint8)).convert("RGB")
        if L == file.split("_")[1]:
            ImageDraw.Draw(tile).rectangle([0, 0, tt - 1, tt - 1], outline=(244, 114, 48), width=6)
        out.paste(tile, ((k % 5) * (tt + g), (k // 5) * (tt + g)))
    out.save(OUT / "templates.png")


if __name__ == "__main__":
    f = sys.argv[1] if len(sys.argv) > 1 else "u003b_T_k0_L4.png"
    OUT.mkdir(parents=True, exist_ok=True)
    squint(f)
    levels(f)
    tokens(f)
    windows()
    pair_strip()
    data_thumbs(f)
    print(OUT)
