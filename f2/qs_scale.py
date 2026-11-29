"""F2 graded ControlNet set: the soft-letter QR Code Monster control at 6 conditioning scales (SDXL).

Why: subtle_screen.py showed that the soft control (a letter 128 gray levels darker than the mid-gray
background, edge blur 0.05) at scale 1.5 gives a letter that is just visible (land-qs1.5_sdxl, level 3).
Here the conditioning scale is the single difficulty axis, from below that point to clearly visible.

The images are text-to-image from each base's caption; the photo is not used, so they hold no Unsplash pixels.

Bases: 100 landscape captions x 2 seeds = 200 bases.
  k0  the base as in coco_screen (same letter and seed). For the 20 subtle_screen scenes, level 3 then equals
      land-qs1.5_sdxl level 3 except for the generation size.
  k1  scene <scene>b: letter 5 places further along LETTERS, seed + 1000.
Order: the 20 subtle scenes and their k1 twins first (--limit 40 = a pilot), then the other 80 and their twins.

Levels (folder land2-qsc<px>_sdxl):
  0      flat mid-gray control at scale 1.5: letter-free twin, same seed
  1..6   soft letter control (dark 128, blur 0.05) at scale 1.0, 1.25, 1.5, 1.75, 2.0, 2.25
Generation size --px (default 1024, SDXL's native size; the 768 px pilot showed tiling and washed-out
  images at high scales and a weaker letter). Images are saved at 512 px as everywhere else.

Usage (from f2/):
  python qs_scale.py plan                         # CPU: bases, letter balance, image count
  python qs_scale.py run --limit 40               # GPU: generate, Qwen (eval_f2.py), scores
  python qs_scale.py run                          # GPU: the rest (existing images are skipped)
  python qs_scale.py analyze [--vlm qwen25vl3b]   # CPU: out/qsc/report_<px>[_<vlm>].txt, levels_<px>.jpg
"""
import argparse
import csv
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

import coco_screen as cs
import subtle_screen as ss          # sets the land base set
from common import DATA, LETTERS, QC_OUT, image_name, write_meta

SCALES = [1.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25]   # level 0: flat control at 1.5 (no letter)
DARK = 128
SHIFT, K1_SEED = 5, 1000
OUT = QC_OUT / "qsc"
_land_bases = cs.bases


def name_of(px):
    return f"land2-qsc{px}_sdxl"


def bases200():
    """The 200 bases in run order (see the module docstring)."""
    bs = _land_bases()

    def twin(b):
        c = dict(b)
        c["scene"] = b["scene"] + "b"
        c["letter"] = LETTERS[(LETTERS.index(b["letter"]) + SHIFT) % len(LETTERS)]
        c["gen_seed"] = b["gen_seed"] + K1_SEED
        return c

    first = [b for b in bs if b["scene"] in ss.SUB]
    rest = [b for b in bs if b["scene"] not in ss.SUB]
    return [x for b in first + rest for x in (b, twin(b))]


def plan():
    bs = bases200()
    print(f"{len(bs)} bases, {len(bs) * len(SCALES)} images; first 40 = pilot")
    print("letters (all):  ", dict(sorted(Counter(b["letter"] for b in bs).items())))
    print("letters (pilot):", dict(sorted(Counter(b["letter"] for b in bs[:40]).items())))
    print("groups (pilot): ", dict(Counter(b["group"] for b in bs[:40])))
    print("scales by level:", SCALES, "(level 0 has no letter)")


def gen(px, limit=None):
    import torch

    import models
    from models import generate, load
    models.MODELS["sdxl"]["px"] = px
    models.NEGATIVE = cs.NEGATIVE         # as land-qs*: the repo negative, which bans letters and text
    name = name_of(px)
    out = DATA / name
    out.mkdir(parents=True, exist_ok=True)
    bs = bases200()[:limit] if limit else bases200()
    pipe = load("sdxl", "controlnet")
    if torch.cuda.get_device_properties(0).total_memory > 20e9:
        pipe.remove_all_hooks()           # a 24 GB GPU holds SDXL whole: no CPU offload
        pipe.to("cuda")
    rows, n, t0 = [], 0, time.time()
    for i, b in enumerate(bs):
        for L, k in enumerate(SCALES):
            r = cs.meta_row(name, b, L, k if L else 0.0, "cn_scale")
            rows.append(r)
            if (out / r["file"]).exists():
                continue
            ctrl = ss.control_soft(b["letter"], DARK if L else 0)
            generate(pipe, b["caption"], b["gen_seed"], image=ctrl,
                     controlnet_conditioning_scale=k).save(out / r["file"])
            n += 1
        write_meta(rows, out)             # after every base, so a stopped run still has a usable meta.csv
        if n and (i + 1) % 10 == 0:
            dt = time.time() - t0
            print(f"  {i + 1}/{len(bs)} bases, {n} new images, {dt / n:.1f} s per image", flush=True)
    dt = time.time() - t0
    print(f"{name}: {len(rows)} images, {n} new, {dt / max(n, 1):.1f} s per image [{dt / 60:.0f} min]", flush=True)
    return name


def run(px, limit=None):
    name = gen(px, limit)
    subprocess.run([sys.executable, str(Path(__file__).with_name("eval_f2.py")), name], check=True)
    cs.bases = bases200                   # captions and level-0 twins for the k1 scenes too
    cs.score_folders([name])


# ------------------------------------------------------------------ analysis (CPU)
def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def acc_by(name, keep=None, tag="qwen2vl2b"):
    """{(level, view): [correct, ...]} from the calibrated evaluation, optionally only rows with keep(row)."""
    ev = cs.load_eval(name, tag)
    out = {}
    for e in ev or []:
        if keep is None or keep(e):
            out.setdefault((e["level"], e["view"]), []).append(e["correct"])
    return out


def analyze(px, tag="qwen2vl2b"):
    name = name_of(px)
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    acc = acc_by(name, tag=tag)
    if not acc:
        raise SystemExit(f"no {tag} evaluation for {name} yet")
    v = {}
    f = QC_OUT / name / "scores.csv"
    if f.exists():
        for r in csv.DictReader(open(f)):
            v.setdefault(int(r["level"]), []).append(float(r["v"]))
    say(f"{name}: {tag}, 4-way (chance 0.25), calibrated on level 0; 95% Wilson intervals")
    say(f"{'level':>5s} {'scale':>5s} {'n':>4s} {'native':>18s} {'32px':>18s} {'gain':>6s} {'ideal v':>8s}")
    for L in range(len(SCALES)):
        a, b = acc.get((L, "native"), []), acc.get((L, "32px"), [])
        if not a:
            continue
        lo1, hi1 = wilson(sum(a), len(a))
        lo2, hi2 = wilson(sum(b), len(b))
        say(f"{L:5d} {(SCALES[L] if L else 0):5.2f} {len(a):4d} {np.mean(a):6.2f} [{lo1:.2f},{hi1:.2f}] "
            f"{np.mean(b):6.2f} [{lo2:.2f},{hi2:.2f}] {np.mean(b) - np.mean(a):+6.2f} "
            f"{np.median(v[L]) if L in v else float('nan'):8.3f}")
    say("level 0 is letter-free (accuracy there is the calibration floor, about 0.25)")

    # same scenes, seed, caption and settings at 1024 px: land-qs1.5_sdxl level 3 (dark 128, scale 1.5)
    ref = "land-qs1.5_sdxl"
    if px != 1024 and (QC_OUT / ref / f"eval_{tag}.csv").exists():
        sub = set(ss.SUB)
        a768 = acc_by(name, lambda e: e["scene"] in sub, tag)
        a1024 = acc_by(ref, lambda e: e["scene"] in sub, tag)
        say(f"\n{px} vs 1024 px on the 20 shared scenes, level 3 (dark 128, scale 1.5), n = 20 each:")
        for view in ("native", "32px"):
            x, y = a768.get((3, view), []), a1024.get((3, view), [])
            if x and y:
                say(f"  {view:6s}  {px}: {np.mean(x):.2f}   1024: {np.mean(y):.2f}")
        compare_sheet(px, ref)
    # the other generation size on the bases both have at every level (768 px stopped after the pilot)
    for o in (768, 1024):
        oname = name_of(o)
        if o == px or not (QC_OUT / oname / f"eval_{tag}.csv").exists():
            continue
        full = lambda n: {s for s, c in Counter(e["scene"] for e in cs.load_eval(n, tag)).items()
                          if c == 2 * len(SCALES)}
        both = full(name) & full(oname)
        x, y = acc_by(name, lambda e: e["scene"] in both, tag), acc_by(oname, lambda e: e["scene"] in both, tag)
        say(f"\n{px} vs {o} px on the {len(both)} bases both have at every level (same caption, seed, letter):")
        say(f"{'level':>5s} {'native ' + str(px):>12s} {'native ' + str(o):>12s} {'32px ' + str(px):>10s} {'32px ' + str(o):>10s}")
        for L in range(len(SCALES)):
            say(f"{L:5d} {np.mean(x[(L, 'native')]):12.2f} {np.mean(y[(L, 'native')]):12.2f} "
                f"{np.mean(x[(L, '32px')]):10.2f} {np.mean(y[(L, '32px')]):10.2f}")
    if (DATA / name).exists():   # the sheet needs the images (data/ is not in git); skip it rather than save a blank one
        levels_sheet(px)
    rep = OUT / (f"report_{px}.txt" if tag == "qwen2vl2b" else f"report_{px}_{tag}.txt")
    rep.write_text("\n".join(lines) + "\n")
    print(rep)


def _sq(x):
    return x.resize((32, 32), Image.BOX).resize(x.size, Image.BILINEAR)


def levels_sheet(px, t=150, nb=10):
    """Rows: the first nb bases; columns: levels 0..6 (native), then level 3 and 6 at the 32 px view."""
    from PIL import ImageDraw
    name, bs = name_of(px), bases200()[:nb]
    cols = [(L, False) for L in range(len(SCALES))] + [(3, True), (6, True)]
    im = Image.new("RGB", (80 + len(cols) * (t + 3), 30 + nb * (t + 3)), "white")
    d = ImageDraw.Draw(im)
    for j, (L, sq) in enumerate(cols):
        d.text((80 + j * (t + 3) + 2, 4), f"L{L} " + (f"scale {SCALES[L]}" if L else "no letter") +
               ("\n32px" if sq else ""), fill="black")
    for i, b in enumerate(bs):
        y = 30 + i * (t + 3)
        d.text((3, y + 3), f"{b['scene']}\n{b['group']}\n{b['letter']}", fill="black")
        for j, (L, sq) in enumerate(cols):
            p = DATA / name / image_name(b["scene"], b["letter"], 0, L)
            if p.exists():
                x = Image.open(p).convert("RGB")
                im.paste((_sq(x) if sq else x).resize((t, t), Image.LANCZOS), (80 + j * (t + 3), y))
    im.save(OUT / f"levels_{px}.jpg", quality=88)
    print(OUT / f"levels_{px}.jpg")


def compare_sheet(px, ref, t=170):
    """The 20 shared scenes at level 3: 1024 px (land-qs1.5_sdxl) next to <px>, each with its 32 px view."""
    from PIL import ImageDraw
    name = name_of(px)
    bs = [b for b in bases200() if b["scene"] in ss.SUB]
    cols = [(ref, False, "1024"), (ref, True, "1024 32px"), (name, False, str(px)), (name, True, f"{px} 32px")]
    im = Image.new("RGB", (80 + len(cols) * (t + 3), 20 + len(bs) * (t + 3)), "white")
    d = ImageDraw.Draw(im)
    for j, (_, _, lab) in enumerate(cols):
        d.text((80 + j * (t + 3) + 2, 4), lab, fill="black")
    for i, b in enumerate(bs):
        y = 20 + i * (t + 3)
        d.text((3, y + 3), f"{b['scene']}\n{b['group']}\n{b['letter']}", fill="black")
        for j, (n, sq, _) in enumerate(cols):
            p = DATA / n / image_name(b["scene"], b["letter"], 0, 3)
            if p.exists():
                x = Image.open(p).convert("RGB")
                im.paste((_sq(x) if sq else x).resize((t, t), Image.LANCZOS), (80 + j * (t + 3), y))
    im.save(OUT / f"px_compare_{px}.jpg", quality=88)
    print(OUT / f"px_compare_{px}.jpg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "gen", "analyze"])
    ap.add_argument("--px", type=int, default=1024, help="SDXL generation size (1024 = native)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N bases (40 = pilot)")
    ap.add_argument("--vlm", default="qwen2vl2b", help="analyze: evaluation tag (qwen2vl2b, qwen25vl3b, ...)")
    a = ap.parse_args()
    if a.cmd == "plan":
        plan()
    elif a.cmd == "gen":
        gen(a.px, a.limit)
    elif a.cmd == "run":
        run(a.px, a.limit)
    else:
        analyze(a.px, a.vlm)


if __name__ == "__main__":
    main()
