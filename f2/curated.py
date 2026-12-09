"""E8+: the curated set (GPT-generated images with a letter hidden as an object, picked by the team).

  prep SRC [--name curated_gpt]  copy a submitted folder into data/f2/<name>/ in the F2 format: each image is
                                 center-cropped to a square and saved as a 512 x 512 PNG, and meta.csv is written
                                 (from SRC/meta.csv if there is one, else from the file names
                                 <scene>_<letter>_k<seed>_L<level>.<png|jpg|jpeg|webp>). The originals are kept.
                                 Reports bad letters, duplicates, very non-square images and missing level-0 twins.
  analyze [NAME]                 after `eval_f2.py NAME`, `eval_3b.py NAME`, `eval_7b.py NAME` (GPU): per model,
                                 native vs 32 px accuracy on the letter images (level >= 1) with Wilson 95%
                                 intervals and McNemar's test. Calibrated on the letter-free level-0 twins as in
                                 the other sets when there are at least MIN_L0 of them; uncalibrated is shown too.
                                 -> out/curated/report_<name>.txt, results_<name>.csv (one row per letter image)
  pairs [NAME]                   CPU, from results_<name>.csv: per model, the paired difference 32 px - native
                                 on the same images with a 95% bootstrap interval (images resampled), to say
                                 how large a gain the data rule out -> out/curated/report_pairs_<name>.txt
  sheet [NAME]                   case page: each letter image as the model sees it at native and at 32 px, with
                                 right / wrong per model -> out/curated/cases_<name>.jpg
NAME defaults to curated_gpt. 4-way choice, chance 0.25. The images were picked by people, so the accuracy is
about these cases, not an estimate for a population of images.
"""
import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import DATA, LETTERS, QC_OUT, REPO, SIZE, image_name, read_meta, write_meta

NAME = "curated_gpt"
MODELS = [("qwen2vl2b", "2B"), ("qwen25vl3b", "3B"), ("qwen2vl7b", "7B")]
VIEWS = ["native", "32px"]
MIN_L0 = 10                    # fewer letter-free images than this: report uncalibrated accuracy only
FILE_RE = re.compile(r"^([A-Za-z0-9.\-]+)_([A-Z])_k(\d+)_L(\d+)\.(png|jpe?g|webp)$", re.I)
OUT = QC_OUT / "curated"


# ------------------------------------------------------------------ prep
def prep(src, name):
    src, dst = Path(src), DATA / name
    if not src.is_dir():
        raise SystemExit(f"{src} is not a folder")
    if (src / "meta.csv").exists():
        rows = list(csv.DictReader(open(src / "meta.csv")))
        print(f"{src / 'meta.csv'}: {len(rows)} rows")
    else:
        rows = []
        for f in sorted(src.iterdir()):
            m = FILE_RE.match(f.name)
            if m:
                rows.append(dict(file=f.name, scene=m[1], letter=m[2].upper(), seed=m[3], level=m[4]))
            elif f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                print(f"  skipped (name is not <scene>_<letter>_k<seed>_L<level>): {f.name}")
        print(f"no meta.csv in {src}: {len(rows)} images taken from the file names")
    problems, seen, out = [], set(), []
    for r in rows:
        f = src / r["file"]
        L, lvl = r["letter"].strip().upper(), int(r["level"])
        key = (r["scene"], L, int(r["seed"]), lvl)
        if not f.exists():
            problems.append(f"missing file {r['file']}")
            continue
        if L not in LETTERS:
            problems.append(f"{r['file']}: letter {L} is not one of {''.join(LETTERS)}")
            continue
        if key in seen:
            problems.append(f"{r['file']}: duplicate of scene {key[0]}, letter {L}, seed {key[2]}, level {lvl}")
            continue
        seen.add(key)
        out.append(dict(r, letter=L, level=lvl, src=f))
    if not out:
        raise SystemExit("no usable images\n" + "\n".join(problems))
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    meta, crops = [], []
    for r in out:
        im = Image.open(r["src"]).convert("RGB")
        w, h = im.size
        if max(w, h) / min(w, h) > 1.02:
            crops.append((max(w, h) / min(w, h), f"{r['file']} ({w}x{h})"))
            s = min(w, h)
            im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
        fn = image_name(r["scene"], r["letter"], int(r["seed"]), r["level"])
        im.resize((SIZE, SIZE), Image.LANCZOS).save(dst / fn)
        meta.append(dict(file=fn, method=name, scene=r["scene"], letter=r["letter"], seed=int(r["seed"]),
                         level=r["level"], param=r.get("param") or float(r["level"] > 0),
                         param_name=r.get("param_name") or "picked", base=""))
    write_meta(meta, dst)
    letter_imgs = [m for m in meta if m["level"] > 0]
    twins = {(m["scene"], m["seed"]) for m in meta if m["level"] == 0}
    no_twin = [m["file"] for m in letter_imgs if (m["scene"], m["seed"]) not in twins]
    counts = {L: sum(m["letter"] == L for m in letter_imgs) for L in LETTERS}
    print(f"-> {dst}: {len(letter_imgs)} letter images, {len(meta) - len(letter_imgs)} letter-free (level 0)")
    print("   letters: " + "  ".join(f"{L} {n}" for L, n in counts.items()))
    if len(meta) - len(letter_imgs) < MIN_L0:
        print(f"   fewer than {MIN_L0} level-0 images: analyze will report uncalibrated accuracy only")
    if crops:
        print(f"   {len(crops)} images were not square and were center-cropped")
    for title, items in [("problems (left out)", problems),
                         ("cropped by more than 15%: check the letter is still inside",
                          [f"{c} aspect {a:.2f}" for a, c in sorted(crops, reverse=True) if a > 1.15]),
                         ("letter images without a level-0 twin", no_twin)]:
        if items:
            print(f"   {title}: {len(items)}")
            for x in items[:20]:
                print(f"     {x}")
    print(f"next (GPU): cd f2 && python eval_f2.py {name} && python eval_3b.py {name} && python eval_7b.py {name}")


# ------------------------------------------------------------------ analyze
def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(name, tag):
    """{(file, view): (correct_raw, correct_cal or None)} for one model, and the number of level-0 images."""
    f = next((QC_OUT / name / f"eval_{t}.csv" for t in (tag, tag + "_e2")
              if (QC_OUT / name / f"eval_{t}.csv").exists()), None)
    if f is None:
        return None, 0
    ev = [e for e in csv.DictReader(open(f)) if e["view"] in VIEWS]
    for e in ev:
        e["level"] = int(e["level"])
        lp = np.array([float(e[f"lp{L}"]) for L in e["options"]])
        e["lp4"] = dict(zip(e["options"], lp - np.logaddexp.reduce(lp)))
    n0 = len({e["file"] for e in ev if e["level"] == 0})
    prior = {}
    if n0 >= MIN_L0:   # same calibration as coco_screen.load_eval: subtract each letter's mean log-prob on level 0
        for v in VIEWS:
            offers = {}
            for e in ev:
                if e["view"] == v and e["level"] == 0:
                    for L, x in e["lp4"].items():
                        offers.setdefault(L, []).append(x)
            fallback = np.mean([x for xs in offers.values() for x in xs])
            prior[v] = {L: np.mean(offers.get(L, [fallback])) for L in LETTERS}
    res = {}
    for e in ev:
        if e["level"] == 0:
            continue
        raw = int(max(e["lp4"], key=e["lp4"].get) == e["letter"])
        cal = None
        if prior:
            c = {L: x - prior[e["view"]][L] for L, x in e["lp4"].items()}
            cal = int(max(c, key=c.get) == e["letter"])
        res[(e["file"], e["view"])] = (raw, cal)
    return res, n0


def analyze(name):
    from scipy.stats import binomtest
    meta = [r for r in read_meta(DATA / name) if r["level"] > 0] if (DATA / name).exists() else None
    OUT.mkdir(parents=True, exist_ok=True)
    lines, table = [], {}

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say(f"{name}: curated images, 4-way choice (chance 0.25). Picked by people: these numbers describe these cases.")
    for tag, short in MODELS:
        res, n0 = load(name, tag)
        if not res:
            continue
        files = sorted({f for f, _ in res})
        cal_ok = all(c is not None for _, c in res.values())
        say(f"\n{short} ({tag}): {len(files)} letter images, {n0} letter-free images "
            + ("(calibrated on them)" if cal_ok else f"(< {MIN_L0}: uncalibrated only)"))
        for kind, i in ([("calibrated", 1)] if cal_ok else []) + [("uncalibrated", 0)]:
            acc = {v: np.array([res[(f, v)][i] for f in files]) for v in VIEWS}
            cells = []
            for v in VIEWS:
                lo, hi = wilson(acc[v].sum(), len(files))
                cells.append(f"{v} {acc[v].mean():.2f} [{lo:.2f}, {hi:.2f}]")
            a, b = acc["native"], acc["32px"]
            n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
            p = binomtest(n01, n10 + n01).pvalue if n10 + n01 else 1.0
            say(f"  {kind:12s} " + "   ".join(cells)
                + f"   32px - native {b.mean() - a.mean():+.2f} (only 32px right {n01}, only native right {n10}, "
                  f"McNemar p = {p:.2g})")
        for f in files:
            for v in VIEWS:
                raw, cal = res[(f, v)]
                table.setdefault(f, {})[f"{short}_{v}"] = cal if cal_ok else raw
        if meta:
            by = {}
            for r in meta:
                if (r["file"], "native") in res:
                    by.setdefault(r["letter"], []).append(r["file"])
            say("  by letter (native / 32px): " + "  ".join(
                f"{L} {np.mean([table[f][f'{short}_native'] for f in fs]):.2f}/"
                f"{np.mean([table[f][f'{short}_32px'] for f in fs]):.2f} (n={len(fs)})" for L, fs in sorted(by.items())))
    if not table:
        raise SystemExit(f"no evaluation of {name} yet: run eval_f2.py / eval_3b.py / eval_7b.py {name} first")
    info = {r["file"]: r for r in meta} if meta else {}
    cols = sorted({k for t in table.values() for k in t}, key=lambda k: ([s for _, s in MODELS].index(k.split("_")[0]),
                                                                       VIEWS.index(k.split("_", 1)[1])))
    with open(OUT / f"results_{name}.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["file", "scene", "letter"] + cols)
        for f in sorted(table):
            w.writerow([f, info.get(f, {}).get("scene", ""), info.get(f, {}).get("letter", "")]
                       + [table[f].get(c, "") for c in cols])
    say(f"\nper image (1 = right; calibrated when available): {(OUT / f'results_{name}.csv').relative_to(REPO).as_posix()}")
    (OUT / f"report_{name}.txt").write_text("\n".join(lines) + "\n")
    print(OUT / f"report_{name}.txt")


# ------------------------------------------------------------------ case sheet
def view(img, px, native=448):
    """As eval_f2.view (not imported: it loads torch): 448 px, or box-downsampled to px and upsampled back."""
    base = img.resize((native, native), Image.LANCZOS)
    return base if px is None else base.resize((px, px), Image.BOX).resize((native, native), Image.BILINEAR)


def sheet(name, t=200, ncol=3):
    from matplotlib import font_manager
    res_file = OUT / f"results_{name}.csv"
    if not res_file.exists():
        raise SystemExit(f"run `python curated.py analyze {name}` first")
    res = list(csv.DictReader(open(res_file)))
    models = [s for _, s in MODELS if f"{s}_native" in res[0]]
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 15)
    small = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 13)
    pad, head = 10, 22 + 20 * len(VIEWS)
    cw, ch = 2 * t + 4 + pad, t + head + pad
    nrow = -(-len(res) // ncol)
    im = Image.new("RGB", (ncol * cw + pad, 30 + nrow * ch), "white")
    d = ImageDraw.Draw(im)
    d.text((pad, 6), f"{name}: left = native view, right = 32 px view (both as the model gets them, 448 px). "
                     "Green = right, red = wrong.", fill="black", font=small)
    for k, r in enumerate(res):
        x0, y0 = pad + (k % ncol) * cw, 30 + (k // ncol) * ch
        src = Image.open(DATA / name / r["file"]).convert("RGB")
        for j, px in enumerate((None, 32)):
            im.paste(view(src, px).resize((t, t), Image.LANCZOS), (x0 + j * (t + 4), y0))
        d.text((x0, y0 + t + 3), f"{r['scene']}   letter {r['letter']}", fill="black", font=font)
        for i, v in enumerate(VIEWS):
            y = y0 + t + 22 + 20 * i
            d.text((x0, y), v, fill="black", font=small)
            for m, s in enumerate(models):
                val = r.get(f"{s}_{v}", "")
                col = {"1": (30, 140, 60), "0": (200, 50, 40)}.get(val, (150, 150, 150))
                bx = x0 + 60 + m * 52
                d.rectangle((bx, y, bx + 46, y + 16), fill=col)
                d.text((bx + 4, y), f"{s} {'✓' if val == '1' else '✗' if val == '0' else '–'}", fill="white", font=small)
    OUT.mkdir(parents=True, exist_ok=True)
    im.save(OUT / f"cases_{name}.jpg", quality=90)
    print(OUT / f"cases_{name}.jpg")


N_BOOT = 10000


def pairs(name):
    """Paired difference 32 px - native per model, with a bootstrap interval over the letter images."""
    f = OUT / f"results_{name}.csv"
    rows = list(csv.DictReader(open(f)))
    rng = np.random.default_rng(0)
    lines = [f"{name}: paired difference 32 px - native on the same letter images (4-way, calibrated when the "
             f"results file is), 95% bootstrap interval from resampling images ({N_BOOT} resamples)"]
    for short in ("2B", "3B", "7B"):
        sel = [r for r in rows if r.get(f"{short}_native", "") != "" and r.get(f"{short}_32px", "") != ""]
        if not sel:
            continue
        d = np.array([int(r[f"{short}_32px"]) - int(r[f"{short}_native"]) for r in sel], float)
        boot = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        lines.append(f"  {short}: n = {len(d)}  32 px - native = {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  "
                     f"-> a gain larger than {hi:+.2f} is ruled out")
    lines.append("For comparison, 32 px - native is +0.19 to +0.29 on the graded set (levels 3-5 pooled, out/e2/) and "
                 "+0.13 to +0.28 on the painted and disguised strict pairs (out/views/report.txt), for the same models.")
    rep = OUT / f"report_pairs_{name}.txt"
    rep.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(rep)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["prep", "analyze", "pairs", "sheet"])
    ap.add_argument("arg", nargs="?", help="prep: the submitted folder; analyze / sheet: the set name")
    ap.add_argument("--name", default=NAME, help="prep: name of the folder under data/f2/")
    a = ap.parse_args()
    if a.cmd == "prep":
        if not a.arg:
            sys.exit("prep needs the submitted folder")
        prep(a.arg, a.name)
    else:
        {"analyze": analyze, "pairs": pairs, "sheet": sheet}[a.cmd](a.arg or NAME)


if __name__ == "__main__":
    main()
