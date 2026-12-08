"""Exploration (not data): can a guiding text prompt let img2img disguise the dark letter at a lower
strength? Same bases, letters and noise seeds in every condition:

  paint          overlay only (qingyang's paint condition)
  plain-s<S>     overlay, then img2img with the scene prompt (qingyang's illusion is plain-s0.7)
  guided-s<S>    the same, with the scene prompt + GUIDE[scene], which says what dark areas in the scene
                 are. It never mentions letters or shapes, and is fixed before looking at any result.

for S in STRENGTHS and overlay amplitudes AMPS (amp 0 = letter-free reference, redrawn the same way).
No VLM is run. Per image: signal (qingyang's ideal-observer v, 32 px template match), camouflage
(tex_gap), and change (hp_drift vs level 0 of the same condition; drift_base vs the unedited base).

Needs qingyang's ideal observer: demo/ideal_observer.py once her branch is merged, until then a copy in
data/scratch/ (git show origin/qingyang:demo/ideal_observer.py > data/scratch/ideal_observer.py).
Usage: python explore_guided_i2i.py [gen|analyze]   (default: both)
  images  -> data/f2/explore_guided/<condition>/
  results -> f2/out/explore_guided/ (images.csv, report.md, sheet_R.jpg, sheet_K.jpg)

Result (11-26, 504 images): the guide changes almost nothing. At every strength, guided and plain have
the same v, tex_gap and hp_drift (within 0.03); guided at 0.5 is far less disguised than plain at 0.7.
Only the strength matters, and it trades camouflage against signal. Not used further.
"""
import csv
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

from common import DATA, LETTER_FRAC, QC_OUT, REPO, SCENES, base_rel, gen_seed, image_name, load_lum, load_rgb
from method_overlay import overlay
from visibility import _hp, metrics

sys.path[:0] = [str(REPO / "demo"), str(REPO / "data" / "scratch")]
from ideal_observer import visibility  # noqa: E402  (qingyang's, see above)

GUIDE = {
    "forest": ", with dark shadowed patches of dense fir trees",
    "village": ", with dark slate roofs and shaded alleys",
    "snow": ", with dark exposed rock and deep shadows",
}
AMPS = [0.0, 0.4, 0.55, 0.75]
STRENGTHS = [0.5, 0.6, 0.7]
LETTERS_ = ["A", "K", "R"]
SEEDS = [0, 1]
V_STRONG = 0.12  # qingyang's "strong signal" line
IMG = DATA / "explore_guided"
OUT = QC_OUT / "explore_guided"


def conditions():
    yield "paint", None, None
    for s in STRENGTHS:
        yield f"plain-s{s:g}", "plain", s
        yield f"guided-s{s:g}", "guided", s


def groups():
    for scene in SCENES:
        for seed in SEEDS:
            for L in LETTERS_:
                yield scene, seed, L


def gen():
    from models import generate, load
    pipe = load("sd15", "img2img")
    n, t0 = 0, time.time()
    for scene, seed, L in groups():
        base = load_rgb(DATA / base_rel("sd15", scene, seed))
        for level, amp in enumerate(AMPS):
            ov = overlay(base, L, amp)
            for cond, kind, s in conditions():
                p = IMG / cond / image_name(scene, L, seed, level)
                if p.exists():
                    continue
                p.parent.mkdir(parents=True, exist_ok=True)
                if kind is None:
                    img = ov
                else:
                    prompt = SCENES[scene] + (GUIDE[scene] if kind == "guided" else "")
                    img = generate(pipe, prompt, gen_seed(scene, L, seed), image=ov, strength=s)
                img.save(p)
                n += 1
                if n % 50 == 0:
                    print(f"  {n} images [{time.time() - t0:.0f}s]", flush=True)
    print(f"generated {n} images [{time.time() - t0:.0f}s]")


def drift(x, ref):
    a, b = _hp(x), _hp(ref)
    return float(np.sqrt(((a - b) ** 2).mean() / ((b ** 2).mean() + 1e-12)))


def analyze():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for cond, _, _ in conditions():
        for scene, seed, L in groups():
            base = load_lum(DATA / base_rel("sd15", scene, seed))
            ref = load_lum(IMG / cond / image_name(scene, L, seed, 0))
            for level, amp in enumerate(AMPS):
                p = IMG / cond / image_name(scene, L, seed, level)
                x = load_lum(p)
                m = metrics(x, ref, L)
                rows.append(dict(cond=cond, scene=scene, letter=L, seed=seed, level=level, amp=amp,
                                 v=visibility(Image.open(p), L, LETTER_FRAC)["v"], tm_correct=m["tm_correct"],
                                 tex_gap=m["tex_gap"], hp_drift=m["hp_drift"], drift_base=drift(x, base)))
    with open(OUT / "images.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    report(rows)
    for L in ("R", "K"):
        sheet(L, OUT / f"sheet_{L}.jpg")


def report(rows):
    conds = [c for c, _, _ in conditions()]
    mean = lambda sel, k: np.mean([r[k] for r in sel]) if sel else float("nan")
    med = lambda sel, k: np.median([r[k] for r in sel]) if sel else float("nan")
    L = ["# img2img 加文字引导：小试验", "",
         f"底图 sd15 × 3 场景 × 2 种子；字母 {', '.join(LETTERS_)}；叠加幅度 {AMPS[1:]}（另有 0 作参照）；"
         f"重画强度 {STRENGTHS}。没有跑 Qwen。", "",
         "引导 prompt（加在场景描述后面，试验前定好）：", ""]
    L += [f"- {s}: `{g.strip(', ')}`" for s, g in GUIDE.items()]
    L += ["", "指标：v = 理想观察者信号（≥ 0.12 算强）；模板 = 32px 模板匹配准确率（10 选 1）；"
          "tex_gap = 字母内外纹理差（越低越像场景）；hp_drift = 和同条件第 0 档比，细节变了多少（只改一个变量要 < 0.1）；"
          "drift_base = 和原底图比，细节变了多少。", ""]

    L += ["## 按条件（幅度 0.4–0.75 合并）", "",
          "| 条件 | v | v ≥ 0.12 | 模板 | tex_gap | hp_drift | drift_base | 第 0 档 v |", "|---|---|---|---|---|---|---|---|"]
    for c in conds:
        sel = [r for r in rows if r["cond"] == c and r["level"] > 0]
        l0 = [r for r in rows if r["cond"] == c and r["level"] == 0]
        L.append(f"| {c} | {mean(sel, 'v'):.3f} | {np.mean([r['v'] >= V_STRONG for r in sel]):.2f} | "
                 f"{mean(sel, 'tm_correct'):.2f} | {mean(sel, 'tex_gap'):.2f} | {med(sel, 'hp_drift'):.2f} | "
                 f"{med(sel, 'drift_base'):.2f} | {mean(l0, 'v'):.3f} |")

    L += ["", "## 按条件和幅度：v / tex_gap", "", "| 条件 | " + " | ".join(f"amp {a}" for a in AMPS[1:]) + " |",
          "|---|" + "---|" * (len(AMPS) - 1)]
    for c in conds:
        cells = []
        for a in AMPS[1:]:
            sel = [r for r in rows if r["cond"] == c and r["amp"] == a]
            cells.append(f"{mean(sel, 'v'):.3f} / {mean(sel, 'tex_gap'):.2f}")
        L.append(f"| {c} | " + " | ".join(cells) + " |")

    L += ["", "## 按条件和场景（幅度 0.4–0.75）：v / tex_gap / 模板", "",
          "| 条件 | " + " | ".join(SCENES) + " |", "|---|" + "---|" * len(SCENES)]
    for c in conds:
        cells = []
        for s in SCENES:
            sel = [r for r in rows if r["cond"] == c and r["scene"] == s and r["level"] > 0]
            cells.append(f"{mean(sel, 'v'):.3f} / {mean(sel, 'tex_gap'):.2f} / {mean(sel, 'tm_correct'):.2f}")
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L += ["", "每格 n：按条件 54 张；按幅度 18 张；按场景 18 张。看图：`sheet_R.jpg`、`sheet_K.jpg`。", ""]
    (OUT / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def sheet(letter, path, seed=0, cell=150):
    conds = [c for c, _, _ in conditions()]
    cols = [(s, li) for s in SCENES for li in range(len(AMPS))]
    lw, hh, g = 130, 26, 3
    G = Image.new("RGB", (lw + len(cols) * (cell + g), hh + len(conds) * (cell + g)), "white")
    d = ImageDraw.Draw(G)
    for c, (s, li) in enumerate(cols):
        d.text((lw + c * (cell + g) + 3, 7), f"{s} amp {AMPS[li]}", fill=(60, 60, 60))
    for r, cond in enumerate(conds):
        y = hh + r * (cell + g)
        d.text((6, y + cell // 2 - 6), cond, fill=(0, 0, 0))
        for c, (s, li) in enumerate(cols):
            G.paste(Image.open(IMG / cond / image_name(s, letter, seed, li)).convert("RGB").resize((cell, cell)),
                    (lw + c * (cell + g), y))
    G.save(path, quality=88)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("gen", "all"):
        gen()
    if what in ("analyze", "all"):
        analyze()
