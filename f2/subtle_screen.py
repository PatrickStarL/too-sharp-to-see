"""F2 subtle screen: weaker letters, meant to be hard to spot at a glance and easy to see when squinting.

The 11-27 screen (coco_screen.py) darkened the letter by 0.4-0.75 and used a sharp, full-contrast ControlNet
control image; to the eye every letter was obvious. Here the letter is 3-7x weaker and has softer edges.
Base photos: a 20-photo subset of the landscape set (2 per scene group, every letter twice).

Conditions (folder land-<cfg>_<model>; 4 levels, level 0 = no letter, same seed at every level):
  lo        overlay only: darken amplitude 0 / 0.1 / 0.2 / 0.3, edge blur 0.05 (model "paint", CPU)
  li<S>     the same overlays, then img2img at strength S with the plain caption
  qs<K>     ControlNet QR Code Monster at scale K; control = mid-gray with a soft letter (edge blur 0.05)
            that is 0 / 32 / 64 / 128 gray levels darker. Level 0 is a flat gray control: the letter-free twin
Every image gets the coco_screen scores (eval with Qwen, ideal v, tex_gap, sem_gap) plus the naked-eye
visibility from eye.py.

Usage (in f2/):
  python subtle_screen.py run paint --cfg lo
  python subtle_screen.py run sd15 --cfg li0.3,li0.5,qs1.1,qs1.5
  python subtle_screen.py run sdxl --cfg li0.6,li0.75,qs1.1,qs1.5
  python subtle_screen.py analyze          -> out/subtle/report.txt, table.csv, sheet_*.jpg
  python subtle_screen.py compare          -> out/subtle/compare_*.jpg, lo_by_eye.jpg (CPU)
"""
import argparse
import csv
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

import coco_screen as cs
from common import DATA, QC_OUT, image_name, mask, read_meta, write_meta

cs.use_set("land")
SUB = [f"u{10 * g + (2 * g + k) % 10:03d}" for g in range(10) for k in (0, 1)]   # 2 per group, letters cycle
LO_AMPS = [0.0, 0.1, 0.2, 0.3]
LO_BLUR = 0.05
QS_DARK = [0, 32, 64, 128]       # gray levels the letter is darker than the 128 background
OUT = QC_OUT / "subtle"
CFG_RE = r"lo|li\d*\.?\d+|qs\d*\.?\d+"


def bases():
    return [b for b in cs.bases() if b["scene"] in SUB]


def name_of(cfg, model):
    if not re.fullmatch(CFG_RE, cfg):
        raise SystemExit(f"unknown config {cfg!r}; use lo, li<strength> or qs<scale>")
    return f"land-{cfg}_{'sd15' if model == 'paint' else model}"


def overlay_soft(base, letter, amp):
    x = np.asarray(base, np.float32) / 255.0
    m = mask(letter, blur=LO_BLUR)
    x = x - 2 * amp * (m - m.mean())[..., None]
    return Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8))


def control_soft(letter, dark):
    return Image.fromarray((128 - dark * mask(letter, blur=LO_BLUR)).round().astype(np.uint8)).convert("RGB")


def gen(model, cfgs):
    bs = bases()
    if model == "paint":
        for cfg in cfgs:
            name, rows = name_of(cfg, model), []
            (DATA / name).mkdir(parents=True, exist_ok=True)
            for b in bs:
                base = Image.open(DATA / b["base"]).convert("RGB")
                for L, amp in enumerate(LO_AMPS):
                    r = cs.meta_row(name, b, L, amp)
                    overlay_soft(base, b["letter"], amp).save(DATA / name / r["file"])
                    rows.append(r)
            write_meta(rows, DATA / name)
            print(f"{name}: {len(rows)} images", flush=True)
        return

    import gc

    import torch

    import models
    from models import generate, load
    pipes = {}

    def pipe_for(kind):
        if kind not in pipes:
            pipes.clear()                 # one pipeline at a time (the AWS box has 16 GB RAM)
            gc.collect()
            torch.cuda.empty_cache()
            p = load(model, kind)
            if model == "sdxl" and torch.cuda.get_device_properties(0).total_memory > 20e9:
                p.remove_all_hooks()      # a 24 GB GPU holds SDXL whole: no CPU offload
                p.to("cuda")
            pipes[kind] = p
        return pipes[kind]

    for cfg in cfgs:
        # li: like coco_screen's b (no text words in the negative); qs: like qr (repo negative, which bans letters)
        models.NEGATIVE = cs.NEG_NO_TEXT if cfg.startswith("li") else cs.NEGATIVE
        name = name_of(cfg, model)
        out, rows, t0, n = DATA / name, [], time.time(), 0
        out.mkdir(parents=True, exist_ok=True)
        k = float(cfg[2:]) if cfg != "lo" else None
        levels = list(enumerate(QS_DARK if cfg.startswith("qs") else LO_AMPS))
        for b in bs:
            base = Image.open(DATA / b["base"]).convert("RGB")
            for L, param in levels:
                r = cs.meta_row(name, b, L, param, "cn_dark" if cfg.startswith("qs") else "amp")
                rows.append(r)
                if (out / r["file"]).exists():
                    continue
                if cfg.startswith("li"):
                    img = generate(pipe_for("img2img"), b["caption"], b["gen_seed"],
                                   image=overlay_soft(base, b["letter"], param), strength=k)
                else:
                    img = generate(pipe_for("controlnet"), b["caption"], b["gen_seed"],
                                   image=control_soft(b["letter"], param), controlnet_conditioning_scale=k)
                img.save(out / r["file"])
                n += 1
        write_meta(rows, out)
        print(f"{name}: {len(rows)} images, {n} new [{time.time() - t0:.0f}s]", flush=True)


def run(model, cfgs):
    gen(model, cfgs)
    names = [name_of(c, model) for c in cfgs]
    subprocess.run([sys.executable, str(Path(__file__).with_name("eval_f2.py")), *names], check=True)
    cs.score_folders(names)


# ------------------------------------------------------------------ analysis (CPU)
def folders_present():
    """The subtle folders plus the 11-27 land folders, restricted to the 20 subset scenes."""
    old = [f"land-{c}_{m}" for m, cfgs in (("sd15", ["paint", "b", "c"]), ("sdxl", ["a0.85", "qr"])) for c in cfgs]
    new = sorted(p.name for p in QC_OUT.glob("land-*_*") if re.fullmatch(rf"land-({CFG_RE})_\w+", p.name))
    return [n for n in old + new if (QC_OUT / n / "scores.csv").exists()]


def load_subtle():
    """(names, {folder: rows}) for the 20 subset scenes: scores, Qwen correctness under cs.VLM, eye.py
    visibility (eye, eye_contrast, eye_tex) and surv (ideal v above the letter-free null)."""
    import eye
    names = folders_present()
    data = {n: [r for r in rows if r["scene"] in SUB] for n, rows in cs.load_folders(names).items()}
    cut = {}
    for rows in data.values():                 # letter-free null per letter, as in coco_screen.analyze
        for r in rows:
            if r["level"] == 0:
                for L, x in zip(cs.LETTERS, r["null"]):
                    cut.setdefault(L, []).append(x)
    cut = {L: np.percentile(x, 99) + 0.02 for L, x in cut.items()}
    for name, rows in data.items():
        es = eye.for_rows(rows, DATA / name)
        for r in rows:
            r.update(es[r["file"]])
            r["surv"] = r["v"] >= cut[r["letter"]]
    return names, data


def analyze(vlm="qwen2vl2b"):
    """vlm: which evaluation to read (qwen2vl2b, or qwen2vl7b from eval_7b.py); 7B goes to out/subtle/7b/."""
    global OUT
    cs.VLM = vlm
    if vlm != "qwen2vl2b":
        OUT = OUT / vlm.replace("qwen2vl", "")
    names, data = load_subtle()
    lines, table = [], []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say(f"VLM: {vlm}. {len(SUB)} landscape bases (2 per group). eye = naked-eye visibility in threshold units (eye.py): "
        "~1 at threshold, >3 obvious")
    say(f"lo/li levels: amp {LO_AMPS[1:]}; qs levels: control letter {QS_DARK[1:]} gray levels darker; "
        "11-27 folders: amp 0.4/0.55/0.75 (qr: scale 0.8/1.1/1.4)\n")
    say(f"{'folder':20s} {'lvl':>3s} {'n':>3s} {'eye':>5s} {'contr':>6s} {'tex':>5s} {'surv':>5s} {'v':>6s} "
        f"{'sem':>5s} {'native':>6s} {'32px':>5s} {'gain':>5s}")
    for name, rows in data.items():
        for L in (1, 2, 3):
            s = [r for r in rows if r["level"] == L]
            row = dict(folder=name, level=L, n=len(s), eye=np.median([r["eye"] for r in s]),
                       contrast=np.median([abs(r["eye_contrast"]) for r in s]),
                       tex=np.median([r["tex_gap"] for r in s]), survive=np.mean([r["surv"] for r in s]),
                       v=np.median([r["v"] for r in s]), sem=np.median([r["sem_gap"] for r in s]),
                       native=np.mean([r["native"] for r in s]), px32=np.mean([r["px32"] for r in s]))
            row["gain"] = row["px32"] - row["native"]
            table.append(row)
            say(f"{name:20s} {L:3d} {row['n']:3d} {row['eye']:5.1f} {row['contrast']:6.3f} {row['tex']:5.2f} "
                f"{row['survive']:5.2f} {row['v']:6.3f} {row['sem']:5.2f} {row['native']:6.2f} {row['px32']:5.2f} "
                f"{row['gain']:+5.2f}")
        say()
    say("eye, contr (|letter contrast|, Weber), tex, v, sem = medians; native/32px = Qwen accuracy (chance 0.25); "
        "gain = 32px - native")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    with open(OUT / "table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()} for t in table])
    for L in (1, 2, 3):
        sheet(names, L)


def sheet(names, level, t=150):
    """Rows: the 20 bases; columns: every folder at one level, each followed by its 32 px view."""
    from PIL import ImageDraw
    bs = bases()
    pad, top, lab = 4, 30, 110
    cols = len(names) * 2
    im = Image.new("RGB", (lab + cols * (t + pad), top + len(bs) * (t + pad)), "white")
    d = ImageDraw.Draw(im)
    for j, n in enumerate(names):
        d.text((lab + 2 * j * (t + pad) + 2, 4), f"{n.replace('land-', '')}  | 32px", fill="black")
    d.text((4, 4), f"level {level}", fill="black")
    for i, b in enumerate(bs):
        y = top + i * (t + pad)
        d.text((4, y + 4), f"{b['group']}\n{b['scene']}\nletter {b['letter']}", fill="black")
        for j, n in enumerate(names):
            p = DATA / n / image_name(b["scene"], b["letter"], 0, level)
            if p.exists():
                x = Image.open(p).convert("RGB")
                sq = x.resize((32, 32), Image.BOX).resize(x.size, Image.BILINEAR)
                im.paste(x.resize((t, t), Image.LANCZOS), (lab + 2 * j * (t + pad), y))
                im.paste(sq.resize((t, t), Image.LANCZOS), (lab + (2 * j + 1) * (t + pad), y))
    OUT.mkdir(parents=True, exist_ok=True)
    im.save(OUT / f"sheet_L{level}.jpg", quality=85)


PICK = ["u000", "u013", "u024", "u037", "u049", "u062", "u075", "u098"]   # 8 bases for the comparison sheets
COMPARE = {   # sheet name: [(folder, level), ...]; each image is followed by its 32 px view
    "compare_L3": [("land-lo_sd15", 3), ("land-li0.5_sd15", 3), ("land-qs1.1_sd15", 3), ("land-qs1.5_sd15", 3),
                   ("land-qr_sdxl", 3)],
    "compare_sdxl": [("land-li0.75_sdxl", 3), ("land-qs1.5_sdxl", 2), ("land-qs1.5_sdxl", 3)],
}


def compare(t=160):
    """out/subtle/compare_*.jpg (columns above, 8 bases) and lo_by_eye.jpg (the overlay-only levels,
    bases sorted from least to most visible by eye.py)."""
    import eye
    from PIL import ImageDraw
    bs = {b["scene"]: b for b in bases()}
    OUT.mkdir(parents=True, exist_ok=True)
    for sheet_name, cols in COMPARE.items():
        if not all((DATA / n).exists() for n, _ in cols):
            continue
        im = Image.new("RGB", (90 + len(cols) * 2 * (t + 3), 18 + len(PICK) * (t + 3)), "white")
        d = ImageDraw.Draw(im)
        for j, (n, L) in enumerate(cols):
            d.text((90 + 2 * j * (t + 3), 3), f"{n.replace('land-', '')} L{L} | 32px", fill="black")
        for i, sc in enumerate(PICK):
            y = 18 + i * (t + 3)
            d.text((3, y + 3), f"{sc}\n{bs[sc]['group']}\n{bs[sc]['letter']}", fill="black")
            for j, (n, L) in enumerate(cols):
                x = Image.open(DATA / n / image_name(sc, bs[sc]["letter"], 0, L)).convert("RGB")
                sq = x.resize((32, 32), Image.BOX).resize(x.size, Image.BILINEAR)
                im.paste(x.resize((t, t), Image.LANCZOS), (90 + 2 * j * (t + 3), y))
                im.paste(sq.resize((t, t), Image.LANCZOS), (90 + (2 * j + 1) * (t + 3), y))
        im.save(OUT / f"{sheet_name}.jpg", quality=85)
        print(OUT / f"{sheet_name}.jpg", flush=True)
    name = "land-lo_sd15"
    rows = read_meta(DATA / name)
    es = eye.for_rows(rows, DATA / name)
    order = sorted(bs, key=lambda sc: es[image_name(sc, bs[sc]["letter"], 0, 2)]["eye"])
    t2 = 140
    im = Image.new("RGB", (60 + len(order) * (t2 + 3), 18 + 3 * (t2 + 3) + 14), "white")
    d = ImageDraw.Draw(im)
    for i, L in enumerate((1, 2, 3)):
        d.text((3, 18 + i * (t2 + 3) + 3), f"amp\n{LO_AMPS[L]}", fill="black")
    for j, sc in enumerate(order):
        x0 = 60 + j * (t2 + 3)
        d.text((x0 + 2, 3), sc, fill="black")
        for i, L in enumerate((1, 2, 3)):
            f = image_name(sc, bs[sc]["letter"], 0, L)
            im.paste(Image.open(DATA / name / f).convert("RGB").resize((t2, t2), Image.LANCZOS),
                     (x0, 18 + i * (t2 + 3)))
        d.text((x0 + 2, 18 + 3 * (t2 + 3)), "eye " + " / ".join(
            f"{es[image_name(sc, bs[sc]['letter'], 0, L)]['eye']:.1f}" for L in (1, 2, 3)), fill="black")
    im.save(OUT / "lo_by_eye.jpg", quality=85)
    print(OUT / "lo_by_eye.jpg", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "gen", "analyze", "compare"])
    ap.add_argument("model", nargs="?", default="paint", help="paint, sd15, rv51 or sdxl")
    ap.add_argument("--cfg", default="", help="comma-separated: lo (paint only), li<strength>, qs<scale>")
    ap.add_argument("--vlm", default="qwen2vl2b", help="analyze: qwen2vl2b (default) or qwen2vl7b")
    a = ap.parse_args()
    cfgs = [c for c in a.cfg.split(",") if c]
    if a.cmd == "analyze":
        analyze(a.vlm)
        return
    if a.cmd == "compare":
        compare()
        return
    if not cfgs:
        raise SystemExit("--cfg is required")
    gen(a.model, cfgs) if a.cmd == "gen" else run(a.model, cfgs)


if __name__ == "__main__":
    main()
