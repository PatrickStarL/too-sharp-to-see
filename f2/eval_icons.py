"""Hidden icons: evaluation and analysis (icons.py makes the data; eval_f2.py is not edited).

The answer is read exactly as for letters: the class name is one token ("heart"), so we read the next-token
probability of every class name (lowercase plus capitalized, summed) and pick the best of the 4 options.
Same 448 px views (native, 32 px), same per-class calibration on level-0 images in the analysis.

  python eval_icons.py --model 2b --sanity                 GPU: clean silhouettes of ICONS + BACKUP
  python eval_icons.py --model 2b icons-paint_sd15         GPU: -> out/icons-paint_sd15/eval_<tag>.csv
  python eval_icons.py --model 2b --ib                     GPU: IllusionBench-ICON sample (4-way, A-D)
  python eval_icons.py ib-sample names.json                fix the sample (from the shards' image names)
                                                           -> f2/out/icons/illusionbench_icon_sample.csv
  python eval_icons.py ib-fetch                            download the needed shards (~4 GB, deleted
                                                           after), keep the sample -> data/f2/illusionbench-icon/
  python eval_icons.py ideal icons-paint_sd15              CPU: pixel observer v per image (icon templates)
  python eval_icons.py analyze                             CPU: -> out/icons/report.txt
"""
import argparse
import csv
import sys
from pathlib import Path
import time
import zlib

import numpy as np

import icons
from common import DATA, QC_OUT, SANITY_OUT, SIZE, image_name, load_rgb, read_meta

MODELS = {"2b": ("Qwen/Qwen2-VL-2B-Instruct", "qwen2vl2b"),
          "3b": ("Qwen/Qwen2.5-VL-3B-Instruct", "qwen25vl3b"),
          "7b": ("Qwen/Qwen2-VL-7B-Instruct", "qwen2vl7b")}
PROMPT = ("This image may contain a large object formed by the overall pattern of the scene. "
          "Which object is it? Options: {}. Answer with one word.")
IB = "illusionbench-icon"
IB_REPO = "arshiahemmat/IllusionBench"
IB_SHARDS = [5, 6, 12, 14, 17, 18, 22, 28]   # together: all 6 categories x 4 strengths
IB_PER_CELL = 40
IB_SAMPLE = QC_OUT / "icons" / "illusionbench_icon_sample.csv"   # shard, image_name: made by `ib-sample`
IB_CLASSES = {"animal": "an animal", "face_emoji": "a face", "music": "a musical instrument or note",
              "sport": "sports equipment", "stationary": "stationery or office supplies", "vehicle": "a vehicle"}
IB_PROMPT = ("This image may contain a large object hidden in the overall pattern of the scene. "
             "What kind of object is it?\n{}\nAnswer with the letter only.")


def options_for(key, cls, classes):
    """As common.options_for, over `classes`: target + 3 distractors, fixed per key."""
    rng = np.random.default_rng(zlib.crc32(str(key).encode()))
    opts = [cls] + [str(x) for x in rng.choice([c for c in classes if c != cls], 3, replace=False)]
    rng.shuffle(opts)
    return opts


def load_model(key, classes):
    import eval_f2
    import torch
    eval_f2.MODEL = MODELS[key][0]
    if key == "3b":
        from transformers import Qwen2_5_VLForConditionalGeneration
        eval_f2.Qwen2VLForConditionalGeneration = Qwen2_5_VLForConditionalGeneration
    if key == "7b":   # 16 GB of weights straight to the GPU (16 GB of RAM on the AWS box)
        import functools
        Q = eval_f2.Qwen2VLForConditionalGeneration
        load = Q.from_pretrained.__func__
        Q.from_pretrained = classmethod(functools.partial(lambda f, cls, *a, **k: f(cls, *a, device_map="cuda", **k), load))
    eval_f2.LETTERS = list(classes)   # eval_f2.Qwen checks that each is a single token

    class IconQwen(eval_f2.Qwen):
        def __init__(self):
            super().__init__()
            tok = self.proc.tokenizer
            cap = [tok.encode(c.capitalize(), add_special_tokens=False) for c in classes]
            assert all(len(x) == 1 for x in cap), cap
            self.cap = [x[0] for x in cap]
            self.abcd = [tok.encode(x, add_special_tokens=False)[0] for x in "ABCD"]

        @torch.no_grad()
        def _probs(self, img, text):
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
            t = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
            inp = self.proc(text=[t], images=[img], return_tensors="pt").to("cuda")
            return torch.softmax(self.model(**inp).logits[0, -1].float(), -1)

        def ask_names(self, img, options):
            p = self._probs(img, PROMPT.format(", ".join(options)))
            pc = (p[self.ids] + p[self.cap]).cpu().numpy()          # per class, both spellings
            mass4 = float(pc[[classes.index(o) for o in options]].sum())
            return np.log(pc + 1e-12), mass4

        def ask_abcd(self, img, option_texts):
            q = IB_PROMPT.format("\n".join(f"{a}. {t}" for a, t in zip("ABCD", option_texts)))
            p = self._probs(img, q)[self.abcd].cpu().numpy()
            return np.log(p + 1e-12), float(p.sum())

    return IconQwen()


ALL = icons.ICONS + icons.BACKUP   # the model reads all 14 names; a set's options come from its own classes


def sanity(model, tag):
    """Black silhouettes on white, 3 sizes/positions x (ICONS + BACKUP), native and 32 px views."""
    from PIL import Image
    from eval_f2 import view
    classes = ALL
    rows = []
    for frac, cx in [(0.7, 0.5), (0.5, 0.4), (0.35, 0.6)]:
        for c in classes:
            m = icons.icon_mask(c, SIZE, frac, (cx, 0.5))
            img = Image.fromarray(((1 - m) * 255).astype(np.uint8)).convert("RGB")
            opts = options_for(f"clean_{c}_{frac}", c, classes)
            for v, px in (("native", None), ("32px", 32)):
                lp, mass = model.ask_names(view(img, px), opts)
                pred = max(opts, key=lambda o: lp[classes.index(o)])
                rows.append((c, v, pred == c, mass))
    lines = [f"clean icons, {tag}: 3 sizes x {len(classes)} classes x 2 views"]
    for v in ("native", "32px"):
        sel = [r for r in rows if r[1] == v]
        lines.append(f"  {v:6s} acc {np.mean([r[2] for r in sel]):.2f}  option mass median "
                     f"{np.median([r[3] for r in sel]):.2f} min {min(r[3] for r in sel):.2f}")
    lines.append("  per class (right of 6): " + "  ".join(
        f"{c} {sum(r[2] for r in rows if r[0] == c)}" for c in classes))
    SANITY_OUT.mkdir(parents=True, exist_ok=True)
    (SANITY_OUT / f"sanity_icons_{tag}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def evaluate(model, tag, name):
    from eval_f2 import view
    classes = icons.ICONS
    rows, out, t0 = read_meta(DATA / name), [], time.time()
    for r in rows:
        opts = options_for(image_name(r["scene"], r["letter"], r["seed"], r["level"]), r["letter"], classes)
        img = load_rgb(r["path"])
        for v, px in (("native", None), ("32px", 32)):
            lp, mass = model.ask_names(view(img, px), opts)
            out.append(dict(file=r["file"], scene=r["scene"], cls=r["letter"], seed=r["seed"], level=r["level"],
                            param=r["param"], view=v, options="|".join(opts), mass=round(mass, 4),
                            **{f"lp_{c}": round(float(x), 4) for c, x in zip(ALL, lp)}))
    d = QC_OUT / name
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"eval_{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    ms = np.array([o["mass"] for o in out])
    print(f"{name}: {len(out)} passes in {time.time() - t0:.0f}s, option mass median {np.median(ms):.2f} "
          f"min {ms.min():.2f} -> {d / f'eval_{tag}.csv'}", flush=True)


# ------------------------------------------------------------------ IllusionBench-ICON
def ib_sample(names_json):
    """Fix the sample from the shards' image names (read without downloading the images)."""
    import json
    names = json.load(open(names_json))
    rng = np.random.default_rng(0)
    pool = {}
    for f, ns in sorted(names.items()):
        k = int(f.split("-")[1])
        if k in IB_SHARDS:
            for n in ns:
                cat, _, _, _, strength, _ = n[:-4].split("-")
                pool.setdefault((cat, strength), []).append((k, n))
    rows = []
    for cell, items in sorted(pool.items()):
        for i in sorted(rng.choice(len(items), min(IB_PER_CELL, len(items)), replace=False)):
            rows.append(dict(shard=items[i][0], image_name=items[i][1]))
    with open(IB_SAMPLE, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["shard", "image_name"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} images in {len(pool)} cells -> {IB_SAMPLE}")


def ib_fetch():
    """Download each needed shard, save the sampled images, delete the shard (IllusionBench, CC BY-NC 4.0)."""
    import io
    import os
    import shutil
    import tempfile

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image
    want = {}
    for r in csv.DictReader(open(IB_SAMPLE)):
        want.setdefault(int(r["shard"]), set()).add(r["image_name"])
    out = DATA / IB
    out.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=str(DATA))
    rows = []
    try:
        for k, names in sorted(want.items()):
            f = hf_hub_download(IB_REPO, f"data/Illusion_ICON-{k:05d}-of-00059.parquet", repo_type="dataset",
                                local_dir=tmp)
            pf = pq.ParquetFile(f)
            for g in range(pf.num_row_groups):
                t = pf.read_row_group(g)
                for name, img in zip(t.column("image_name").to_pylist(), t.column("image").to_pylist()):
                    if name in names:
                        cat, _, scene, diff, strength, _ = name[:-4].split("-")
                        fn = name.replace(" ", "_")
                        Image.open(io.BytesIO(img["bytes"])).convert("RGB").save(out / fn)
                        rows.append(dict(file=fn, category=cat, scene=scene, difficulty=diff, strength=strength))
            os.remove(f)
            print(f"  shard {k}: {len(rows)} images so far", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    with open(out / "meta.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} images -> {out}")


def ib_eval(model, tag):
    from eval_f2 import view
    from PIL import Image
    cats = list(IB_CLASSES)
    meta = list(csv.DictReader(open(DATA / IB / "meta.csv")))
    out, t0 = [], time.time()
    for r in meta:
        opts = options_for(r["file"], r["category"], cats)
        img = Image.open(DATA / IB / r["file"]).convert("RGB")
        for v, px in (("native", None), ("32px", 32)):
            lp, mass = model.ask_abcd(view(img, px), [IB_CLASSES[o] for o in opts])
            out.append(dict(r, view=v, options="|".join(opts), answer=opts.index(r["category"]),
                            pred=int(np.argmax(lp)), mass=round(mass, 4), **{f"lp{a}": round(float(x), 4)
                                                                             for a, x in zip("ABCD", lp)}))
    d = QC_OUT / IB
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"eval_{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(f"{IB}: {len(out)} passes in {time.time() - t0:.0f}s -> {d / f'eval_{tag}.csv'}", flush=True)


# ------------------------------------------------------------------ pixel observer
def ideal(name):
    from PIL import Image
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f1"))
    import ideal_observer as io_
    io_.LETTERS = list(icons.ICONS)
    io_.letter_mask = lambda c, n, frac=0.7, center=(0.5, 0.5): icons.icon_mask(c, n, frac, center)
    io_.templates.cache_clear()
    rows = read_meta(DATA / name)
    out = {}
    for k, r in enumerate(rows):
        out[r["file"]] = io_.visibility(Image.open(r["path"]), r["letter"], 0.7)["v"]
        if (k + 1) % 200 == 0:
            print(f"  {k + 1}/{len(rows)}", flush=True)
    (QC_OUT / name).mkdir(parents=True, exist_ok=True)
    with open(QC_OUT / name / "ideal.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["file", "ideal_v"])
        w.writerows(sorted(out.items()))
    print(QC_OUT / name / "ideal.csv")


# ------------------------------------------------------------------ analysis
def load_icons(name, tag):
    """Rows with 'correct' after per-class calibration on level 0 (as coco_screen.load_eval for letters)."""
    f = QC_OUT / name / f"eval_{tag}.csv"
    if not f.exists():
        return None
    ev = list(csv.DictReader(open(f)))
    for e in ev:
        e["level"] = int(e["level"])
        opts = e["options"].split("|")
        lp = np.array([float(e[f"lp_{c}"]) for c in opts])
        e["lp4"] = dict(zip(opts, lp - np.logaddexp.reduce(lp)))
    for v in {e["view"] for e in ev}:
        sel = [e for e in ev if e["view"] == v]
        offers = {}
        for e in sel:
            if e["level"] == 0:
                for c, x in e["lp4"].items():
                    offers.setdefault(c, []).append(x)
        prior = {c: np.mean(x) for c, x in offers.items()}
        for e in sel:
            cal = {c: x - prior[c] for c, x in e["lp4"].items()}
            e["correct"] = int(max(cal, key=cal.get) == e["cls"])
    return ev


def analyze():
    import coco_screen as cs
    from scipy.stats import binomtest
    from squint_stats import fit   # logistic fit with a 0.25 floor: threshold where p = 0.625
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    name = "icons-paint_sd15"
    vi = {r["file"]: float(r["ideal_v"]) for r in csv.DictReader(open(QC_OUT / name / "ideal.csv"))} \
        if (QC_OUT / name / "ideal.csv").exists() else {}
    vl = {r["file"]: float(r["ideal_v"]) for r in csv.DictReader(open(QC_OUT / "formal-paint_sd15" / "ideal.csv"))}
    say("== Painted icons vs painted letters: same 20 bases, same 7 overlay amplitudes, 4-way, calibrated")
    for key, (_, tag) in MODELS.items():
        ic, le = load_icons(name, tag), cs.load_eval("formal-paint_sd15", tag)
        if not ic:
            continue
        say(f"\n{tag}: level (amp)   icons native / 32px     letters native / 32px")
        for L in range(7):
            a = {v: np.mean([e["correct"] for e in ic if e["level"] == L and e["view"] == v]) for v in ("native", "32px")}
            b = {v: np.mean([e["correct"] for e in le if e["level"] == L and e["view"] == v]) for v in ("native", "32px")} \
                if le else {"native": np.nan, "32px": np.nan}
            amp = next(float(e["param"]) for e in ic if e["level"] == L)
            say(f"   L{L} ({amp:4.2f})        {a['native']:.2f} / {a['32px']:.2f}            "
                f"{b['native']:.2f} / {b['32px']:.2f}")
        files = sorted({e["file"] for e in ic if 2 <= e["level"] <= 4})
        acc = {(e["file"], e["view"]): e["correct"] for e in ic}
        x = np.array([acc[(f, "native")] for f in files])
        y = np.array([acc[(f, "32px")] for f in files])
        n01, n10 = int(((x == 0) & (y == 1)).sum()), int(((x == 1) & (y == 0)).sum())
        say(f"   icons, levels 2-4 (n={len(files)}): 32px - native {y.mean() - x.mean():+.2f} "
            f"(McNemar p = {binomtest(n01, n01 + n10).pvalue:.2g})")
        if vi:   # thresholds in pixel-observer units: icons vs letters
            for lab, ev, vv in (("icons", ic, vi), ("letters", le, vl)):
                if not ev:
                    continue
                th = []
                for v in ("native", "32px"):
                    sel = [e for e in ev if e["view"] == v and e["level"] > 0 and e["file"] in vv]
                    th.append(fit(np.array([vv[e["file"]] for e in sel]), np.array([e["correct"] for e in sel], float)))
                say(f"   {lab:7s} threshold in v (acc 0.625): native {th[0]:.3f}, 32px {th[1]:.3f}")
    if vi:
        say("\npixel observer v by level (median): icons " + " ".join(
            f"{np.median([vi[f] for f in vi if f.endswith(f'_L{L}.png')]):.3f}" for L in range(7))
            + " | letters " + " ".join(f"{np.median([vl[f] for f in vl if f.endswith(f'_L{L}.png')]):.3f}"
                                     for L in range(7)))
    say("\n== IllusionBench-ICON sample: 6 categories x 4 strengths x 40, 4-way A-D (chance 0.25), uncalibrated")
    for key, (_, tag) in MODELS.items():
        f = QC_OUT / IB / f"eval_{tag}.csv"
        if not f.exists():
            continue
        ev = list(csv.DictReader(open(f)))
        acc = {(e["file"], e["view"]): int(e["pred"] == e["answer"]) for e in ev}
        meta = {e["file"]: e for e in ev}
        say(f"\n{tag}: strength   native   32px   (n)")
        for s in sorted({m["strength"] for m in meta.values()}):
            fs = [f for f, m in meta.items() if m["strength"] == s]
            say(f"   {s:>4s}       {np.mean([acc[(f, 'native')] for f in fs]):.2f}   "
                f"{np.mean([acc[(f, '32px')] for f in fs]):.2f}   ({len(fs)})")
        fs = sorted(meta)
        x = np.array([acc[(f, "native")] for f in fs])
        y = np.array([acc[(f, "32px")] for f in fs])
        n01, n10 = int(((x == 0) & (y == 1)).sum()), int(((x == 1) & (y == 0)).sum())
        say(f"   all: native {x.mean():.2f}, 32px {y.mean():.2f}, diff {y.mean() - x.mean():+.2f} "
            f"(McNemar p = {binomtest(n01, n01 + n10).pvalue:.2g})")
    (QC_OUT / "icons").mkdir(parents=True, exist_ok=True)
    (QC_OUT / "icons" / "report.txt").write_text("\n".join(lines) + "\n")
    print(QC_OUT / "icons" / "report.txt")


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("ib-sample", "ib-fetch", "ideal", "analyze"):
        cmd = sys.argv[1]
        if cmd == "ib-sample":
            ib_sample(sys.argv[2])
        elif cmd == "ib-fetch":
            ib_fetch()
        elif cmd == "ideal":
            ideal(sys.argv[2])
        else:
            analyze()
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--model", choices=list(MODELS), default="2b")
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--ib", action="store_true")
    a = ap.parse_args()
    model, tag = load_model(a.model, ALL), MODELS[a.model][1]   # one load per process (7B fills the GPU)
    if a.sanity:
        sanity(model, tag)
    for n in a.names:
        evaluate(model, tag, n)
    if a.ib:
        ib_eval(model, tag)


if __name__ == "__main__":
    main()
