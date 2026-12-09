"""Many-scene screen for the F2 illusion: real photos as bases, a letter overlay, then an img2img redraw.

Why: the formal run has only two generated scenes, and the snow redraw often breaks the letter. This
screens many natural scenes, three SD versions, redraw strengths and prompt variants on one small grid,
to choose the settings of the next formal set.

Two base sets (--set; default coco). Photos are centre-cropped to 512 px; each base carries one letter.
Because the bases are real photos, every model redraws the very same input.
  coco  40 COCO val2017 photos, "complex scenes": nature 16, urban 8, indoor 8, close-up 8 (by caption
        keywords; few people; no text in the photo). Prompt = the photo's first COCO caption.
  land  100 Unsplash Lite photos, "simple scenes": 10 landscape groups (forest, river, lake, waterfall,
        mountain, ocean, desert, field, snow, rock) x 10, every letter once per group; no people, animals,
        buildings, vehicles or text, no black-and-white. Prompt = the photo's AI description.
Only ids and urls are in git (out/<set>/bases.csv); the photos download again by url when missing.

Folders (data/f2/<name>, f2/out/<name>; <set>- instead of coco- for the land set), levels 0..3 = AMPS:
  coco-paint_sd15        overlay only, no model (the _sd15 suffix only satisfies the folder-name rule)
  coco-a<S>_<model>      redraw at strength S; caption; the repo's negative prompt (which lists "letters")
  coco-b_<model>         strength 0.7; caption; negative prompt without the text words
  coco-c_<model>         as b, caption + SHADOW (the same for every letter)
  coco-d_<model>         as b, caption + "faintly forming the letter X" (the letter is named in the prompt);
                         level 0 is b's level 0, so the letter-free reference stays letter-free
  coco-dleak_<model>     level 0 = b's level 0; level 1 = the letter prompt with NO overlay:
                         how much letter does the text alone draw?
  coco-qr_<model>        ControlNet QR Code Monster (the team's original illusion method): text-to-image from
                         the caption, control image = black letter on mid-gray; levels 0..3 = conditioning
                         scale QR_SCALES (0 = no control = letter-free). Does not use the photo, so it is
                         not paired with paint.
  coco-qre_<model>       as qr, but the control stops at 60% of the steps (control_guidance_end 0.6)

Config names for --cfg: a<S> (e.g. a0.55), b, c, d, dleak, qr, qre. Default: all of the model's configs.

Steps (from f2/; add --set land for the landscape set):
  python coco_screen.py select [--set land]     # once, done: bases.csv is in git; photos re-download by url
  python coco_screen.py run paint               # overlay only (CPU) + Qwen + scores
  python coco_screen.py run sd15 --cfg a0.4,a0.55     # GPU: generate, Qwen (eval_f2.py), scores
  python coco_screen.py analyze                 # -> out/<set>/report.txt, table.csv, sheet_<model>_L2.jpg
  (run = gen + eval + score; each also works alone: gen / eval / score <model> [--cfg ...])
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from common import DATA, LETTER_FRAC, LETTERS, NEGATIVE, QC_OUT, SIZE, image_name, load_lum, read_meta, write_meta
from method_overlay import overlay

RAW = DATA.parent / "coco" / "raw"
RAW_LAND = DATA.parent / "unsplash" / "raw"   # Unsplash Lite: photos.tsv000, keywords.tsv000
SEED0S = {"coco": 7000, "land": 8000}
SET = "coco"
BASES = DATA / "bases" / "coco"
CAPTIONS = QC_OUT / "coco" / "bases.csv"     # the chosen bases and captions (in git, so AWS can rebuild)
OUT = QC_OUT / "coco"
SEED0 = SEED0S["coco"]


def use_set(name):
    """Switch every path and folder prefix to one base set."""
    global SET, BASES, CAPTIONS, OUT, SEED0
    SET, BASES, CAPTIONS, OUT, SEED0 = name, DATA / "bases" / name, QC_OUT / name / "bases.csv", QC_OUT / name, \
        SEED0S[name]


N_BASES = 40
GROUPS = {  # group: (caption keywords, how many bases, max share of the image covered by COCO objects)
    "nature": (r"mountains?|snow|snowy|forest|trees|woods|field|meadow|hills?|hillside|beach|ocean|lake|river|"
               r"desert|grass|clouds|sunset|waves|valley", 16, 0.25),
    "urban": (r"street|city|buildings|skyline|road|traffic|bridge|town|downtown|alley|intersection", 8, 0.3),
    "indoor": (r"kitchen|living room|bedroom|bathroom|office|restaurant|library|dining room", 8, 0.6),
    "closeup": (r"pizza|vegetables|broccoli|fruit|cake|sandwich|herd|zebras|giraffes|sheep|cows|flowers|"
                r"elephants|donuts|oranges", 8, 1.0),
}
NO_TEXT = r"\b(sign|signs|text|written|words|word|letter|letters|logo|banner|graffiti|poster|billboard|number|" \
          r"numbers|clock|license|menu|book|books|screen|laptop|computer|tv|television|monitor)\b"
EXCLUDE = {573391, 110784, 511453, 530836, 8629}   # eye check: text in the photo (timestamp, signs, labels, ad), photo collage
AMPS = [0.0, 0.4, 0.55, 0.75]
STRENGTHS = {"sd15": [0.4, 0.55, 0.7, 0.85], "rv51": [0.4, 0.55, 0.7, 0.85], "sdxl": [0.55, 0.7, 0.85, 0.9]}
I2I = 0.7
NEG_NO_TEXT = "watermark, signature, lowres, blurry, deformed"
SHADOW = "with deep dark shadows"
LAND_GROUPS = {  # Unsplash AI description keywords; the first group that matches wins
    "forest": r"forest|woods|pine trees|trees", "river": r"river|stream|creek", "lake": r"lake|pond",
    "waterfall": r"waterfall|falls", "mountain": r"mountain|mountains|ridge|peak",
    "ocean": r"ocean|sea|waves|seashore|coast", "desert": r"desert|dunes|sand",
    "field": r"field|meadow|grass field|grassland|hill|hills", "snow": r"snow|snowy|glacier|ice",
    "rock": r"canyon|rock formation|cliff|rocks",
}
LAND_PER_GROUP = 10
LAND_BAD_KW = {"person", "people", "human", "man", "woman", "girl", "boy", "child", "animal", "dog", "cat", "bird",
               "horse", "car", "vehicle", "building", "house", "architecture", "city", "boat", "text", "sign", "road",
               "bridge", "tent", "hiking", "furniture", "food", "logo", "label", "airplane", "fish", "cow", "sheep",
               "deer", "insect", "wildlife", "mammal", "flower", "blossom", "night", "town", "street", "monochrome"}
LAND_BAD_DESC = (r"\b(man|woman|person|people|car|cars|house|houses|building|buildings|bird|birds|dog|road|boat|"
                 r"ship|text|sign|street|wall|walls|city|town|village|bridge|grayscale|greyscale|black and white|"
                 r"monochrome|night|stars|milky way|aurora|palm tree|flower|flowers)\b")
EXCLUDE_LAND = {"T431bquULpM", "mR_HR8NZwg8", "kCpCd6oQTCw", "T98W3jQkRc0", "HgDOBK2POUM", "T3WsIW4QwDU", "f9bkzNQyylg"}   # eye check: bonfires, vehicle, horses, haystacks, cabins, figure in ice
QR_SCALES = [0.0, 0.8, 1.1, 1.4]
QRE_END = 0.6


def configs(model):
    if model == "paint":
        return ["paint"]
    return [f"a{s:g}" for s in STRENGTHS[model]] + ["b", "c", "d", "dleak", "qr", "qre"]


def folders(model, cfgs=None):
    if model == "paint":
        return [f"{SET}-paint_sd15"]
    cfgs = cfgs or configs(model)
    bad = [c for c in cfgs if c not in configs(model)]
    if bad:
        raise SystemExit(f"unknown config(s) {bad} for {model}; choose from {configs(model)}")
    return [f"{SET}-{c}_{model}" for c in cfgs]


# ------------------------------------------------------------------ select bases (local, CPU)
def select():
    import urllib.request
    cap = json.load(open(RAW / "annotations" / "captions_val2017.json"))
    ins = json.load(open(RAW / "annotations" / "instances_val2017.json"))
    imgs = {i["id"]: i for i in cap["images"]}
    caps = {}
    for a in sorted(cap["annotations"], key=lambda a: a["id"]):
        caps.setdefault(a["image_id"], []).append(a["caption"].strip().rstrip(".").strip())
    person, things = {}, {}
    for a in ins["annotations"]:
        things[a["image_id"]] = things.get(a["image_id"], 0) + a["area"]
        if a["category_id"] == 1:
            person[a["image_id"]] = person.get(a["image_id"], 0) + a["area"]
    rng = np.random.default_rng(0)
    chosen, used = [], set()
    for g, (kw, n, max_things) in GROUPS.items():
        ok = []
        for i, im in sorted(imgs.items()):
            cs = caps.get(i, [])
            text, area = " ".join(cs).lower(), im["width"] * im["height"]
            if (i in used or min(im["width"], im["height"]) < 400 or not re.search(rf"\b({kw})\b", cs[0].lower())
                    or re.search(NO_TEXT, text) or person.get(i, 0) > 0.02 * area
                    or things.get(i, 0) > max_things * area
                    or (g in ("nature", "urban") and re.search(rf"\b({GROUPS['indoor'][0]})\b", text))):
                continue
            ok.append(i)
        order = [int(i) for i in rng.permutation(ok)]
        pick = [i for i in order[:n] if i not in EXCLUDE]
        pick += [i for i in order[n:] if i not in EXCLUDE][:n - len(pick)]   # replace excluded photos in place
        print(f"{g}: {len(ok)} candidates, picked {n}")
        for i in pick:
            used.add(i)
            chosen.append((g, i))
    BASES.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, (g, i) in enumerate(chosen):
        f = RAW / "images" / imgs[i]["file_name"]
        f.parent.mkdir(parents=True, exist_ok=True)
        if not f.exists():
            urllib.request.urlretrieve(imgs[i]["coco_url"], f)
        im = Image.open(f).convert("RGB")
        s = min(im.size)
        x, y = (im.width - s) // 2, (im.height - s) // 2
        im.crop((x, y, x + s, y + s)).resize((SIZE, SIZE), Image.LANCZOS).save(BASES / f"c{i}.png")
        rows.append(dict(scene=f"c{i}", group=g, letter=LETTERS[k % len(LETTERS)], coco_id=i,
                         caption=caps[i][0], coco_url=imgs[i]["coco_url"]))
    with open(CAPTIONS, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} bases -> {BASES}, captions -> {CAPTIONS}")


def select_land():
    """Pick LAND_PER_GROUP Unsplash Lite photos per landscape group (needs data/unsplash/raw)."""
    rng = np.random.default_rng(0)
    csv.field_size_limit(10 ** 8)
    photos = {r["photo_id"]: r for r in csv.DictReader(open(RAW_LAND / "photos.tsv000"), delimiter="\t")}
    kw = {}
    for r in csv.DictReader(open(RAW_LAND / "keywords.tsv000"), delimiter="\t"):
        c = max(float(r["ai_service_1_confidence"] or 0), 100 * float(r["ai_service_2_confidence"] or 0))
        kw.setdefault(r["photo_id"], {})[r["keyword"].lower()] = c
    cand = {g: [] for g in LAND_GROUPS}
    for pid, p in sorted(photos.items()):
        d = (p["ai_description"] or "").strip()
        if (not d or float(p["photo_width"]) < 1500 or float(p["photo_height"]) < 1000
                or any(kw.get(pid, {}).get(b, 0) >= 30 for b in LAND_BAD_KW) or re.search(LAND_BAD_DESC, d.lower())):
            continue
        for g, rx in LAND_GROUPS.items():
            if re.search(rf"\b({rx})\b", d.lower()):
                cand[g].append(pid)
                break
    BASES.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for g, ids in cand.items():
        order = [ids[i] for i in rng.permutation(len(ids))]
        pick = [pid for pid in order if pid not in EXCLUDE_LAND][:LAND_PER_GROUP]   # excluded ones are replaced
        print(f"{g}: {len(ids)} candidates, picked {len(pick)}")
        for j, pid in enumerate(pick):
            rows.append(dict(scene=f"u{len(rows):03d}", group=g, letter=LETTERS[j % len(LETTERS)], unsplash_id=pid,
                             caption=photos[pid]["ai_description"].strip(), url=photos[pid]["photo_image_url"]))
    for r in rows:
        _fetch(r, DATA / "bases" / SET / f"{r['scene']}.png")
    with open(CAPTIONS, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} bases -> {BASES}, captions -> {CAPTIONS}")


def _fetch(r, dst):
    """Download one photo by url, centre-crop it and save it at SIZE x SIZE."""
    import io
    import urllib.request
    url = r.get("url") or r["coco_url"]
    if "unsplash.com" in url:
        url += "?w=1024&fm=jpg&q=90"   # Unsplash originals are several thousand px wide
    with urllib.request.urlopen(url, timeout=60) as fh:
        im = Image.open(io.BytesIO(fh.read())).convert("RGB")
    s = min(im.size)
    x, y = (im.width - s) // 2, (im.height - s) // 2
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.crop((x, y, x + s, y + s)).resize((SIZE, SIZE), Image.LANCZOS).save(dst)


def bases():
    rows = list(csv.DictReader(open(CAPTIONS)))
    for k, r in enumerate(rows):
        r["seed"], r["gen_seed"] = 0, SEED0 + k
        r["base"] = f"bases/{SET}/{r['scene']}.png"
        if not (DATA / r["base"]).exists():   # on a fresh machine: rebuild the crop from the url
            _fetch(r, DATA / r["base"])
    return rows


def groups_of(bs):
    return list(dict.fromkeys(b["group"] for b in bs))


# ------------------------------------------------------------------ generation (GPU)
def meta_row(name, b, level, param, param_name="amp"):
    return dict(file=image_name(b["scene"], b["letter"], 0, level), method=name, scene=b["scene"],
                letter=b["letter"], seed=0, level=level, param=param, param_name=param_name, base=b["base"])


def control_image(letter):
    """Black letter on mid-gray, as recommended for QR Code Monster v2 (same as f1/gen_controlnet.py)."""
    from common import mask
    return Image.fromarray((128 * (1 - mask(letter))).round().astype(np.uint8)).convert("RGB")


def gen(model, cfgs=None):
    bs = bases()
    if model == "paint":
        name, rows = f"{SET}-paint_sd15", []
        (DATA / name).mkdir(parents=True, exist_ok=True)
        for b in bs:
            base = Image.open(DATA / b["base"]).convert("RGB")
            for L, amp in enumerate(AMPS):
                r = meta_row(name, b, L, amp)
                overlay(base, b["letter"], amp).save(DATA / name / r["file"])
                rows.append(r)
        write_meta(rows, DATA / name)
        print(f"{name}: {len(rows)} images")
        return

    import torch

    import models
    from models import generate, load
    cfgs = cfgs or configs(model)
    folders(model, cfgs)   # validates the names
    pipes = {}

    def pipe_for(kind):
        if kind not in pipes:
            for k in list(pipes):        # one pipeline at a time (the AWS box has 16 GB RAM)
                del pipes[k]
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            p = load(model, kind)
            if model == "sdxl" and torch.cuda.get_device_properties(0).total_memory > 20e9:
                try:   # models.py offloads SDXL to fit 8 GB; a 24 GB GPU holds it whole and runs much faster
                    p.remove_all_hooks()
                    p.to("cuda")
                    print("SDXL: CPU offload off (GPU has > 20 GB)", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"SDXL: keeping CPU offload ({e})", flush=True)
            pipes[kind] = p
        return pipes[kind]

    def run(cfg, prompt_of, neg, levels, make):
        """levels: [(level, param)]; make(pipe, b, base, level, param) -> PIL image."""
        name = f"{SET}-{cfg}_{model}"
        out, rows, t0, n = DATA / name, [], time.time(), 0
        out.mkdir(parents=True, exist_ok=True)
        pname = "cn_scale" if cfg.startswith("qr") else "amp"
        for b in bs:
            base = Image.open(DATA / b["base"]).convert("RGB")
            for L, param in levels:
                r = meta_row(name, b, L, param, pname)
                rows.append(r)
                if (out / r["file"]).exists():
                    continue
                models.NEGATIVE = neg   # generate() reads the module's NEGATIVE at call time
                make(b, base, L, param).save(out / r["file"])
                n += 1
        write_meta(rows, out)
        print(f"{name}: {len(rows)} images, {n} new [{time.time() - t0:.0f}s]", flush=True)

    def i2i(prompt_of, strength, letter_free_prompt=None):
        def make(b, base, L, amp):
            # d / dleak: level 0 uses the plain caption with b's settings (= b's level 0 image)
            prompt = letter_free_prompt(b) if (L == 0 and letter_free_prompt) else prompt_of(b)
            if L == 0 and letter_free_prompt:
                models.NEGATIVE = NEG_NO_TEXT
            return generate(pipe_for("img2img"), prompt, b["gen_seed"], image=overlay(base, b["letter"], amp),
                            strength=strength)
        return make

    def qr(end):
        def make(b, base, L, scale):
            return generate(pipe_for("controlnet"), b["caption"], b["gen_seed"], image=control_image(b["letter"]),
                            controlnet_conditioning_scale=scale, control_guidance_end=end)
        return make

    lv = list(enumerate(AMPS))
    cap = lambda b: b["caption"]  # noqa: E731
    letter_prompt = lambda b: f"{b['caption']}, faintly forming the letter {b['letter']}"  # noqa: E731
    for cfg in cfgs:
        if cfg.startswith("a"):
            run(cfg, cap, NEGATIVE, lv, i2i(cap, float(cfg[1:])))
        elif cfg == "b":
            run(cfg, cap, NEG_NO_TEXT, lv, i2i(cap, I2I))
        elif cfg == "c":
            run(cfg, cap, NEG_NO_TEXT, lv, i2i(lambda b: f"{b['caption']}, {SHADOW}", I2I))
        elif cfg == "d":
            run(cfg, letter_prompt, NEG_NO_TEXT, lv, i2i(letter_prompt, I2I, letter_free_prompt=cap))
        elif cfg == "dleak":
            run(cfg, letter_prompt, NEG_NO_TEXT, [(0, 0.0), (1, 0.0)], i2i(letter_prompt, I2I, letter_free_prompt=cap))
        elif cfg in ("qr", "qre"):
            run(cfg, cap, NEGATIVE, list(enumerate(QR_SCALES)), qr(1.0 if cfg == "qr" else QRE_END))


# ------------------------------------------------------------------ scores
def score(model, cfgs=None):
    """Per image: tex_gap, lp_signal, tm_margin (visibility.py, vs level 0), sem_gap and feat_gap (CLIP crops
    vs the caption), ideal-observer v, and the letter-free margins of level-0 images (the null)."""
    score_folders(folders(model, cfgs))


def score_folders(names):
    from multiprocessing import Pool

    import semantic
    from visibility import metrics
    caps = {b["scene"]: b["caption"] for b in bases()}
    semantic.SCENES = caps            # CLIP compares crops with the caption instead of the scene prompt
    clip = semantic.Clip()
    for name in names:
        if not (DATA / name / "meta.csv").exists():
            continue
        rows = read_meta(DATA / name)
        ref = {r["scene"]: r for r in rows if r["level"] == 0}
        sem = {s["file"]: s for s in semantic.score(clip, name)}
        with Pool(4) as pool:
            ideal = pool.map(_ideal, [(str(r["path"]), r["letter"], r["level"]) for r in rows])
        out = []
        for r, (v, null) in zip(rows, ideal):
            m = metrics(load_lum(r["path"]), load_lum(ref[r["scene"]]["path"]), r["letter"])
            s = sem[r["file"]]
            out.append(dict(file=r["file"], scene=r["scene"], letter=r["letter"], level=r["level"], amp=r["param"],
                            v=round(v, 4), tex_gap=round(m["tex_gap"], 4), lp_signal=round(m["lp_signal"], 4),
                            tm_margin=round(m["tm_margin"], 4), sem_gap=s["sem_gap"], feat_gap=s["feat_gap"],
                            null=" ".join(f"{x:.4f}" for x in null)))
        (QC_OUT / name).mkdir(parents=True, exist_ok=True)
        with open(QC_OUT / name / "scores.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(out)
        print(f"  scored {name}: {len(out)}", flush=True)


def _ideal(args):
    path, letter, level = args
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f1"))
    from ideal_observer import null_margins, visibility
    img = Image.open(path)
    v = visibility(img, letter, LETTER_FRAC)["v"]
    return v, (null_margins(img, LETTER_FRAC)[0] if level == 0 else [])


# ------------------------------------------------------------------ analysis
def load_all():
    return load_folders([n for m in ("paint", "sd15", "rv51", "sdxl") for n in folders(m)])


VLM = "qwen2vl2b"   # which eval_<tag>.csv the analysis reads (eval_7b.py writes qwen2vl7b)


def load_eval(name, tag=None):
    """Like qc_report.load_eval (same per-letter bias calibration on level-0 images), for any VLM tag."""
    f = QC_OUT / name / f"eval_{tag or VLM}.csv"
    if not f.exists():
        return None
    ev = list(csv.DictReader(open(f)))
    for e in ev:
        e["level"] = int(e["level"])
        lp = np.array([float(e[f"lp{L}"]) for L in e["options"]])
        e["lp4"] = dict(zip(e["options"], lp - np.logaddexp.reduce(lp)))
    for v in {e["view"] for e in ev}:
        sel = [e for e in ev if e["view"] == v]
        offers = {}
        for e in sel:
            if e["level"] == 0:
                for L, x in e["lp4"].items():
                    offers.setdefault(L, []).append(x)
        prior = {L: np.mean(x) for L, x in offers.items()}
        fallback = np.mean([x for xs in offers.values() for x in xs])
        for e in sel:
            cal = {L: x - prior.get(L, fallback) for L, x in e["lp4"].items()}
            e["correct"] = int(max(cal, key=cal.get) == e["letter"])
            e["correct_raw"] = int(max(e["lp4"], key=e["lp4"].get) == e["letter"])   # without calibration
    return ev


def load_folders(names):
    """Scores + VLM correctness per image, for the folders that have both; only scenes of bases()."""
    info = {b["scene"]: b for b in bases()}
    data = {}
    for name in names:
        f = QC_OUT / name / "scores.csv"
        ev = load_eval(name)
        if not f.exists() or ev is None:
            continue
        acc = {}
        for e in ev:
            acc.setdefault(e["file"], {})[e["view"]] = e["correct"]
        rows = [r for r in csv.DictReader(open(f)) if r["scene"] in info]
        for r in rows:
            r["level"], r["amp"] = int(r["level"]), float(r["amp"])
            for k in ("v", "tex_gap", "sem_gap", "feat_gap", "tm_margin"):
                r[k] = float(r[k])
            r["null"] = [float(x) for x in r["null"].split()]
            r["native"], r["px32"] = acc[r["file"]]["native"], acc[r["file"]]["32px"]
            r["group"] = info[r["scene"]]["group"]
        data[name] = rows
    return data


def analyze():
    data = load_all()
    if not data:
        raise SystemExit("nothing scored yet")
    # letter-free null per letter: margins of every level-0 image of every folder, for that letter's template
    nulls = {L: [] for L in LETTERS}
    for rows in data.values():
        for r in rows:
            if r["level"] == 0:
                for L, x in zip(LETTERS, r["null"]):
                    nulls[L].append(x)
    cut = {L: np.percentile(x, 99) + 0.02 for L, x in nulls.items()}
    lines, table = [], []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    bs = bases()
    gs = groups_of(bs)
    counts = ", ".join(f"{g} {sum(b['group'] == g for b in bs)}" for g in gs)
    say(f"{len(bs)} {SET} bases ({counts}); amps {AMPS[1:]}")
    say("survives = ideal v above the 99th pct of letter-free v for that letter + 0.02  "
        f"(cut {min(cut.values()):.3f}-{max(cut.values()):.3f})")
    say("Qwen accuracy is 4-way, calibrated on each folder's level 0; chance 0.25")
    say(f"\n{'folder':22s} {'n':>4s} {'surv':>5s} {'v':>6s} {'tex':>5s} {'sem':>5s} {'native':>6s} {'32px':>5s}"
        f" {'n_s':>4s} {'nat_s':>6s} {'32_s':>5s}")
    paint = {(r["scene"], r["level"]): r for r in data.get(f"{SET}-paint_sd15", [])}
    for name, rows in data.items():
        let = [r for r in rows if r["level"] > 0]
        for r in let:
            r["surv"] = r["v"] >= cut[r["letter"]]
        s = [r for r in let if r["surv"]]
        row = dict(folder=name, n=len(let), survive=np.mean([r["surv"] for r in let]),
                   v=np.median([r["v"] for r in let]), tex=np.median([r["tex_gap"] for r in let]),
                   sem=np.median([r["sem_gap"] for r in let]), native=np.mean([r["native"] for r in let]),
                   px32=np.mean([r["px32"] for r in let]), n_surv=len(s),
                   native_surv=np.mean([r["native"] for r in s]) if s else np.nan,
                   px32_surv=np.mean([r["px32"] for r in s]) if s else np.nan)
        table.append(row)
        say(f"{name:22s} {row['n']:4d} {row['survive']:5.2f} {row['v']:6.3f} {row['tex']:5.2f} {row['sem']:5.2f} "
            f"{row['native']:6.2f} {row['px32']:5.2f} {row['n_surv']:4d} {row['native_surv']:6.2f} "
            f"{row['px32_surv']:5.2f}")
    say("\ncolumns: surv = share of letter images whose letter survives; v, tex, sem = medians;"
        " native/32px = Qwen on all letter images; *_s = only on images whose letter survives")
    say("dleak level 1 has no overlay: the letter comes from the prompt alone; "
        f"qr/qre levels are ControlNet scales {QR_SCALES[1:]}, not overlay amplitudes")

    say("\nBy scene group, letter images whose letter survives (n, native, 32px):")
    for name, rows in data.items():
        if "dleak" in name:
            continue
        parts = []
        for g in gs:
            s = [r for r in rows if r["level"] > 0 and r["surv"] and r["group"] == g]
            parts.append(f"{g} {len(s):2d} {np.mean([r['native'] for r in s]) if s else np.nan:4.2f} "
                         f"{np.mean([r['px32'] for r in s]) if s else np.nan:4.2f}")
        say(f"   {name:22s} " + " | ".join(parts))
    if paint:
        say("\nPaired with paint (same base, letter, level; letter survives in both): native / 32px")
        for name, rows in data.items():
            if name == f"{SET}-paint_sd15" or "dleak" in name or "-qr" in name:   # qr does not use the photo
                continue
            pr = [(paint[(r["scene"], r["level"])], r) for r in rows if r["level"] > 0 and r["surv"]
                  and paint[(r["scene"], r["level"])]["v"] >= cut[r["letter"]]]
            if pr:
                say(f"   {name:22s} n={len(pr):3d}  paint {np.mean([p['native'] for p, _ in pr]):.2f} / "
                    f"{np.mean([p['px32'] for p, _ in pr]):.2f}   this {np.mean([q['native'] for _, q in pr]):.2f} / "
                    f"{np.mean([q['px32'] for _, q in pr]):.2f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    with open(OUT / "table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()} for t in table])
    sheets()


def sheets(levels=(2, 3)):
    for m in ("sd15", "rv51", "sdxl"):
        for L in levels:
            sheet(m, L)


def sheet(model, level=2, per_group=None, t=150):
    """Rows: a few bases per scene group; columns: paint and every folder of the model at one level."""
    from PIL import ImageDraw
    names = [f"{SET}-paint_sd15"] + [n for n in folders(model) if "dleak" not in n] + [f"{SET}-dleak_{model}"]
    names = [n for n in names if (DATA / n / "meta.csv").exists()]
    if len(names) < 2:
        return
    bs = bases()
    gs = groups_of(bs)
    per_group = per_group or (3 if len(gs) <= 4 else 2)
    pick = [b for g in gs for b in [b for b in bs if b["group"] == g][:per_group]]
    pad, top, lab = 4, 30, 150
    im = Image.new("RGB", (lab + len(names) * (t + pad), top + len(pick) * (t + pad)), "white")
    d = ImageDraw.Draw(im)
    for j, n in enumerate(names):
        d.text((lab + j * (t + pad) + 2, 4), n.replace(f"{SET}-", "").replace(f"_{model}", "").replace("_sd15", ""),
               fill="black")
    d.text((4, 4), f"{model}, level {level}: amp {AMPS[level]}\n(qr: scale {QR_SCALES[level]}; dleak: no overlay)",
           fill="black")
    for i, b in enumerate(pick):
        y = top + i * (t + pad)
        d.text((4, y + 4), f"{b['group']}\n{b['scene']}\nletter {b['letter']}", fill="black")
        for j, n in enumerate(names):
            L = 1 if "dleak" in n else level
            p = DATA / n / image_name(b["scene"], b["letter"], 0, L)
            if p.exists():
                im.paste(Image.open(p).convert("RGB").resize((t, t), Image.LANCZOS), (lab + j * (t + pad), y))
    OUT.mkdir(parents=True, exist_ok=True)
    im.save(OUT / f"sheet_{model}_L{level}.jpg", quality=85)


def evaluate(model, cfgs=None):
    """Qwen2-VL-2B on every generated folder of the model (runs eval_f2.py; works on Windows too)."""
    import subprocess
    names = [n for n in folders(model, cfgs) if (DATA / n / "meta.csv").exists()]
    if names:
        subprocess.run([sys.executable, str(Path(__file__).with_name("eval_f2.py")), *names], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "run", "gen", "eval", "score", "analyze", "sheet", "folders"])
    ap.add_argument("model", nargs="?", default="sd15", help="paint, sd15, rv51 or sdxl")
    ap.add_argument("--set", default="coco", choices=list(SEED0S), help="base set: coco (complex scenes, 40) or "
                                                                       "land (simple landscapes, 100)")
    ap.add_argument("--level", type=int, default=0, help="sheet: level to show (default: 2 and 3)")
    ap.add_argument("--cfg", default="", help="comma-separated configs, e.g. a0.4,a0.55 or b,c,d,dleak or qr,qre; "
                                              "default: all configs of the model")
    a = ap.parse_args()
    cfgs = [c for c in a.cfg.split(",") if c] or None
    use_set(a.set)
    if a.cmd == "select":
        select() if a.set == "coco" else select_land()
    elif a.cmd == "run":
        gen(a.model, cfgs)
        evaluate(a.model, cfgs)
        score(a.model, cfgs)
        sheets()
    elif a.cmd == "gen":
        gen(a.model, cfgs)
    elif a.cmd == "eval":
        evaluate(a.model, cfgs)
    elif a.cmd == "score":
        score(a.model, cfgs)
    elif a.cmd == "analyze":
        analyze()
    elif a.cmd == "sheet":
        sheets((a.level,) if a.level else (2, 3))
    else:
        print(" ".join(n for n in folders(a.model, cfgs) if (DATA / n / "meta.csv").exists()))


if __name__ == "__main__":
    main()
