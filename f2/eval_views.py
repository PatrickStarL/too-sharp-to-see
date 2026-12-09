"""Frequency views on four kinds of hidden letters: when does squinting help?

Claim under test: squinting (a coarse view) helps only when the letter is carried by low-frequency shading.
It does not help when the letter is built from structure (E8, GPT edits) or disguised as scene objects (E6).

Sets (letter images plus their letter-free level-0 images, used for calibration):
  painted     formal-paint_sd15, files in out/formal/strict_pairs.csv (forest), level 0: forest
  disguised   formal-i2i0.7_sd15, the matched files of the same pairs, level 0: forest
  qr          land2-qsc1024_sdxl (SDXL QR ControlNet), first 100 bases, levels 3-5, level 0 of the same bases
  structure   curated_gpt (E8): all L1, and the L0 twins (same edit without a letter)

Views (all 448 x 448, 256 visual tokens, as in eval_f2.py):
  native                  the image
  px96 px64 px48 px32 px24 px16
                          box-downsampled to N px, bilinear back to 448 (px32 is eval_f2's 32px view)
  hp                      high-pass: native minus the px32 view, so native = px32 + hp. Shown as
                          128 + g * residual, g set per image so the 99th percentile of |residual| maps to 100
                          (g between 1 and 8)
  gray gray32             grayscale native, grayscale px32 (does the disguise work through colour?)

Usage:
  python eval_views.py sheet                       CPU: example views -> out/views/view_examples.jpg
  python eval_views.py run --model 2b|3b|7b [--sanity] [--sets painted ...]
                                                   GPU -> out/views/<set>/eval_<tag>.csv, sanity_<tag>.txt
  python eval_views.py analyze                     CPU -> out/views/report.txt, summary.csv
  python eval_views.py fig                         CPU -> out/views/fig_{bars,band,scale}.png, fig_numbers.csv
  python eval_views.py observer                    CPU: pixel observer (4-way, label-free) on every view of the
                                                   painted, disguised and QR letters -> out/views/observer.csv.
                                                   It is the yardstick: how much letter information a view holds
  python eval_views.py freq                        CPU: low / high band energy of each letter vs its level-0 twin
                                                   -> out/views/freq.csv
Same prompt, options (common.options_for) and scoring as eval_f2.py; eval_f2.py and the other scripts
are not edited.
"""
import argparse
from pathlib import Path
import csv
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter  # noqa: F401  (ImageFilter kept for quick experiments)

from common import DATA, LETTERS, QC_OUT, SIZE, image_name, letter_mask, load_rgb, options_for, read_meta

NATIVE = 448
OUT = QC_OUT / "views"
PX = [96, 64, 48, 32, 24, 16]
VIEWS = ["native"] + [f"px{p}" for p in PX] + ["hp", "gray", "gray32"]
SETS = {"painted": "formal-paint_sd15", "disguised": "formal-i2i0.7_sd15",
        "qr": "land2-qsc1024_sdxl", "structure": "curated_gpt"}
MODELS = {"2b": ("Qwen/Qwen2-VL-2B-Instruct", "qwen2vl2b"),
          "3b": ("Qwen/Qwen2.5-VL-3B-Instruct", "qwen25vl3b"),
          "7b": ("Qwen/Qwen2-VL-7B-Instruct", "qwen2vl7b")}
QR_BASES, QR_LEVELS = 100, (3, 4, 5)


# ------------------------------------------------------------------ views
def coarse(img, px):
    return img.resize((px, px), Image.BOX).resize((NATIVE, NATIVE), Image.BILINEAR)


def make_view(img, name):
    base = img.resize((NATIVE, NATIVE), Image.LANCZOS)
    if name == "native":
        return base
    if name.startswith("px"):
        return coarse(base, int(name[2:]))
    if name == "hp":
        a = np.asarray(base, np.float32)
        r = a - np.asarray(coarse(base, 32), np.float32)
        g = float(np.clip(100.0 / (np.percentile(np.abs(r), 99) + 1e-6), 1.0, 8.0))
        return Image.fromarray(np.clip(128 + g * r, 0, 255).astype(np.uint8))
    if name == "gray":
        return base.convert("L").convert("RGB")
    if name == "gray32":
        return coarse(base.convert("L").convert("RGB"), 32)
    raise ValueError(name)


# ------------------------------------------------------------------ which images
def select():
    """{set: list of meta rows} with the letter images and the level-0 images used for calibration."""
    out = {}
    pairs = list(csv.DictReader(open(QC_OUT / "formal" / "strict_pairs.csv")))
    for key, col in [("painted", "paint_file"), ("disguised", "illusion_file")]:
        rows = read_meta(DATA / SETS[key])
        want = {p[col] for p in pairs}
        scenes = {p["scene"] for p in pairs}
        out[key] = [r for r in rows if r["file"] in want or (r["level"] == 0 and r["scene"] in scenes)]
    rows = read_meta(DATA / SETS["qr"])
    bases = sorted({r["scene"] for r in rows})[:QR_BASES]
    out["qr"] = [r for r in rows if r["scene"] in bases and r["level"] in (0,) + QR_LEVELS]
    out["structure"] = read_meta(DATA / SETS["structure"])
    return out


# ------------------------------------------------------------------ GPU
def load_model(size):
    import functools

    import eval_f2
    from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2VLForConditionalGeneration

    eval_f2.MODEL, eval_f2.TAG = MODELS[size]
    if size == "3b":
        eval_f2.Qwen2VLForConditionalGeneration = Qwen2_5_VLForConditionalGeneration
    if size == "7b":   # as eval_7b.py: load straight onto the GPU (the AWS box has 16 GB of RAM)
        _load = Qwen2VLForConditionalGeneration.from_pretrained.__func__
        Qwen2VLForConditionalGeneration.from_pretrained = classmethod(
            functools.partial(lambda load, cls, *a, **k: load(cls, *a, device_map="cuda", **k), _load))
    return eval_f2, eval_f2.Qwen()


def sanity(ef, model, tag):
    """Clean black letters on white (as eval_f2.sanity) in every view. hp must stay readable."""
    res = {v: [] for v in VIEWS}
    for frac, cx in [(0.7, 0.5), (0.5, 0.4), (0.35, 0.6)]:
        for L in LETTERS:
            m = letter_mask(L, SIZE, frac=frac, center=(cx, 0.5))
            img = Image.fromarray(((1 - m) * 255).astype(np.uint8)).convert("RGB")
            opts, _ = options_for(f"clean_{L}_{frac}", L)
            for v in VIEWS:
                lp, mass, _, _ = model.ask(make_view(img, v), opts)
                res[v].append((ef.pick(lp, opts) == L, mass))
    lines = [f"clean letters, {tag}, 30 per view"]
    for v in VIEWS:
        acc, mass = np.mean([a for a, _ in res[v]]), np.median([m for _, m in res[v]])
        lines.append(f"  {v:7s} acc {acc:.2f}  option mass median {mass:.2f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"sanity_{tag}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def run(size, sets, do_sanity):
    ef, model = load_model(size)
    tag = MODELS[size][1]
    if do_sanity:
        sanity(ef, model, tag)
    chosen = select()
    for key in sets:
        rows, out, t0 = chosen[key], [], time.time()
        for r in rows:
            opts, _ = options_for(image_name(r["scene"], r["letter"], r["seed"], r["level"]), r["letter"])
            img = load_rgb(r["path"])
            for v in VIEWS:
                lp, mass, mass10, n_tok = model.ask(make_view(img, v), opts)
                out.append(dict(set=key, file=r["file"], scene=r["scene"], letter=r["letter"], seed=r["seed"],
                                level=r["level"], view=v, options="".join(opts), pred=ef.pick(lp, opts),
                                n_tok=n_tok, mass=round(mass, 4), mass10=round(mass10, 4),
                                **{f"lp{L}": round(float(x), 4) for L, x in zip(LETTERS, lp)}))
        d = OUT / key
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"eval_{tag}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(out)
        ms = np.array([o["mass"] for o in out])
        print(f"{key} ({SETS[key]}): {len(rows)} images x {len(VIEWS)} views in {time.time() - t0:.0f}s, "
              f"option mass median {np.median(ms):.2f} min {ms.min():.2f} -> {d / f'eval_{tag}.csv'}", flush=True)


# ------------------------------------------------------------------ CPU: example sheet
def sheet(t=150):
    chosen = select()
    picks = []
    for key in SETS:
        letters = [r for r in chosen[key] if r["level"] > 0]
        picks += [(key, letters[i]) for i in np.linspace(0, len(letters) - 1, 2).astype(int)]
    lab = 18
    im = Image.new("RGB", (110 + len(VIEWS) * (t + 4), lab + len(picks) * (t + 4)), "white")
    d = ImageDraw.Draw(im)
    for j, v in enumerate(VIEWS):
        d.text((110 + j * (t + 4) + 4, 3), v, fill="black")
    for i, (key, r) in enumerate(picks):
        y = lab + i * (t + 4)
        d.text((4, y + t // 2 - 6), f"{key}\n{r['letter']} {r['file'][:12]}", fill="black")
        img = load_rgb(r["path"])
        for j, v in enumerate(VIEWS):
            im.paste(make_view(img, v).resize((t, t), Image.LANCZOS), (110 + j * (t + 4), y))
    OUT.mkdir(parents=True, exist_ok=True)
    im.save(OUT / "view_examples.jpg", quality=88)
    print(OUT / "view_examples.jpg", {k: len(v) for k, v in chosen.items()})


# ------------------------------------------------------------------ CPU: analysis
def wilson(k, n, z=1.96):
    p, dd = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / dd, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / dd
    return c - h, c + h


def scored(path):
    """{(file, view): 1/0} calibrated as curated.load: per view, subtract each letter's mean option log-prob
    (renormalised over the 4 options) on the level-0 images of the set; letter images only."""
    ev = list(csv.DictReader(open(path)))
    for e in ev:
        lp = np.array([float(e[f"lp{L}"]) for L in e["options"]])
        e["lp4"] = dict(zip(e["options"], lp - np.logaddexp.reduce(lp)))
    prior = {}
    for v in VIEWS:
        offers = {}
        for e in ev:
            if e["view"] == v and int(e["level"]) == 0:
                for L, x in e["lp4"].items():
                    offers.setdefault(L, []).append(x)
        fb = np.mean([x for xs in offers.values() for x in xs]) if offers else 0.0
        prior[v] = {L: np.mean(offers.get(L, [fb])) for L in LETTERS}
    res = {}
    for e in ev:
        if int(e["level"]) == 0:
            continue
        c = {L: x - prior[e["view"]][L] for L, x in e["lp4"].items()}
        res[(e["file"], e["view"])] = int(max(c, key=c.get) == e["letter"])
    return res


def analyze():
    from scipy.stats import binomtest
    lines, table = [], []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say("Calibrated 4-way accuracy (chance 0.25), letter images only. [Wilson 95%]. "
        "Paired test vs native: McNemar exact.")
    for size, (_, tag) in MODELS.items():
        for key in SETS:
            f = OUT / key / f"eval_{tag}.csv"
            if not f.exists():
                continue
            res = scored(f)
            files = sorted({k[0] for k in res})
            say(f"\n{tag}  {key} ({SETS[key]}), n = {len(files)}")
            nat = np.array([res[(x, 'native')] for x in files])
            for v in VIEWS:
                a = np.array([res[(x, v)] for x in files])
                lo, hi = wilson(a.sum(), len(a))
                n10, n01 = int(((nat == 1) & (a == 0)).sum()), int(((nat == 0) & (a == 1)).sum())
                p = binomtest(n01, n10 + n01).pvalue if v != "native" and n10 + n01 else 1.0
                say(f"  {v:7s} {a.mean():.2f} [{lo:.2f}, {hi:.2f}]" + (
                    f"   vs native {a.mean() - nat.mean():+.2f}  p = {p:.2g}" if v != "native" else ""))
                table.append(dict(model=tag, set=key, view=v, n=len(a), acc=round(a.mean(), 4),
                                  lo=round(lo, 4), hi=round(hi, 4)))
    obs = observer_acc()
    if obs:
        say("\npixel observer (4-way, same options, label-free blur choice): accuracy by view")
        for key in OBS_SETS:
            say(f"  {key:10s} " + "  ".join(f"{v} {obs[(key, v)][0] / obs[(key, v)][1]:.2f}"
                                            for v in VIEWS if (key, v) in obs))
            table += [dict(model="pixel observer", set=key, view=v, n=obs[(key, v)][1],
                           acc=round(obs[(key, v)][0] / obs[(key, v)][1], 4), lo="", hi="")
                      for v in VIEWS if (key, v) in obs]
    if not table:
        raise SystemExit("no results in out/views/ yet")
    with open(OUT / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    print(OUT / "report.txt", OUT / "summary.csv")


# ------------------------------------------------------------------ CPU: pixel observer as a yardstick
OBS_VIEWS = ["native", "px96", "px64", "px48", "px32", "px24", "px16", "hp"]   # gray = native, gray32 = px32
OBS_SETS = ["painted", "disguised", "qr"]   # E8 has no letter template (shape, place and size vary)


def observer():
    """The template observer of f1/ideal_observer.py (knows where the letter sits and what the 10 letters
    look like; blurs the image itself at several levels), made 4-way with the model's options and label-free:
    at each blur level it scores the 4 options, keeps the level where its best option leads the runner-up by
    the most, and answers that option. Run on every view the models get. It shows how much letter
    information each view still holds. -> out/views/observer.csv"""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "f1"))
    import ideal_observer as io_

    rows, sel, t0 = [], select(), time.time()
    for key in OBS_SETS:
        for r in sel[key]:
            if r["level"] == 0:
                continue
            opts, _ = options_for(image_name(r["scene"], r["letter"], r["seed"], r["level"]), r["letter"])
            idx = [LETTERS.index(o) for o in opts]
            img = load_rgb(r["path"])
            for v in OBS_VIEWS:
                lp, _ = io_.scores(io_.gray(make_view(img, v)), 0.7)   # (blur levels, 10) |corr|
                sub = lp[:, idx]
                srt = np.sort(sub, 1)
                i = int(np.argmax(srt[:, -1] - srt[:, -2]))
                pred = opts[int(np.argmax(sub[i]))]
                rows.append(dict(set=key, file=r["file"], letter=r["letter"], view=v, pred=pred,
                                 correct=int(pred == r["letter"]), sigma=io_.SIGMAS[i]))
        print(f"  {key} done, {time.time() - t0:.0f}s", flush=True)
    for v, src in [("gray", "native"), ("gray32", "px32")]:   # the observer works on grayscale anyway
        rows += [dict(x, view=v) for x in rows if x["view"] == src]
    with open(OUT / "observer.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for key in OBS_SETS:
        print(f"{key:10s} " + "  ".join(
            f"{v} {np.mean([x['correct'] for x in rows if x['set'] == key and x['view'] == v]):.2f}"
            for v in OBS_VIEWS))
    print(OUT / "observer.csv")


def observer_acc():
    """{(set, view): (k, n)} from out/views/observer.csv, or {} if it is not there."""
    f = OUT / "observer.csv"
    if not f.exists():
        return {}
    acc = {}
    for x in csv.DictReader(open(f)):
        k, n = acc.get((x["set"], x["view"]), (0, 0))
        acc[(x["set"], x["view"])] = (k + int(x["correct"]), n + 1)
    return acc


# ------------------------------------------------------------------ CPU: where the letter's energy sits
def freq():
    """Per letter image: energy of (letter image - its level-0 twin), split by the px32 view into a low band
    (what the 32 px view keeps) and a high band (the rest), on 448 px grayscale in [0, 1].
    -> out/views/freq.csv (set, file, letter, lf, hf, lf_share)."""
    def lum(path):
        return np.asarray(load_rgb(path).resize((NATIVE, NATIVE), Image.LANCZOS).convert("L"), np.float32) / 255

    def low(a):
        return np.asarray(coarse(Image.fromarray((a * 255).astype(np.uint8)).convert("RGB"), 32).convert("L"),
                          np.float32) / 255

    rows = []
    for key, sel in select().items():
        twin = {(r["scene"], r["letter"], r["seed"]): r["path"] for r in sel if r["level"] == 0}
        if key == "structure":   # E8: the L0 twin has the same scene id
            twin = {r["scene"]: r["path"] for r in sel if r["level"] == 0}
        for r in sel:
            if r["level"] == 0:
                continue
            t = twin.get(r["scene"] if key == "structure" else (r["scene"], r["letter"], r["seed"]))
            if t is None:
                continue
            a, b = lum(t), lum(r["path"])
            d, dl = b - a, low(b) - low(a)
            lf, tot = float((dl ** 2).mean()), float((d ** 2).mean())
            hf = float(((d - dl) ** 2).mean())
            rows.append(dict(set=key, file=r["file"], letter=r["letter"], lf=round(lf, 6), hf=round(hf, 6),
                             lf_share=round(lf / tot, 4)))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "freq.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for key in SETS:
        s = np.array([x["lf_share"] for x in rows if x["set"] == key])
        print(f"{key:10s} n={len(s):3d}  low-band share of the letter change: median {np.median(s):.2f} "
              f"[p10 {np.percentile(s, 10):.2f}, p90 {np.percentile(s, 90):.2f}]")
    print(OUT / "freq.csv")


# ------------------------------------------------------------------ CPU: figures
ORDER = ["painted", "qr", "disguised", "structure"]
LABEL = {"painted": "painted\n(overlay)", "qr": "QR\nControlNet", "disguised": "disguised\n(E6)",
         "structure": "structure\n(E8, GPT)"}
SHORT = {"painted": "painted", "qr": "QR", "disguised": "disguised", "structure": "structure (E8)"}
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
VIEW_COL = {"native": "#257de0", "px32": "#f47230", "hp": "#00b894"}          # reference slots 1-3
SET_COL = {"painted": "#ee7fac", "qr": "#008a17", "disguised": "#6a4ce2", "structure": "#ec4647"}  # slots 5-8
SET_MARK = {"painted": "o", "qr": "s", "disguised": "^", "structure": "D"}
SCALE = ["native", "px96", "px64", "px48", "px32", "px24", "px16"]


def collect():
    """{(tag, set, view): (k, n)} from the eval files that exist."""
    acc = {}
    for _, tag in MODELS.values():
        for key in SETS:
            f = OUT / key / f"eval_{tag}.csv"
            if f.exists():
                res = scored(f)
                for v in VIEWS:
                    a = [x for (fn, vv), x in res.items() if vv == v]
                    acc[(tag, key, v)] = (sum(a), len(a))
    return acc


def fig():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    acc, obs = collect(), observer_acc()
    obs_what = ("pixel observer on the same view and the same 4 options (a template matcher that blurs the image "
                "itself; chance on letter-free images). It reads the letter in every view, so no view adds letter "
                "information. E8 has none (no letter template). Dotted line: chance.")
    note = {"tick": "Black tick: " + obs_what, "line": "Grey dashed line: " + obs_what}
    tags = [(t, s.upper()) for s, (_, t) in MODELS.items() if any(k[0] == t for k in acc)]
    if not tags:
        raise SystemExit("no results in out/views/ yet")
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})
    rows = []

    def bars(name, views, names, title):
        fig_, axs = plt.subplots(1, len(tags), figsize=(4.6 * len(tags), 4.2), sharey=True, squeeze=False)
        w = 0.8 / len(views)
        for ax, (tag, short) in zip(axs[0], tags):
            for i, key in enumerate(ORDER):
                for j, v in enumerate(views):
                    if (tag, key, v) not in acc:
                        continue
                    k, n = acc[(tag, key, v)]
                    p, (lo, hi) = k / n, wilson(k, n)
                    x = i + (j - (len(views) - 1) / 2) * w
                    ax.bar(x, p, w * 0.92, color=VIEW_COL[v], zorder=2)
                    ax.plot([x, x], [lo, hi], color=INK, lw=1, zorder=3)
                    rows.append(dict(figure=name, model=tag, set=key, view=v, k=k, n=n, acc=round(p, 4),
                                     lo=round(lo, 4), hi=round(hi, 4)))
                    if (key, v) in obs:
                        ko, no = obs[(key, v)]
                        ax.plot([x - w * 0.46, x + w * 0.46], [ko / no] * 2, color=INK, lw=2.4,
                                solid_capstyle="butt", zorder=4)
                        if tag == tags[0][0]:
                            rows.append(dict(figure=name, model="pixel observer", set=key, view=v, k=ko, n=no,
                                             acc=round(ko / no, 4)))
                if len(views) == 2 and all((tag, key, v) in acc for v in views):
                    d = acc[(tag, key, views[1])][0] / acc[(tag, key, views[1])][1] - \
                        acc[(tag, key, views[0])][0] / acc[(tag, key, views[0])][1]
                    ax.text(i, 1.035, f"{d:+.2f}", ha="center", va="bottom", color=INK, fontsize=10)
            ax.axhline(0.25, color=MUTED, ls=":", lw=1.2, zorder=1)
            ax.set_xticks(range(len(ORDER)), [LABEL[k] for k in ORDER], fontsize=9.5)
            ax.set_ylim(0, 1.12)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
            ax.set_title(f"Qwen {short}", color=INK, fontsize=12)
        axs[0][0].set_ylabel("calibrated accuracy (chance 0.25)")
        hs = [plt.Rectangle((0, 0), 1, 1, color=VIEW_COL[v]) for v in views]
        if obs:
            hs.append(Line2D([], [], color=INK, lw=2.4))
            names = names + ["pixel observer"]
        fig_.legend(hs, names, loc="upper center", ncol=len(hs), frameon=False,
                    bbox_to_anchor=(0.5, 1.0 if not title else 0.93))
        if title:
            fig_.suptitle(title, color=INK, fontsize=13, y=1.0)
        if obs:
            fig_.text(0.01, 0.005, note["tick"], color=MUTED, fontsize=8.5, ha="left", va="bottom")
        fig_.tight_layout(rect=(0, 0.04 if obs else 0, 1, 0.9))
        fig_.savefig(OUT / f"fig_{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig_)

    bars("bars", ["native", "px32"], ["native view", "32 px view (squint)"],
         "Squinting helps letters carried by shading, only partly rescues disguised letters, "
         "and does nothing for letters built from structure")
    bars("band", ["native", "px32", "hp"], ["native", "low-pass only (32 px view)", "high-pass only"],
         "At native size the models do about as well as on the high-pass image alone")

    fig_, axs = plt.subplots(1, len(tags), figsize=(4.6 * len(tags), 4.2), sharey=True, squeeze=False)
    xt = ["native", "96", "64", "48", "32", "24", "16"]
    for ax, (tag, short) in zip(axs[0], tags):
        for key in ORDER:
            ys = [acc[(tag, key, v)][0] / acc[(tag, key, v)][1] if (tag, key, v) in acc else np.nan
                  for v in SCALE]
            ax.plot(range(len(SCALE)), ys, color=SET_COL[key], marker=SET_MARK[key], ms=7, lw=2,
                    mec="white", mew=1.2, zorder=3, label=SHORT[key])
            for v, y in zip(SCALE, ys):
                rows.append(dict(figure="scale", model=tag, set=key, view=v, acc=round(float(y), 4)))
        yo = {key: [obs[(key, v)][0] / obs[(key, v)][1] for v in SCALE]
              for key in OBS_SETS if all((key, v) in obs for v in SCALE)}
        if yo:   # one grey line when the observer is the same for every set (it is 1.00 throughout)
            same = np.ptp(np.array(list(yo.values())), axis=0).max() < 0.02
            for key, ys in (list(yo.items())[:1] if same else yo.items()):
                ax.plot(range(len(SCALE)), ys, color=MUTED if same else SET_COL[key], ls="--", lw=1.3, zorder=2)
            if same:
                ax.text(len(SCALE) - 1, yo[next(iter(yo))][-1] + 0.02, "pixel observer", color=MUTED, fontsize=9,
                        ha="right", va="bottom")
            if tag == tags[0][0]:
                rows += [dict(figure="scale", model="pixel observer", set=key, view=v, acc=round(y, 4))
                         for key, ys in yo.items() for v, y in zip(SCALE, ys)]
        ax.axhline(0.25, color=MUTED, ls=":", lw=1.2, zorder=1)
        ax.set_xticks(range(len(SCALE)), xt)
        ax.set_xlabel("view size (px, shown back at 448)")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.set_title(f"Qwen {short}", color=INK, fontsize=12)
    axs[0][0].set_ylabel("calibrated accuracy (chance 0.25)")
    h, lab = axs[0][0].get_legend_handles_labels()
    if obs:
        h.append(Line2D([], [], color=MUTED, ls="--", lw=1.3))
        lab.append("pixel observer (painted, QR, disguised)")
        fig_.text(0.01, 0.005, note["line"], color=MUTED, fontsize=8.5, ha="left", va="bottom")
    fig_.legend(h, lab, loc="upper center", ncol=len(h), frameon=False, bbox_to_anchor=(0.5, 0.93))
    fig_.suptitle("The best viewing size depends on how the letter is carried", color=INK, fontsize=13, y=1.0)
    fig_.tight_layout(rect=(0, 0.04 if obs else 0, 1, 0.9))
    fig_.savefig(OUT / "fig_scale.png", dpi=200, bbox_inches="tight")
    plt.close(fig_)
    with open(OUT / "fig_numbers.csv", "w", newline="") as fh:
        keys = ["figure", "model", "set", "view", "k", "n", "acc", "lo", "hi"]
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(OUT / "fig_bars.png", OUT / "fig_band.png", OUT / "fig_scale.png", OUT / "fig_numbers.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["sheet", "run", "analyze", "fig", "freq", "observer"])
    ap.add_argument("--model", choices=list(MODELS), default="2b")
    ap.add_argument("--sets", nargs="*", default=list(SETS), choices=list(SETS))
    ap.add_argument("--sanity", action="store_true")
    a = ap.parse_args()
    {"sheet": sheet, "analyze": analyze, "fig": fig, "freq": freq, "observer": observer}.get(a.cmd, lambda: run(a.model, a.sets, a.sanity))()


if __name__ == "__main__":
    main()
