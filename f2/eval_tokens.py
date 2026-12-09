"""E3: token count x image detail on the graded set (the F1 2x2 of f1/run_2x2.py, on F2 images).

Qwen2-VL and Qwen2.5-VL use 28 px per visual token: a 448 px input gives 256 tokens, a 112 px input 16.
Every view starts from the 448 px image. "Content" is how far it is box-downsampled before it is shown:
  view          content    input   tokens
  native        448 px     448     256     full detail (the existing native view)
  112px         112 px     448     256     detail finer than 1/112 of the image removed, then upsampled
  32px          32 px      448     256     the existing 32 px view
  112px_16tok   112 px     112      16     same content as 112px, but 16 tokens
  32px_16tok    32 px      112      16     same content as 32px, but 16 tokens
The 2x2: tokens {256, 16} x content {112 px, 32 px}. At 16 tokens 112 px is the most detail the input can
hold, so "detail kept" means "everything a 112 px image can show". Native is the reference.
  token effect at fixed content    112px vs 112px_16tok, 32px vs 32px_16tok   (same images, McNemar)
  detail effect at fixed tokens    112px vs 32px, 112px_16tok vs 32px_16tok

Same prompt, options and scoring as eval_f2.py (which is not edited); the processor's lower pixel bound is
lowered to 112 x 112 so a 112 px input is not upscaled. Outputs eval_<model>_e2.csv next to the usual eval
files, and the clean-letter check sanity_<model>_e2.txt (all 5 views; the 16-token views must pass too).

Usage (from f2/):
  python eval_tokens.py --model 2b --sanity land2-qsc1024_sdxl     # GPU
  python eval_tokens.py --model 3b --sanity land2-qsc1024_sdxl
  python eval_tokens.py --model 7b --sanity land2-qsc1024_sdxl     # 16 GB of weights, loaded straight to the GPU
  python eval_tokens.py analyze land2-qsc1024_sdxl                 # CPU: out/e2/report_<name>.txt
  python eval_tokens.py examples land2-qsc1024_sdxl                # CPU: out/e2/views_<name>.jpg
"""
import argparse
import sys

import numpy as np
from PIL import Image

NATIVE, SMALL = 448, 112
VIEWS = {"native": (None, NATIVE), "112px": (112, NATIVE), "32px": (32, NATIVE),
         "112px_16tok": (112, SMALL), "32px_16tok": (32, SMALL)}
TOKENS = {NATIVE: 256, SMALL: 16}
MODELS = {"2b": ("Qwen/Qwen2-VL-2B-Instruct", "qwen2vl2b"),
          "3b": ("Qwen/Qwen2.5-VL-3B-Instruct", "qwen25vl3b"),
          "7b": ("Qwen/Qwen2-VL-7B-Instruct", "qwen2vl7b")}
LEVELS_2X2 = (3, 4, 5)   # pooled for the 2x2 table: the levels where native and 32px differ most


def view(img, spec):
    content, size = spec
    x = img.resize((NATIVE, NATIVE), Image.LANCZOS)
    if content is not None:
        x = x.resize((content, content), Image.BOX)
    return x if x.size == (size, size) else x.resize((size, size), Image.BILINEAR)


def run(model_key, rest):
    """Patch eval_f2 (model, tag, views, processor bounds) and run its main loop on the given argv."""
    import eval_f2
    from transformers import AutoProcessor

    eval_f2.MODEL, base = MODELS[model_key]
    eval_f2.TAG = base + "_e2"
    if model_key == "3b":
        from transformers import Qwen2_5_VLForConditionalGeneration
        eval_f2.Qwen2VLForConditionalGeneration = Qwen2_5_VLForConditionalGeneration
    if model_key == "7b":   # as eval_7b.py: load the 16 GB of weights straight onto the GPU (the AWS box has 16 GB RAM)
        import functools
        Q = eval_f2.Qwen2VLForConditionalGeneration
        load = Q.from_pretrained.__func__
        Q.from_pretrained = classmethod(functools.partial(lambda f, cls, *a, **k: f(cls, *a, device_map="cuda", **k), load))

    class Proc:   # eval_f2.Qwen pins min_pixels to 448 x 448, which would upscale a 112 px input
        @staticmethod
        def from_pretrained(name, **kw):
            kw["min_pixels"] = SMALL * SMALL
            return AutoProcessor.from_pretrained(name, **kw)

    eval_f2.AutoProcessor = Proc
    eval_f2.VIEWS, eval_f2.view = VIEWS, view
    sys.argv = ["eval_f2.py"] + rest
    eval_f2.main()


def analyze(name):
    import coco_screen as cs
    from common import QC_OUT

    out = QC_OUT / "e2"
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    for key, (_, base) in MODELS.items():
        tag = base + "_e2"
        ev = cs.load_eval(name, tag)
        if not ev:
            continue
        bad = [e for e in ev if int(e["n_tok"]) != TOKENS[VIEWS[e["view"]][1]]]
        say(f"{name}: {tag}, 4-way (chance 0.25); calibrated = per-view letter preference on level 0 removed. "
            f"Token check: {'OK' if not bad else f'{len(bad)} rows with the wrong token count'}")
        for metric, label in (("correct", "calibrated"), ("correct_raw", "raw, no calibration")):
            report_2x2(ev, metric, label, say)
        say()
    if not lines:
        raise SystemExit(f"no *_e2 evaluation for {name} yet")
    rep = out / f"report_{name}.txt"
    rep.write_text("\n".join(lines) + "\n")
    print(rep)


N_BOOT = 2000


def report_2x2(ev, metric, label, say):
    """Accuracy by level and view, the pooled 2x2 and its paired differences, for one scoring (`metric`).
    Levels 3-5 reuse the same 200 scenes, so each paired difference also gets a 95% interval from resampling
    scenes (all levels of a scene stay together), and a GEE logistic model clustered by scene tests the
    content and token effects and their interaction with robust standard errors."""
    import statsmodels.api as sm
    from qs_scale import wilson
    from scipy.stats import binomtest

    acc, scene_of = {}, {}
    for e in ev:
        acc.setdefault((e["level"], e["view"]), {})[e["file"]] = e[metric]
        scene_of[e["file"]] = e["scene"]
    levels = sorted({L for L, _ in acc})
    say(f"[{label}]")
    say(f"{'level':>5s} " + " ".join(f"{v:>12s}" for v in VIEWS))
    for L in levels:
        say(f"{L:5d} " + " ".join(f"{np.mean(list(acc[(L, v)].values())):12.2f}" for v in VIEWS))

    pool = {v: {} for v in VIEWS}
    for L in LEVELS_2X2:
        for v in VIEWS:
            pool[v].update(acc.get((L, v), {}))
    files = sorted(pool["native"])
    n = len(files)
    scenes = sorted({scene_of[f] for f in files})
    sidx = {s: i for i, s in enumerate(scenes)}
    fscene = np.array([sidx[scene_of[f]] for f in files])
    members = [np.where(fscene == i)[0] for i in range(len(scenes))]
    rng = np.random.default_rng(0)
    boots = [np.concatenate([members[i] for i in rng.integers(0, len(scenes), len(scenes))]) for _ in range(N_BOOT)]
    vec = {v: np.array([pool[v][f] for f in files], float) for v in VIEWS}

    def cell(v):
        a = vec[v]
        lo, hi = wilson(a.sum(), len(a))
        return f"{a.mean():.2f} [{lo:.2f},{hi:.2f}]"

    say(f"\n2x2, levels {'+'.join(map(str, LEVELS_2X2))} pooled (n = {n} per cell from {len(scenes)} scenes; "
        f"native {cell('native')}):")
    say(f"{'':14s}{'content 112 px':>20s}{'content 32 px':>20s}")
    say(f"{'256 tokens':14s}{cell('112px'):>20s}{cell('32px'):>20s}")
    say(f"{'16 tokens':14s}{cell('112px_16tok'):>20s}{cell('32px_16tok'):>20s}")

    def paired(a, b, text):
        x, y = vec[a], vec[b]
        n10, n01 = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
        p = binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0
        d = np.array([y[i].mean() - x[i].mean() for i in boots])
        lo, hi = np.percentile(d, [2.5, 97.5])
        say(f"  {text:34s} {b} - {a} = {y.mean() - x.mean():+.2f}  scene-bootstrap 95% CI [{lo:+.2f}, {hi:+.2f}]"
            f"   (McNemar, images as independent: only {b} right {n01}, only {a} right {n10}, p = {p:.2g})")

    say("paired differences (same images):")
    paired("112px", "112px_16tok", "fewer tokens, content 112 px:")
    paired("32px", "32px_16tok", "fewer tokens, content 32 px:")
    paired("112px", "32px", "less detail, 256 tokens:")
    paired("112px_16tok", "32px_16tok", "less detail, 16 tokens:")
    paired("native", "112px", "native -> 112 px content, 256 tok:")

    # GEE on the four 2x2 cells: correct ~ less_detail * fewer_tokens + level, exchangeable within scene
    rows = [(vec[v][k], int(v.startswith("32px")), int(v.endswith("16tok")), int(files[k].rsplit("_L", 1)[1][0]),
             fscene[k]) for v in ("112px", "32px", "112px_16tok", "32px_16tok") for k in range(n)]
    y = np.array([r[0] for r in rows])
    det, tok = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    lev = np.array([r[3] for r in rows])
    X = np.column_stack([np.ones(len(y)), det, tok, det * tok] + [(lev == L).astype(float) for L in LEVELS_2X2[1:]])
    m = sm.GEE(y, X, groups=np.array([r[4] for r in rows]), family=sm.families.Binomial(),
               cov_struct=sm.cov_struct.Exchangeable()).fit()
    names = ["less detail, at 256 tokens", "fewer tokens, at 112 px content", "interaction"]
    say("GEE logistic, clustered by scene (log-odds, robust SE; level as a covariate):")
    for j, nm in enumerate(names, start=1):
        lo, hi = m.conf_int()[j]
        say(f"  {nm:36s} {m.params[j]:+.2f} [{lo:+.2f}, {hi:+.2f}]  p = {m.pvalues[j]:.2g}")
    say()


def examples(name, n=4, t=180):
    """A few images of the set (level 4) in all 5 views, each shown at the same display size."""
    from PIL import ImageDraw

    from common import DATA, QC_OUT, read_meta
    rows = [r for r in read_meta(DATA / name) if int(r["level"]) == 4][:n]
    im = Image.new("RGB", (len(VIEWS) * (t + 4), 22 + len(rows) * (t + 4)), "white")
    d = ImageDraw.Draw(im)
    for j, (v, spec) in enumerate(VIEWS.items()):
        d.text((j * (t + 4) + 3, 5), f"{v} ({TOKENS[spec[1]]} tok)", fill="black")
    for i, r in enumerate(rows):
        x = Image.open(r["path"]).convert("RGB")
        for j, spec in enumerate(VIEWS.values()):
            y = view(x, spec)   # shrink 448 px views smoothly; enlarge 112 px views as blocks, as the model gets them
            im.paste(y.resize((t, t), Image.LANCZOS if y.width > t else Image.NEAREST), (j * (t + 4), 22 + i * (t + 4)))
    out = QC_OUT / "e2"
    out.mkdir(parents=True, exist_ok=True)
    im.save(out / f"views_{name}.jpg", quality=88)
    print(out / f"views_{name}.jpg")


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("analyze", "examples"):
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("name")
        a = ap.parse_args()
        (analyze if a.cmd == "analyze" else examples)(a.name)
        return
    ap = argparse.ArgumentParser(description="evaluate; other arguments go to eval_f2.py (method names, --sanity)")
    ap.add_argument("--model", choices=list(MODELS), default="2b")
    a, rest = ap.parse_known_args()
    run(a.model, rest)


if __name__ == "__main__":
    main()
