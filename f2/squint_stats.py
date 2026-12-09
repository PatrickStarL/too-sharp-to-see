"""CPU analyses for the presentation, from existing evaluations (no GPU).

  threshold  RQ1: per model and view, fit accuracy vs control strength on the graded set (levels 1-6) with a
             4-way guess floor, p = 0.25 + 0.75 / (1 + exp(-(a + b x))); threshold = strength where p = 0.625.
             95% intervals by resampling the 200 scenes (all 6 levels of a scene stay together).
  detail     Within a level, are images with more fine detail harder? Detail D = RMS (0-255 gray) of what the
             32 px view removes (448 px image minus its 32 px view). Logistic regression per model and view on
             levels 2-6: correct ~ level + z(D) + z(v), v = ideal-observer signal; standard errors clustered
             by scene. Also accuracy by D tertile within each level.
  samebg     Formal painted set: the background is the same at every level (only the dark letter changes), so
             a native vs 32 px gap there cannot come from the scene getting simpler.

  raw        The thresholds, the same-background table and the E6 strict pairs again WITHOUT the level-0
             calibration (raw argmax over the four options), next to the calibrated pairs.

Usage (from f2/):  python squint_stats.py [threshold] [detail] [samebg] [raw]   (no argument: all four)
                   -> out/stats/report_<command>.txt, one file per command
Reads data/f2/<set>/ images only for `detail` and `samebg` (D per image is cached in out/stats/detail_<set>.csv).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import csv
import sys

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.special import expit

import coco_screen as cs
from common import DATA, QC_OUT

MAIN, PAINT = "land2-qsc1024_sdxl", "formal-paint_sd15"
SCALES = [None, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25]          # graded set: control strength per level
MODELS = [("qwen2vl2b", "2B"), ("qwen25vl3b", "3B"), ("qwen2vl7b", "7B"),
          ("qwen25vl3b_glob", "3B whole")]   # 3B with whole-image attention in all layers (eval_global.py)
VIEWS5 = ["native", "112px", "32px", "112px_16tok", "32px_16tok"]
GUESS, CRIT = 0.25, 0.625
OUT = QC_OUT / "stats"
LINES = []
METRIC = "correct"            # "correct_raw" in `raw`: the same analyses without the level-0 calibration


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def evals(name, tag):
    """Calibrated rows; for the graded set prefer the 5-view file (its native and 32 px rows equal the 2-view file)."""
    for t in (tag + "_e2", tag):
        if (QC_OUT / name / f"eval_{t}.csv").exists():
            return cs.load_eval(name, t)
    return None


# ------------------------------------------------------------------ 1. thresholds
def fit(x, y):
    def nll(t):
        p = np.clip(GUESS + (1 - GUESS) * expit(t[0] + t[1] * x), 1e-6, 1 - 1e-6)
        return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    a, b = minimize(nll, [-8.0, 4.0], method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-7, maxiter=4000)).x
    return -a / b if b > 0 else np.inf


def threshold(n_boot=500):
    say("== 1. Thresholds on the graded set (control strength where accuracy = 0.625; levels 1-6 = 1.0 ... 2.25)")
    say("   level = 1 + (strength - 1) / 0.25; '>' = beyond the strongest level. 95% CI: 200 scenes resampled.")
    rng = np.random.default_rng(0)
    rows_out = []
    for tag, short in MODELS:
        ev = evals(MAIN, tag)
        if not ev:
            continue
        views = [v for v in VIEWS5 if any(e["view"] == v for e in ev)]
        scenes = sorted({e["scene"] for e in ev})
        idx = {s: i for i, s in enumerate(scenes)}
        data = {v: [[] for _ in scenes] for v in views}           # per scene: (x, y) pairs
        for e in ev:
            if e["level"] > 0:
                data[e["view"]][idx[e["scene"]]].append((SCALES[e["level"]], e[METRIC]))

        def thr(view, pick):
            xy = np.array([p for i in pick for p in data[view][i]], float)
            return fit(xy[:, 0], xy[:, 1])

        full = {v: thr(v, range(len(scenes))) for v in views}
        boots = {v: [] for v in views}
        for _ in range(n_boot):
            pick = rng.integers(0, len(scenes), len(scenes))
            for v in views:
                boots[v].append(thr(v, pick))
        lv = lambda s: 1 + (s - 1.0) / 0.25                       # noqa: E731
        fmt = lambda s: f"{s:.2f} (L{lv(s):.1f})" if s <= 2.25 else ">2.25 (>L6)"   # noqa: E731
        say(f"\n   {short}:")
        for v in views:
            b = np.array(boots[v])
            lo, hi = np.percentile(np.where(np.isfinite(b), b, 99), [2.5, 97.5])
            say(f"     {v:12s} threshold {fmt(full[v]):16s} 95% CI [{fmt(lo)}, {fmt(hi)}]")
            rows_out.append(dict(model=short, view=v, threshold=round(full[v], 3), lo=round(lo, 3), hi=round(hi, 3)))
        if "native" in views and "32px" in views:
            d = np.array(boots["native"]) - np.array(boots["32px"])
            d = np.where(np.isfinite(d), d, 99)
            say(f"     native - 32px: {full['native'] - full['32px']:+.2f} strength "
                f"(95% CI lower bound {np.percentile(d, 2.5):+.2f}; share of resamples > 0: {np.mean(d > 0):.3f})")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / ("thresholds.csv" if METRIC == "correct" else "thresholds_raw.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows_out)


# ------------------------------------------------------------------ 2. detail within a level
def detail_of(name):
    """{file: D}, cached. D = RMS of (448 px gray image - its 32 px view), the detail the 32 px view removes."""
    cache = OUT / f"detail_{name}.csv"
    if cache.exists():
        return {r["file"]: float(r["D"]) for r in csv.DictReader(open(cache))}
    if not (DATA / name).exists():
        raise SystemExit(f"need the images in {DATA / name} (or the cache {cache})")
    out = {}
    for r in csv.DictReader(open(DATA / name / "meta.csv")):
        g = Image.open(DATA / name / r["file"]).convert("L").resize((448, 448), Image.LANCZOS)
        sq = g.resize((32, 32), Image.BOX).resize((448, 448), Image.BILINEAR)
        out[r["file"]] = float(np.sqrt(np.mean((np.asarray(g, np.float32) - np.asarray(sq, np.float32)) ** 2)))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(cache, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["file", "D"])
        w.writerows((f, round(d, 3)) for f, d in sorted(out.items()))
    return out


def detail():
    import statsmodels.api as sm
    say("\n== 2. Within a level, are images with more fine detail harder? (graded set)")
    D = detail_of(MAIN)
    v = {r["file"]: float(r["v"]) for r in csv.DictReader(open(QC_OUT / MAIN / "scores.csv"))}
    lvl = {}
    for f, d in D.items():
        lvl.setdefault(int(f.rsplit("_L", 1)[1].split(".")[0]), []).append(d)
    say("   detail D by level (median [IQR]): " + "; ".join(
        f"L{L} {np.median(x):.1f} [{np.percentile(x, 25):.1f}, {np.percentile(x, 75):.1f}]" for L, x in sorted(lvl.items())))
    say("   (D falls at high levels: the scene washes out as the letter gets stronger.)")
    for tag, short in MODELS:
        ev = evals(MAIN, tag)
        if not ev:
            continue
        for view in ("native", "32px"):
            rows = [e for e in ev if e["view"] == view and 2 <= e["level"] <= 6]
            d = np.array([D[e["file"]] for e in rows])
            # tertiles of D within each level, pooled over levels (so the level is held fixed)
            terc = {}
            for L in range(2, 7):
                sel = [i for i, e in enumerate(rows) if e["level"] == L]
                q = np.percentile(d[sel], [100 / 3, 200 / 3])
                for i in sel:
                    terc.setdefault(int(np.searchsorted(q, d[i])), []).append(rows[i]["correct"])
            # logistic regression: level dummies + z(D) + z(v), SE clustered by scene
            y = np.array([e["correct"] for e in rows], float)
            zd = (d - d.mean()) / d.std()
            vv = np.array([v[e["file"]] for e in rows])
            zv = (vv - vv.mean()) / vv.std()
            X = np.column_stack([np.ones(len(rows))] + [[float(e["level"] == L) for e in rows] for L in range(3, 7)] + [zd, zv])
            sid = {s: i for i, s in enumerate(sorted({e["scene"] for e in rows}))}
            groups = np.array([sid[e["scene"]] for e in rows])
            m = sm.Logit(y, X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": groups})
            b, lo, hi = m.params[5], *m.conf_int()[5]
            say(f"   {short} {view:6s} accuracy by D tertile within level (low / mid / high detail): "
                + " / ".join(f"{np.mean(terc[k]):.2f}" for k in range(3))
                + f"   logistic coef of z(D) {b:+.2f} [{lo:+.2f}, {hi:+.2f}], p = {m.pvalues[5]:.2g}"
                + f"; z(v) {m.params[6]:+.2f}")


# ------------------------------------------------------------------ 3. same background
def samebg():
    say("\n== 3. Same background: formal painted set (only the dark letter changes between levels)")
    meta = {r["file"]: r for r in csv.DictReader(open(DATA / PAINT / "meta.csv"))} if (DATA / PAINT).exists() else {}
    D = detail_of(PAINT) if meta or (OUT / f"detail_{PAINT}.csv").exists() else {}
    for tag, short in MODELS:
        ev = cs.load_eval(PAINT, tag)
        if not ev:
            continue
        say(f"   {short}: level (amp)   native   32px   gap" + ("   detail D" if D else ""))
        amps = sorted({(e["level"], float(e["param"])) for e in ev})
        for L, amp in amps:
            a = [e[METRIC] for e in ev if e["level"] == L and e["view"] == "native"]
            b = [e[METRIC] for e in ev if e["level"] == L and e["view"] == "32px"]
            dd = [D[e["file"]] for e in ev if e["level"] == L and e["view"] == "native"] if D else []
            say(f"       L{L} ({amp:4.2f})   {np.mean(a):6.2f} {np.mean(b):6.2f} {np.mean(b) - np.mean(a):+6.2f}"
                + (f"   {np.median(dd):6.1f}" if dd else "") + f"   n={len(a)}")


# ------------------------------------------------------------------ 4. without calibration
def pairs():
    """E6 strict matched pairs (out/formal/strict_pairs.csv), painted vs disguised, per model and view."""
    from qs_scale import wilson
    prs = list(csv.DictReader(open(QC_OUT / "formal" / "strict_pairs.csv")))
    say(f"\n== E6 strict pairs (n = {len(prs)}), painted vs disguised, 4-way")
    for tag, short in MODELS[:3]:
        a, b = cs.load_eval(PAINT, tag), cs.load_eval("formal-i2i0.7_sd15", tag)
        if not a or not b:
            continue
        pa = {(e["file"], e["view"]): e[METRIC] for e in a}
        pb = {(e["file"], e["view"]): e[METRIC] for e in b}
        cells = []
        for view in ("native", "32px"):
            for lab, src, col in (("painted", pa, "paint_file"), ("disguised", pb, "illusion_file")):
                x = np.array([src[p[col], view] for p in prs])
                lo, hi = wilson(x.sum(), len(x))
                cells.append(f"{lab} {view} {x.mean():.2f} [{lo:.2f},{hi:.2f}]")
        say(f"   {short}: " + "   ".join(cells))


def raw():
    """Thresholds, same-background levels and E6 pairs without the level-0 calibration (argmax of the raw
    option log-probabilities), to show that the main results do not depend on the calibration."""
    global METRIC
    say("== Main results WITHOUT calibration (raw argmax over the four options); compare with report_threshold.txt,")
    say("   report_samebg.txt and the calibrated E6 pairs below. E3 (2x2) reports both in out/e2/; E8 in out/curated/.")
    METRIC = "correct"
    say("\n-- calibrated, for reference")
    pairs()
    METRIC = "correct_raw"
    say("\n-- raw")
    pairs()
    say()
    threshold()
    samebg()
    METRIC = "correct"


COMMANDS = {"threshold": threshold, "detail": detail, "samebg": samebg, "raw": raw}


def main():
    cmds = sys.argv[1:] or list(COMMANDS)
    bad = [c for c in cmds if c not in COMMANDS]
    if bad:
        raise SystemExit(f"unknown command(s) {bad}; choose from {list(COMMANDS)}")
    OUT.mkdir(parents=True, exist_ok=True)
    for c in cmds:                       # one report per command, whatever else runs with it
        LINES.clear()
        COMMANDS[c]()
        rep = OUT / f"report_{c}.txt"
        rep.write_text("\n".join(l[1:] if i == 0 and l.startswith("\n") else l for i, l in enumerate(LINES)) + "\n")
        print(rep)

if __name__ == "__main__":
    main()
