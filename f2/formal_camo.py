"""Formal F2 experiment: painted vs disguised letters, matched on measured signal.

Conditions (same bases, letters, seeds and overlay amplitudes; method_overlay_wide.AMPS_WIDE):
  paint     formal-paint_sd15     overlay only (the letter is a dark patch)
  illusion  formal-i2i0.7_sd15    overlay, then img2img at strength 0.7 (the dark letter is redrawn
                                  as scene content: dark trees, dark rock)
Grid: scenes forest and snow (the village redraw breaks the letter into objects), all 10 letters,
10 seeds, 7 levels -> 1400 images per condition. Scene, letter and seed keep the pilot's noise seeds
(common.base_seed / gen_seed), so the pilot images are a subset of this grid.

Images are SELECTED by measured signal and camouflage only, never by Qwen's answers:
  signal      ideal-observer v (demo/ideal_observer.py); "strong" = v >= V_STRONG
  camouflage  tex_gap (visibility.py) and sem_gap (semantic.py); low = disguised
  illusion set   forest illusion images, amp 0.4-0.75, signal as for the strict pairs below, and
                 tex_gap and sem_gap both below the median of strong-signal paint images
  matched pairs  each strong-signal illusion image (amp 0.4-0.75) with the paint image of the same
                 scene, letter and seed whose v is closest (|dv| <= DV_MAX)
  strict pairs   forest only, and illusion v above the largest letter-free v of that letter by
                 STRICT_ABOVE_NULL. The ideal observer knows the letter's exact shape and position, so
                 it is more lenient than a person: in snow the redraw often turns the letter into a
                 valley it still scores. strict_pairs_sheet.jpg shows every strict pair for an eye check.

Steps (on the GPU machine, from f2/):
  python formal_camo.py gen paint          # also generates the missing base scenes
  python formal_camo.py gen illusion
  python formal_camo.py check formal-paint_sd15 formal-i2i0.7_sd15
  python eval_f2.py <name>; python qc_report.py <name>; python semantic.py <name>    (both names)
  python formal_camo.py analyze            # -> out/formal/  (--vlm qwen25vl3b -> out/formal_qwen25vl3b/)
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from common import (DATA, LETTER_FRAC, LETTERS, QC_OUT, SCENES, base_rel, base_seed, gen_seed, image_name,
                    load_rgb, write_meta)
from method_overlay_wide import AMPS_WIDE, overlay

MODEL = "sd15"
I2I = 0.7
F_SCENES = ["forest", "snow"]
F_LETTERS = list(LETTERS)
F_SEEDS = list(range(10))
NAMES = {"paint": "formal-paint_sd15", "illusion": f"formal-i2i{I2I:g}_sd15"}
V_STRONG = 0.12          # ideal-observer margin; letter-free images stay below ~0.06 in the pilot
AMP_ILLUSION = (0.4, 0.75)
DV_MAX = 0.02
STRICT_ABOVE_NULL = 0.05  # strict pairs: v above the largest letter-free v of the same letter by this much
CAMO_PCT = 50
SELECT_SCENES = ("forest",)   # snow redraws often break the letter shape (eye check)
GUESS = 0.25
VLM = "qwen2vl2b"          # evaluation tag; analyze --vlm qwen25vl3b reads eval_qwen25vl3b.csv
VLM_NAME = {"qwen2vl2b": "Qwen2-VL-2B", "qwen2vl7b": "Qwen2-VL-7B", "qwen25vl3b": "Qwen2.5-VL-3B"}


# ------------------------------------------------------------------ generation
def gen(cond):
    from PIL import Image  # noqa: F401  (PIL images come from models.generate / overlay)
    from models import generate, load
    missing = [(s, k) for s in F_SCENES for k in F_SEEDS if not (DATA / base_rel(MODEL, s, k)).exists()]
    if missing:
        print(f"{len(missing)} base scenes to generate", flush=True)
        (DATA / "bases" / MODEL).mkdir(parents=True, exist_ok=True)
        pipe = load(MODEL, "txt2img")
        for s, k in missing:
            generate(pipe, SCENES[s], base_seed(s, k)).save(DATA / base_rel(MODEL, s, k))
        del pipe

    if cond == "paint":
        def make(scene, letter, seed, amp, base):
            return overlay(base, letter, amp)
    else:
        pipe = load(MODEL, "img2img")

        def make(scene, letter, seed, amp, base):
            return generate(pipe, SCENES[scene], gen_seed(scene, letter, seed), image=overlay(base, letter, amp),
                            strength=I2I)

    import time
    name, out, rows, n_new, t0 = NAMES[cond], DATA / NAMES[cond], [], 0, time.time()
    out.mkdir(parents=True, exist_ok=True)
    for scene in F_SCENES:
        for seed in F_SEEDS:
            base = load_rgb(DATA / base_rel(MODEL, scene, seed))
            for letter in F_LETTERS:
                for level, amp in enumerate(AMPS_WIDE):
                    f = image_name(scene, letter, seed, level)
                    if not (out / f).exists():
                        make(scene, letter, seed, amp, base).convert("RGB").save(out / f)
                        n_new += 1
                        if n_new % 100 == 0:
                            print(f"  {n_new} new images [{time.time() - t0:.0f}s]", flush=True)
                    rows.append(dict(file=f, method=name, scene=scene, letter=letter, seed=seed, level=level,
                                     param=amp, param_name="amp", base=base_rel(MODEL, scene, seed)))
    write_meta(rows, out)
    print(f"{name}: {len(rows)} images ({n_new} new) [{time.time() - t0:.0f}s]")


def check(names):
    """check_data.py with the formal grid instead of the pilot grid."""
    import check_data
    check_data.SCENES, check_data.PILOT_LETTERS, check_data.SEEDS = F_SCENES, F_LETTERS, F_SEEDS
    bad = 0
    for n in names:
        p = check_data.check(n)
        print(f"[{'FAIL' if p else 'PASS'}] {n}" + "".join(f"\n    - {x}" for x in p))
        bad += bool(p)
    sys.exit(1 if bad else 0)


# ------------------------------------------------------------------ analysis
def load_cond(name, cond):
    from PIL import Image
    from qc_report import load_eval
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
    from ideal_observer import visibility
    met = {r["file"]: r for r in csv.DictReader(open(QC_OUT / name / "metrics.csv"))}
    sem = {r["file"]: r for r in csv.DictReader(open(QC_OUT / name / "semantic.csv"))}
    if VLM != "qwen2vl2b":   # same per-letter calibration, other model's answers
        from coco_screen import load_eval
        ev_rows = load_eval(name, VLM)
    else:
        ev_rows = load_eval(name)
    ev = {}
    for e in ev_rows:
        ev.setdefault(e["file"], {})[e["view"]] = e["correct"]
    cache = QC_OUT / name / "ideal.csv"
    ideal = {r["file"]: float(r["ideal_v"]) for r in csv.DictReader(open(cache))} if cache.exists() else {}
    rows = []
    for f, r in met.items():
        if r["scene"] not in F_SCENES:
            continue
        if f not in ideal:
            ideal[f] = visibility(Image.open(DATA / name / f), r["letter"], LETTER_FRAC)["v"]
        rows.append(dict(cond=cond, method=name, file=f, scene=r["scene"], letter=r["letter"], seed=int(r["seed"]),
                         level=int(r["level"]), amp=float(r["param"]), v=ideal[f], tm_margin=float(r["tm_margin"]),
                         tex_gap=float(r["tex_gap"]), sem_gap=float(sem[f]["sem_gap"]),
                         native=ev[f]["native"], px32=ev[f]["32px"]))
    with open(cache, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["file", "ideal_v"])
        w.writerows(sorted(ideal.items()))
    print(f"  {name}: {len(rows)} images", flush=True)
    return rows


def psy_fit(v, y):
    from scipy.optimize import minimize

    def nll(t):
        with np.errstate(over="ignore"):
            p = np.clip(GUESS + (1 - GUESS) / (1 + np.exp(-(t[0] + t[1] * v))), 1e-6, 1 - 1e-6)
            return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    t = minimize(nll, [-2.0, 20.0], method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-6, fatol=1e-8)).x
    return t, (-t[0] / t[1] if t[1] > 0 else np.nan)   # v where p = 0.625 (halfway from guess to 1)


def analyze(paint_name, illusion_name, out, n_boot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from scipy.stats import binomtest

    out.mkdir(parents=True, exist_ok=True)
    rows = load_cond(paint_name, "paint") + load_cond(illusion_name, "illusion")
    with open(out / "images.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    null = [r["v"] for r in rows if r["level"] == 0]
    say(f"{len(rows)} images. Letter-free images: ideal v 95th pct {np.percentile(null, 95):.3f}, "
        f"99th pct {np.percentile(null, 99):.3f}, max {max(null):.3f} (V_STRONG = {V_STRONG})")

    # 1. psychometric curves on the signal axis
    let = [r for r in rows if r["level"] > 0]
    groups = sorted({(r["scene"], r["letter"], r["seed"]) for r in let})
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    colors = {"paint": "#2a78d6", "illusion": "#d6338a"}
    say("\n1. Qwen accuracy vs ideal-observer signal v (threshold = v at 0.625, 95% CI over groups)")
    edges = np.percentile([r["v"] for r in let], np.linspace(0, 100, 9))
    for ax, view in zip(axes, ("native", "px32")):
        for cond, col in colors.items():
            sub = [r for r in let if r["cond"] == cond]
            v, y = np.array([r["v"] for r in sub]), np.array([r[view] for r in sub], float)
            t, thr = psy_fit(v, y)
            by_g = {}
            for r in sub:
                by_g.setdefault((r["scene"], r["letter"], r["seed"]), []).append(r)
            boots = []
            for _ in range(n_boot):
                pick = [by_g[groups[i]] for i in rng.integers(0, len(groups), len(groups)) if groups[i] in by_g]
                bb = [r for g in pick for r in g]
                boots.append(psy_fit(np.array([r["v"] for r in bb]), np.array([r[view] for r in bb], float))[1])
            lo, hi = np.nanpercentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
            vmax = v.max()
            fmt = lambda x: f"{x:.3f}" if x <= vmax else f">{vmax:.2f}"   # noqa: E731  beyond the data
            say(f"   {view:6s} {cond:8s} threshold v = {fmt(thr)}  [{fmt(lo)}, {fmt(hi)}]  (n = {len(sub)})")
            xs, ys = [], []
            for a, b in zip(edges, edges[1:]):
                s = [r for r in sub if a <= r["v"] <= b]
                if len(s) >= 5:
                    xs.append(np.mean([r["v"] for r in s]))
                    ys.append(np.mean([r[view] for r in s]))
            ax.plot(xs, ys, "o", color=col, ms=5)
            g = np.linspace(min(edges), max(edges), 200)
            ax.plot(g, GUESS + (1 - GUESS) / (1 + np.exp(-(t[0] + t[1] * g))), "-", color=col, lw=1.8,
                    label=f"{cond}  (threshold {fmt(thr)})")
        ax.axhline(GUESS, ls=":", c="gray", lw=1)
        ax.axvline(V_STRONG, ls="--", c="gray", lw=0.8)
        ax.set(xlabel="ideal-observer signal v", title=f"{VLM_NAME.get(VLM, VLM)}, {'native' if view == 'native' else '32 px'} view",
               ylim=(0, 1.03))
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("accuracy (4-way, calibrated)")
    fig.tight_layout()
    fig.savefig(out / "psychometric.png", dpi=130)
    plt.close(fig)

    # 2. matched pairs: same scene, letter, seed; nearly equal v; painted vs disguised
    paint = {}
    for r in let:
        if r["cond"] == "paint":
            paint.setdefault((r["scene"], r["letter"], r["seed"]), []).append(r)
    pairs = []
    for r in let:
        if r["cond"] == "illusion" and AMP_ILLUSION[0] <= r["amp"] <= AMP_ILLUSION[1] and r["v"] >= V_STRONG:
            cand = paint.get((r["scene"], r["letter"], r["seed"]), [])
            if cand:
                p = min(cand, key=lambda c: abs(c["v"] - r["v"]))
                if abs(p["v"] - r["v"]) <= DV_MAX:
                    pairs.append((p, r))
    say(f"\n2. Matched pairs (same scene/letter/seed, |dv| <= {DV_MAX}): {len(pairs)}")
    if pairs:
        say(f"   median v paint {np.median([p['v'] for p, _ in pairs]):.3f}  illusion "
            f"{np.median([i['v'] for _, i in pairs]):.3f};  sem_gap {np.median([p['sem_gap'] for p, _ in pairs]):.2f} vs "
            f"{np.median([i['sem_gap'] for _, i in pairs]):.2f};  tex_gap {np.median([p['tex_gap'] for p, _ in pairs]):.2f} vs "
            f"{np.median([i['tex_gap'] for _, i in pairs]):.2f}")
        for view in ("native", "px32"):
            a = np.array([p[view] for p, _ in pairs])
            b = np.array([i[view] for _, i in pairs])
            n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
            pv = binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0
            say(f"   {view:6s} paint {a.mean():.2f}  illusion {b.mean():.2f}   paint-only correct {n10}, "
                f"illusion-only {n01}, McNemar p = {pv:.2g}")
        for scene in F_SCENES:
            ps = [(p, i) for p, i in pairs if p["scene"] == scene]
            if ps:
                say(f"   {scene:7s} n={len(ps):3d}  native {np.mean([p['native'] for p, _ in ps]):.2f} -> "
                    f"{np.mean([i['native'] for _, i in ps]):.2f}   32px {np.mean([p['px32'] for p, _ in ps]):.2f} -> "
                    f"{np.mean([i['px32'] for _, i in ps]):.2f}")

    # 2b. stricter pairs. Letter-free images already reach v ~0.12-0.15 for T, M and H, so require
    # v above the largest letter-free v of the same letter. Forest only: in snow the redraw often turns
    # the letter into a valley that the ideal observer (which knows the exact shape and position)
    # still scores, but that a person cannot read (eye check of the 11-25 formal run).
    nmax = {}
    for r in rows:
        if r["level"] == 0:
            nmax[r["letter"]] = max(nmax.get(r["letter"], -1.0), r["v"])
    strict = [(p, i) for p, i in pairs if p["scene"] == "forest" and i["v"] - nmax[i["letter"]] >= STRICT_ABOVE_NULL]
    per_letter = ", ".join(f"{L} {sum(i['letter'] == L for _, i in strict)}" for L in F_LETTERS)
    say(f"\n2b. Strict pairs: forest only, illusion v >= letter-free max of that letter + {STRICT_ABOVE_NULL}: "
        f"{len(strict)}  ({per_letter})")
    for view in ("native", "px32"):
        a = np.array([p[view] for p, _ in strict])
        b = np.array([i[view] for _, i in strict])
        n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
        pv = binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0
        say(f"   {view:6s} paint {a.mean():.2f}  illusion {b.mean():.2f}   McNemar p = {pv:.2g}")
    with open(out / "strict_pairs.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["scene", "letter", "seed", "paint_file", "paint_v", "paint_native", "paint_px32",
                    "illusion_file", "illusion_v", "illusion_native", "illusion_px32"])
        w.writerows([p["scene"], p["letter"], p["seed"], p["file"], round(p["v"], 4), p["native"], p["px32"],
                     i["file"], round(i["v"], 4), i["native"], i["px32"]] for p, i in strict)
    if strict:   # every strict pair side by side, for the team's eye check
        nc = 8
        nr = (2 * len(strict) + nc - 1) // nc
        fig, axes = plt.subplots(nr, nc, figsize=(nc * 1.45, nr * 1.65), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for k, (p, i) in enumerate(strict):
            for j, (r, lab) in enumerate(((p, "paint"), (i, "illus"))):
                ax = axes.flat[2 * k + j]
                ax.imshow(Image.open(DATA / r["method"] / r["file"]).resize((144, 144), Image.LANCZOS))
                mk = lambda c: "✓" if c else "·"   # noqa: E731
                ax.set_title(f"{lab} {r['letter']} k{r['seed']} v{r['v']:.2f}\nnat {mk(r['native'])} 32 {mk(r['px32'])}",
                             fontsize=5.5, pad=1.5)
        fig.suptitle("Strict matched pairs (forest): painted vs disguised letter, same letter/seed/signal", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.99))
        fig.savefig(out / "strict_pairs_sheet.jpg", dpi=90, pil_kwargs=dict(quality=80))
        plt.close(fig)

    # 3. the selected illusion set (by measurement only) and camouflage dose
    strong_paint = [r for r in let if r["cond"] == "paint" and r["v"] >= V_STRONG]
    tex_max = np.percentile([r["tex_gap"] for r in strong_paint], CAMO_PCT)
    sem_max = np.percentile([r["sem_gap"] for r in strong_paint], CAMO_PCT)
    strong_ill = [r for r in let if r["cond"] == "illusion" and r["v"] >= V_STRONG
                  and AMP_ILLUSION[0] <= r["amp"] <= AMP_ILLUSION[1]]
    sel = [r for r in strong_ill if r["scene"] in SELECT_SCENES and r["v"] - nmax[r["letter"]] >= STRICT_ABOVE_NULL
           and r["tex_gap"] <= tex_max and r["sem_gap"] <= sem_max]
    per_letter = ", ".join(f"{L} {sum(r['letter'] == L for r in sel)}" for L in F_LETTERS)
    say(f"\n3. Selected illusion set: {'/'.join(SELECT_SCENES)}, amp {AMP_ILLUSION[0]}-{AMP_ILLUSION[1]}, v >= letter-free max "
        f"+ {STRICT_ABOVE_NULL}, tex_gap <= {tex_max:.2f} and sem_gap <= {sem_max:.2f} ({CAMO_PCT}th pct of strong "
        f"painted letters): {len(sel)} images ({per_letter})")
    if sel:
        say(f"   Qwen native {np.mean([r['native'] for r in sel]):.2f}, 32px {np.mean([r['px32'] for r in sel]):.2f}; "
            f"strong painted letters: native {np.mean([r['native'] for r in strong_paint]):.2f}, "
            f"32px {np.mean([r['px32'] for r in strong_paint]):.2f}")
    with open(out / "selected_illusion.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(sel)
    if strong_ill:
        say("   camouflage dose within strong-signal illusion images (sem_gap terciles):")
        q = np.percentile([r["sem_gap"] for r in strong_ill], [100 / 3, 200 / 3])
        for lab, lo, hi in (("most disguised", -1e9, q[0]), ("middle", q[0], q[1]), ("least disguised", q[1], 1e9)):
            s = [r for r in strong_ill if lo <= r["sem_gap"] < hi]
            say(f"     {lab:16s} n={len(s):3d}  v {np.median([r['v'] for r in s]):.3f}  native "
                f"{np.mean([r['native'] for r in s]):.2f}  32px {np.mean([r['px32'] for r in s]):.2f}")

    # contact sheet of the selected set (by v, highest first), for the eye check
    show = sorted(sel, key=lambda r: -r["v"])[:40]
    if show:
        nc = 8
        nr = (len(show) + nc - 1) // nc
        fig, axes = plt.subplots(nr, nc, figsize=(nc * 1.6, nr * 1.85), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, r in zip(axes.flat, show):
            ax.imshow(Image.open(DATA / r["method"] / r["file"]).resize((176, 176), Image.LANCZOS))
            mk = lambda c: "✓" if c else "·"   # noqa: E731
            ax.set_title(f"{r['letter']} v{r['v']:.2f} sem{r['sem_gap']:+.1f}\nnat {mk(r['native'])} 32 {mk(r['px32'])}",
                         fontsize=6.5, pad=2)
        fig.suptitle("Selected illusion images (chosen by signal and camouflage only; Qwen marks shown afterwards)",
                     fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(out / "selected_sheet.png", dpi=110)
        plt.close(fig)
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("cond", choices=list(NAMES))
    c = sub.add_parser("check")
    c.add_argument("names", nargs="+")
    a = sub.add_parser("analyze")
    a.add_argument("--paint", default=NAMES["paint"])
    a.add_argument("--illusion", default=NAMES["illusion"])
    a.add_argument("--out", default=str(QC_OUT / "formal"))
    a.add_argument("--boot", type=int, default=300, help="bootstrap resamples for threshold CIs")
    a.add_argument("--vlm", default="qwen2vl2b", help="evaluation tag; other than 2B writes to out/formal_<vlm>")
    args = ap.parse_args()
    if args.cmd == "gen":
        gen(args.cond)
    elif args.cmd == "check":
        check(args.names)
    else:
        global VLM
        VLM = args.vlm
        out = Path(args.out) if VLM == "qwen2vl2b" or args.out != str(QC_OUT / "formal") else QC_OUT / f"formal_{VLM}"
        analyze(args.paint, args.illusion, out, args.boot)


if __name__ == "__main__":
    main()
