"""E2c: how efficiently does each model use the letter signal in each F1 view? (CPU, committed results)

Efficiency in the psychophysical sense: compare the signal a reference observer needs with the signal the model
needs for the same accuracy. Strength s scales the letter's contrast, so its energy goes with s^2 and

    efficiency = (threshold_observer / threshold_model) ** 2       (1 = uses the signal as well as the observer)

Reference observer: the pixel template matcher of ideal_observer.py. It knows the ten letter templates and their
place, blurs image and templates alike and answers the letter with the largest |correlation|; one blur level per
view, the one that gives it the highest accuracy (chosen on these images, so slightly optimistic). It is not the
true ideal observer for binary noise, so the efficiencies are relative to this observer, not absolute; what
matters is how they compare across views.

Thresholds: strength where 10-way accuracy reaches 0.55 (halfway between chance 0.10 and 1), by linear
interpolation between tested strengths; 95% intervals from resampling images within each strength. The models'
answers are the calibrated answers of run_2x2.py / run_2x2_3b.py (100 images per strength and view); the observer
sees the same images rebuilt with conds_2x2 (checked against the stored `hf` in snr_2x2.py) and extra, weaker
strengths, because it is far more sensitive.

  python efficiency_2x2.py      -> out/efficiency/report.txt, thresholds.csv, observer.csv, fig_efficiency.png
"""
import csv
from pathlib import Path

import numpy as np

from conds_2x2 import CONDS, STRENGTHS, stimulus
from ideal_observer import CRITERION, F1_FRAC, SIGMAS, gray, scores, threshold
from stimuli import LETTERS

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "efficiency"
RUNS = {"Qwen2-VL-2B": HERE / "out" / "2x2_n100" / "results_2x2.csv",
        "Qwen2.5-VL-3B": HERE / "out" / "2x2_n100_3b" / "results_2x2.csv"}
N_SEEDS = 10
OBS_STRENGTHS = [0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08]
SHORT = {c: c.split(":")[0] for c in CONDS}
LABEL = {"A": "A 448 px, full (256 tok)", "B": "B 448 px, low-pass (256 tok)",
         "C": "C 112 px, low-pass (16 tok)", "D": "D 112 px, full (16 tok)"}
N_BOOT = 1000


def observer_rows():
    """Template-observer answers at every blur level, per image and view."""
    rows = []
    for s in OBS_STRENGTHS:
        for seed in range(N_SEEDS):
            for li in range(len(LETTERS)):
                base = stimulus(li, s, seed)
                for cname, f in CONDS.items():
                    lp, _ = scores(gray(f(base)), F1_FRAC)
                    rows.append(dict(cond=SHORT[cname], strength=s, seed=seed, target=li,
                                     **{f"s{j}": int(lp[j].argmax() == li) for j in range(len(SIGMAS))}))
    return rows


def thr_with_ci(strengths, trials, rng):
    """trials: {strength: 0/1 array}. Threshold at CRITERION and a 95% interval (nan = not reached)."""
    xs = sorted(trials)
    t = threshold(xs, [float(trials[x].mean()) for x in xs])
    boots = []
    for _ in range(N_BOOT):
        accs = [float(rng.choice(trials[x], len(trials[x])).mean()) for x in xs]
        boots.append(threshold(xs, accs))
    b = np.where(np.isnan(boots), 99.0, boots)      # not reached = beyond the strongest level
    lo, hi = np.percentile(b, [2.5, 97.5])
    inf = lambda v: np.inf if v >= 99 else v         # noqa: E731
    return (np.inf if np.isnan(t) else t), inf(lo), inf(hi)


def fmt(x):
    return "not reached" if not np.isfinite(x) else f"{x:.4f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(t)

    obs = observer_rows()
    with open(OUT / "observer.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(obs[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(obs)

    say("E2c: efficiency of the models relative to a pixel template observer, F1 2x2 views")
    say(f"threshold = strength where 10-way accuracy reaches {CRITERION}; efficiency = (observer / model threshold)^2")
    say("the observer uses one blur level per view (the best one on these images); models: calibrated answers\n")

    obs_thr = {}
    say("template observer (100 images per strength):")
    for k in "ABCD":
        sel = [r for r in obs if r["cond"] == k]
        best = max(range(len(SIGMAS)), key=lambda j: np.mean([r[f"s{j}"] for r in sel if r["strength"] > 0]))
        trials = {s: np.array([r[f"s{best}"] for r in sel if r["strength"] == s]) for s in OBS_STRENGTHS}
        obs_thr[k] = thr_with_ci(OBS_STRENGTHS, trials, rng)
        acc = " ".join(f"{trials[s].mean():.2f}" for s in OBS_STRENGTHS)
        say(f"  {LABEL[k]:30s} blur {SIGMAS[best]:<5} threshold {fmt(obs_thr[k][0])} "
            f"[{fmt(obs_thr[k][1])}, {fmt(obs_thr[k][2])}]   acc by strength {acc}")
    say("  strengths: " + " ".join(f"{s:g}" for s in OBS_STRENGTHS))

    out_rows = []
    for model, path in RUNS.items():
        res = list(csv.DictReader(open(path)))
        say(f"\n{model}:")
        say(f"  {'view':30s} {'threshold [95% CI]':32s} {'efficiency [95% CI]':28s}")
        for k in "ABCD":
            cname = [c for c in CONDS if SHORT[c] == k][0]
            trials = {s: np.array([int(r["pred_cal"]) == int(r["target"]) for r in res
                                   if r["cond"] == cname and float(r["strength"]) == s], int) for s in STRENGTHS}
            t, lo, hi = thr_with_ci(STRENGTHS, trials, rng)
            o = obs_thr[k][0]
            top = max(STRENGTHS)
            # a model threshold beyond the strongest level only bounds the efficiency from above
            eff = (o / t) ** 2 if np.isfinite(t) else None
            e_hi = (o / (lo if np.isfinite(lo) else top)) ** 2
            e_lo = (o / hi) ** 2 if np.isfinite(hi) else None
            if eff is None:
                txt_e = f"< {100 * e_hi:.2f}% (threshold beyond {top})"
            else:
                txt_e = f"{100 * eff:6.2f}% [{'--' if e_lo is None else f'{100 * e_lo:.2f}'}, {100 * e_hi:.2f}]"
            say(f"  {LABEL[k]:30s} {fmt(t):>8s} [{fmt(lo)}, {fmt(hi)}]{'':6s} {txt_e}")
            out_rows.append(dict(model=model, view=k, threshold=round(t, 4) if np.isfinite(t) else "",
                                 lo=round(lo, 4) if np.isfinite(lo) else "", hi=round(hi, 4) if np.isfinite(hi) else "",
                                 observer_threshold=round(o, 5), efficiency="" if eff is None else round(eff, 5),
                                 eff_lo="" if e_lo is None else round(e_lo, 5), eff_hi=round(e_hi, 5)))
        e = {r["view"]: r for r in out_rows if r["model"] == model}
        if e["A"]["efficiency"] != "" and e["B"]["efficiency"] != "":
            say(f"  removing detail at 256 tokens raises efficiency {e['B']['efficiency'] / e['A']['efficiency']:.1f}x (B / A)")
    for k in "ABCD":
        out_rows.append(dict(model="template observer", view=k, threshold=round(obs_thr[k][0], 5),
                             lo=round(obs_thr[k][1], 5), hi=round(obs_thr[k][2], 5)))
    with open(OUT / "thresholds.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out_rows)
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    fig([r for r in out_rows if r["model"] in RUNS])
    print(OUT / "report.txt")


def fig(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import FixedLocator, NullLocator
    col = {"Qwen2-VL-2B": "#2f6fbf", "Qwen2.5-VL-3B": "#d9534f"}
    tick = {"A": "A  full\n448 px, 256 tok", "B": "B  low-pass\n448 px, 256 tok",
            "C": "C  low-pass\n112 px, 16 tok", "D": "D  full\n112 px, 16 tok"}
    fig_, ax = plt.subplots(figsize=(7.5, 4.4))
    x = np.arange(4)
    for i, model in enumerate(RUNS):
        for xx, k in zip(x + (i - 0.5) * 0.36, "ABCD"):
            q = next(r for r in rows if r["model"] == model and r["view"] == k)
            top = 100 * q["eff_hi"]
            if q["efficiency"] != "":
                e = 100 * q["efficiency"]
                lo_ = 100 * q["eff_lo"] if q["eff_lo"] != "" else e
                ax.bar(xx, e, width=0.34, color=col[model])
                ax.errorbar(xx, e, yerr=[[e - lo_], [top - e]], color="#333333", capsize=3, lw=1)
                ax.text(xx, top * 1.08, f"{e:.2g}%", ha="center", va="bottom", fontsize=8.5)
            else:
                ax.bar(xx, top, width=0.34, color="white", edgecolor=col[model], hatch="//")
                ax.text(xx, top * 1.08, f"<{top:.2g}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_axisbelow(True)
    ax.set_yscale("log")
    ax.set_ylim(0.2, 4)
    ax.yaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["0.25%", "0.5%", "1%", "2%"])
    ax.set_xticks(x, [tick[k] for k in "ABCD"], fontsize=8.5)
    ax.set_ylabel("efficiency vs template observer (log scale)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.legend(handles=[Patch(color=c, label=m) for m, c in col.items()]
              + [Patch(facecolor="white", edgecolor="#555555", hatch="//", label="threshold not reached (upper bound)")],
              frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("F1: all four views hold the same letter information (the template observer's threshold is\n"
                 "the same), yet the models use only 0.3-2% of it; removing detail or shrinking raises the share",
                 fontsize=10)
    fig_.tight_layout()
    fig_.savefig(OUT / "fig_efficiency.png", dpi=200, bbox_inches="tight")

if __name__ == "__main__":
    main()
