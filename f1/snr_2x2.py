"""Is the low-pass gain just a better signal-to-noise ratio? (CPU, from the committed F1 2x2 results)

The F1 stimuli are procedural, so every image the models saw in run_2x2.py / run_2x2_3b.py (100 images per
cell) can be rebuilt exactly here (conds_2x2.stimulus; checked against the stored high-frequency share `hf`).
Each image is letter signal + texture. For every trial and condition we pass the letter-only image and the full
image through the same condition and measure, in the image the model receives,

    SNR = rms(letter signal) / rms(what remains of the texture)      (the residual includes clipping)

This pixel SNR counts texture at every frequency alike. An observer that filters out the fine texture (as the
template observer in efficiency_2x2.py does) needs the same signal in every view; a model that does not filter
it should instead follow this pixel SNR. If accuracy were one function of pixel SNR, the four conditions' curves
would fall on top of each other; a gap at matched SNR means something else (here the token count or image
scale) matters too.

  python snr_2x2.py          -> out/snr/snr.csv (per trial), summary.csv, report.txt, fig_snr.png
"""
import csv
from pathlib import Path

import numpy as np

from conds_2x2 import CONDS, STRENGTHS, hf_fraction, stimulus
from stimuli import LETTERS, hidden_letter

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "snr"
RUNS = {"Qwen2-VL-2B": HERE / "out" / "2x2_n100" / "results_2x2.csv",
        "Qwen2.5-VL-3B": HERE / "out" / "2x2_n100_3b" / "results_2x2.csv"}
N_SEEDS = 10
SHORT = {c: c.split(":")[0] for c in CONDS}
LABEL = {"A": "A  448 px, full (256 tok)", "B": "B  448 px, low-pass (256 tok)",
         "C": "C  112 px, low-pass (16 tok)", "D": "D  112 px, full (16 tok)"}


def gray(im):
    return np.asarray(im.convert("L"), np.float32) / 255.0


def snr_table():
    """One row per (strength > 0, seed, letter, condition), in the order of run_2x2.main."""
    rows = []
    for s in STRENGTHS:
        for seed in range(N_SEEDS):
            for li, L in enumerate(LETTERS):
                base = stimulus(li, s, seed)
                sig_only = hidden_letter(L, s, size=448, seed=1000 + seed * 100 + li, cell=4, tex_amp=0.0)
                for cname, f in CONDS.items():
                    x, sg = gray(f(base)), gray(f(sig_only))
                    sig = sg - sg.mean()
                    noise = x - sg
                    rows.append(dict(cond=cname, strength=s, seed=seed, target=li,
                                     snr=float(np.sqrt((sig ** 2).mean()) / max(np.sqrt((noise ** 2).mean()), 1e-6)),
                                     hf=hf_fraction(f(base))))
    return rows


def main():
    import statsmodels.api as sm
    from scipy.stats import chi2
    OUT.mkdir(parents=True, exist_ok=True)
    snr = snr_table()
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(t)

    say("F1 2x2: accuracy against the letter signal-to-noise ratio of the image each model receives")
    say("SNR = rms(letter signal) / rms(remaining texture), measured after the condition; 100 images per cell.")
    say("Accuracy is the calibrated 10-way accuracy of the original runs (chance 0.10). Strength 0 is left out.\n")
    per_trial, summary = [], []
    for model, path in RUNS.items():
        res = list(csv.DictReader(open(path)))
        assert len(res) == len(snr), (path, len(res), len(snr))
        rows = []
        for r, q in zip(res, snr):
            assert r["cond"] == q["cond"] and float(r["strength"]) == q["strength"] and int(r["target"]) == q["target"]
            assert abs(float(r["hf"]) - q["hf"]) < 1e-4, "rebuilt image differs from the one the model saw"
            rows.append(dict(model=model, **{k: q[k] for k in ("cond", "strength", "seed", "target")},
                             snr=round(q["snr"], 5), correct=int(int(r["pred_cal"]) == int(r["target"]))))
        per_trial += rows
        say(f"== {model}")
        say("  strength " + "".join(f"{SHORT[c]:>16s}" for c in CONDS) + "      (cell: SNR / accuracy)")
        for s in STRENGTHS[1:]:
            cells = []
            for c in CONDS:
                sel = [r for r in rows if r["cond"] == c and r["strength"] == s]
                m_snr, acc = float(np.mean([r["snr"] for r in sel])), float(np.mean([r["correct"] for r in sel]))
                summary.append(dict(model=model, cond=SHORT[c], strength=s, snr=round(m_snr, 4), acc=round(acc, 3),
                                    n=len(sel)))
                cells.append(f"{m_snr:7.3f} / {acc:4.2f}")
            say(f"  {s:8.2f} " + "".join(f"{x:>16s}" for x in cells))

        # logistic models on log SNR, robust SE clustered by base image (the four conditions share it)
        d = [r for r in rows if r["strength"] > 0]
        y = np.array([r["correct"] for r in d], float)
        ls = np.log10([r["snr"] for r in d])
        cond = np.array([SHORT[r["cond"]] for r in d])
        dummies = [(cond == k).astype(float) for k in ("B", "C", "D")]
        X0 = np.column_stack([np.ones(len(y)), ls])
        X1 = np.column_stack([np.ones(len(y)), ls] + dummies + [ls * dm for dm in dummies])
        m0 = sm.Logit(y, X0).fit(disp=0)
        m1 = sm.Logit(y, X1).fit(disp=0)
        lr = 2 * (m1.llf - m0.llf)
        p = chi2.sf(lr, X1.shape[1] - X0.shape[1])
        say(f"  logistic: correct ~ log10 SNR                 log-lik {m0.llf:8.1f}")
        say(f"            + condition and condition x log SNR  log-lik {m1.llf:8.1f}   "
            f"LR = {lr:.1f}, df = {X1.shape[1] - X0.shape[1]}, p = {p:.2g}")
        say("  matched-SNR comparisons (pooled over strengths 0.12-0.30, where accuracy is off the floor):")
        from scipy.stats import binomtest
        for hi_, lo_, text in (("D", "A", "fewer tokens, full spectrum"), ("C", "B", "fewer tokens, low-pass")):
            # same base images and (almost) the same SNR: the conditions differ only in scale / token count
            key = lambda r: (r["strength"], r["seed"], r["target"])          # noqa: E731
            u = {key(r): r for r in d if SHORT[r["cond"]] == hi_ and r["strength"] >= 0.12}
            v = {key(r): r for r in d if SHORT[r["cond"]] == lo_ and r["strength"] >= 0.12}
            ks = sorted(u)
            x, z = np.array([v[k]["correct"] for k in ks]), np.array([u[k]["correct"] for k in ks])
            ratio = np.median([u[k]["snr"] / v[k]["snr"] for k in ks])
            n10, n01 = int(((z == 1) & (x == 0)).sum()), int(((z == 0) & (x == 1)).sum())
            say(f"    {text:28s} {hi_} - {lo_} = {z.mean() - x.mean():+.2f}  (SNR ratio {ratio:.2f}; "
                f"only {hi_} right {n10}, only {lo_} right {n01}, McNemar p = {binomtest(n10, n10 + n01).pvalue:.2g})")
        # detail removed at the same token count: the SNR ranges only overlap, so interpolate each condition's
        # accuracy-vs-log-SNR curve (cell means) inside the overlap
        for lp_, full_, text in (("B", "A", "less detail, 256 tokens"), ("C", "D", "less detail, 16 tokens")):
            cur = {}
            for k in (lp_, full_):
                pts = sorted((np.log10(x["snr"]), x["acc"]) for x in summary if x["model"] == model and x["cond"] == k)
                cur[k] = (np.array([q[0] for q in pts]), np.array([q[1] for q in pts]))
            lo_snr = max(cur[lp_][0].min(), cur[full_][0].min())
            hi_snr = min(cur[lp_][0].max(), cur[full_][0].max())
            at = [lo_snr + f * (hi_snr - lo_snr) for f in (0.25, 0.5, 0.75, 1.0)]
            say(f"    {text:28s} at matched SNR " + "  ".join(
                f"{10 ** g:.2f}: {lp_} {np.interp(g, *cur[lp_]):.2f} vs {full_} {np.interp(g, *cur[full_]):.2f}"
                for g in at))
        say()

    with open(OUT / "snr.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_trial[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(per_trial)
    with open(OUT / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    fig(summary)
    print(OUT / "report.txt")


def fig(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"A": "#8a8a8a", "B": "#2f6fbf", "C": "#0f9d58", "D": "#d9534f"}
    mk = {"A": "o", "B": "s", "C": "^", "D": "v"}
    fig_, axs = plt.subplots(1, len(RUNS), figsize=(11, 4.2), sharey=True)
    for ax, model in zip(axs, RUNS):
        for k in "ABCD":
            r = [x for x in summary if x["model"] == model and x["cond"] == k]
            ax.plot([x["snr"] for x in r], [x["acc"] for x in r], marker=mk[k], color=col[k], lw=2, ms=6,
                    mec="white", label=LABEL[k])
        ax.set_xscale("log")
        ax.axhline(0.1, color="#888888", ls=":", lw=1)
        ax.set_title(model, fontsize=11)
        ax.set_xlabel("letter SNR in the image the model receives (log scale)")
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("calibrated accuracy (10-way)")
    axs[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig_.suptitle("F1: at the same pixel SNR the low-pass view is no better than the full image, so the models filter out\n"
                  "little of the fine texture themselves; at the same SNR, the 16-token views (C, D) beat the 256-token "
                  "views (A, B)", fontsize=11)
    fig_.tight_layout()
    fig_.savefig(OUT / "fig_snr.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
