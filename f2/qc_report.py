"""QC report for one F2 method: contact sheet, per-level metric charts, and one summary row.

Inputs:  data/f2/<method>/meta.csv (+ images), optional f2/out/<method>/eval_qwen2vl2b.csv
Outputs (f2/out/<method>/):
  sheet.png        rows = scenes (letter R, seed 0), native and 32 px view; columns = levels
  metrics.png      per-level lines: letter signal, letter in fine detail, detail drift,
                   template match at 32 px, Qwen accuracy (if eval exists)
  metrics.csv      per-image metrics (the table view of metrics.png)
and one row per method in f2/out/summary.csv.

Usage: python qc_report.py overlay_sd15 [more names ...]
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from common import DATA, LETTERS, QC_OUT, load_lum, load_rgb, read_meta
from visibility import metrics

# reference palette (dataviz skill, light mode); scene colors validated all-pairs for 3 slots
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SCENE_COLOR = {"forest": "#2a78d6", "village": "#eb6834", "snow": "#1baf7a"}
SHEET_LETTER, SHEET_SEED = "R", 0

# quality rules (proposed 11-24, to confirm at the 11-26 meeting): rule -> (summary key, op, threshold)
RULES = {
    "one_variable": ("hp_drift_median", "<", 0.1),     # only the letter changes between levels
    "monotonic": ("monotonic_rho", ">=", 0.9),         # letter signal rises with level
    "hidden_edges": ("edge_corr_top", "<", 0.05),      # no sharp letter outline in fine detail
    "visible_far": ("tm_acc_top", ">=", 0.9),          # 32 px template match finds the letter at the top level
    "smooth": ("n_mid_levels", ">=", 3),               # >= 3 levels with template match in (0.2, 0.8)
}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=8, length=3)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def score(method):
    rows = read_meta(DATA / method)
    refs = {(r["scene"], r["letter"], r["seed"]): r for r in rows if r["level"] == 0}
    lum = {}
    for r in rows:
        ref = refs[(r["scene"], r["letter"], r["seed"])]
        for p in (r["path"], ref["path"]):
            if p not in lum:
                lum[p] = load_lum(p)
        r.update(metrics(lum[r["path"]], lum[ref["path"]], r["letter"]))
    return rows


def load_eval(method):
    f = QC_OUT / method / "eval_qwen2vl2b.csv"
    if not f.exists():
        return None
    ev = list(csv.DictReader(open(f)))
    if "lpA" not in ev[0]:
        raise SystemExit(f"{f} is in the old format (numbered options); rerun  python eval_f2.py {method}")
    for e in ev:
        e["level"] = int(e["level"])
        lp = np.array([float(e[f"lp{L}"]) for L in e["options"]])
        e["lp4"] = dict(zip(e["options"], lp - np.logaddexp.reduce(lp)))  # log-softmax over the 4 offered
    for v in {e["view"] for e in ev}:
        sel = [e for e in ev if e["view"] == v]
        # per-letter answer bias, estimated on letter-free (level-0) images, and only over the images
        # where that letter was offered (target letters are always offered, so a plain mean would be biased)
        offers = {}
        for e in sel:
            if e["level"] == 0:
                for L, x in e["lp4"].items():
                    offers.setdefault(L, []).append(x)
        prior = {L: np.mean(x) for L, x in offers.items()}
        fallback = np.mean([x for xs in offers.values() for x in xs])
        for e in sel:
            e["correct_raw"] = int(max(e["lp4"], key=e["lp4"].get) == e["letter"])
            cal = {L: x - prior.get(L, fallback) for L, x in e["lp4"].items()}
            e["correct"] = int(max(cal, key=cal.get) == e["letter"])
    return ev


def contact_sheet(rows, method, path):
    scenes = [s for s in SCENE_COLOR if any(r["scene"] == s for r in rows)]
    levels = sorted({r["level"] for r in rows})
    pick = {(r["scene"], r["level"]): r for r in rows if r["letter"] == SHEET_LETTER and r["seed"] == SHEET_SEED}
    fig, axes = plt.subplots(2 * len(scenes), len(levels), figsize=(1.45 * len(levels), 1.5 * 2 * len(scenes)),
                             squeeze=False)
    fig.patch.set_facecolor("white")
    for si, s in enumerate(scenes):
        for li, lv in enumerate(levels):
            r = pick[(s, lv)]
            im = load_rgb(r["path"])
            for k, view in enumerate([im, im.resize((32, 32), Image.BOX).resize(im.size, Image.BILINEAR)]):
                ax = axes[2 * si + k, li]
                ax.imshow(view)
                ax.set_xticks([]), ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if si == 0 and k == 0:
                    ax.set_title(f"level {lv}\n{r['param_name']} {r['param']:g}", fontsize=7, color=INK2)
                if li == 0:
                    ax.set_ylabel(f"{s}\n{'native' if k == 0 else '32 px view'}", fontsize=7, color=INK2)
    fig.suptitle(f"{method}: hidden letter '{SHEET_LETTER}', seed {SHEET_SEED}", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def by_level(rows, key, levels, scene=None):
    out = []
    for lv in levels:
        v = [r[key] for r in rows if r["level"] == lv and (scene is None or r["scene"] == scene)]
        out.append(np.mean(v) if v else np.nan)
    return np.array(out)


def metric_charts(rows, ev, method, path):
    scenes = [s for s in SCENE_COLOR if any(r["scene"] == s for r in rows)]
    levels = sorted({r["level"] for r in rows})
    params = {r["level"]: r["param"] for r in rows}
    panels = [("lp_signal", "Letter signal (low-pass)", "difficulty axis: should rise smoothly", None),
              ("edge_corr", "Letter outline in fine detail", "lower = better hidden", None),
              ("hp_drift", "Fine detail changed vs level 0", "~0 = only the letter changed", None),
              ("tm_correct", "Template match, 32 px view", "accuracy, 10-way (chance 0.10)", 0.10)]
    n = len(panels) + (ev is not None)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.3))
    fig.patch.set_facecolor("white")
    for ax, (key, title, sub, chance) in zip(axes, panels):
        style(ax)
        for s in scenes:
            y = by_level(rows, key, levels, s)
            ax.plot(levels, y, "-o", color=SCENE_COLOR[s], lw=1.6, ms=4.5, mec="white", mew=1, label=s)
            ax.annotate(s, (levels[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=7, color=INK2, va="center")
        if chance is not None:
            ax.axhline(chance, ls=":", color=MUTED, lw=1)
            ax.set_ylim(-0.03, 1.05)
        ax.set_title(f"{title}\n", fontsize=9, color=INK, loc="left")
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=7, color=MUTED)
    if ev is not None:
        ax = axes[-1]
        style(ax)
        for v, ls, col in [("native", "-", INK), ("32px", "--", INK2)]:
            y = [np.mean([e["correct"] for e in ev if e["view"] == v and e["level"] == lv]) for lv in levels]
            ax.plot(levels, y, ls, marker="o", color=col, lw=1.6, ms=4.5, mec="white", mew=1, label=v)
            ax.annotate(v, (levels[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=7, color=INK2, va="center")
        ax.axhline(0.25, ls=":", color=MUTED, lw=1)
        ax.set_ylim(-0.03, 1.05)
        ax.set_title("Qwen2-VL-2B, 4-way choice\n", fontsize=9, color=INK, loc="left")
        ax.text(0, 1.02, "bias-calibrated, all scenes pooled (chance 0.25)", transform=ax.transAxes,
                fontsize=7, color=MUTED)
        ax.legend(fontsize=7, frameon=False, loc="upper left", labelcolor=INK2)
    for ax in axes:
        ax.set_xticks(levels, [f"{lv}\n{params[lv]:g}" for lv in levels])
        ax.set_xlim(levels[0] - 0.3, levels[-1] + 1.3)
        ax.set_xlabel(f"level / {rows[0]['param_name']}", fontsize=8, color=INK2)
    axes[0].legend(fontsize=7, frameon=False, loc="upper left", labelcolor=INK2)
    fig.suptitle(method, fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def summary(rows, ev, method):
    levels = sorted({r["level"] for r in rows})
    top = levels[-1]
    groups = {}
    for r in rows:
        groups.setdefault((r["scene"], r["letter"], r["seed"]), []).append(r)
    rho = [spearmanr([r["level"] for r in g], [r["lp_signal"] for r in g])[0] for g in groups.values()]
    tm = by_level(rows, "tm_correct", levels)
    s = dict(method=method, n_images=len(rows),
             hp_drift_median=np.median([r["hp_drift"] for r in rows if r["level"] > 0]),
             edge_corr_top=by_level(rows, "edge_corr", [top])[0],
             tex_gap_top=by_level(rows, "tex_gap", [top])[0],
             lp_signal_top=by_level(rows, "lp_signal", [top])[0],
             monotonic_rho=np.mean(rho),
             tm_acc_level0=tm[0], tm_acc_top=tm[-1],
             n_mid_levels=int(np.sum((tm[1:] > 0.2) & (tm[1:] < 0.8))))
    if ev is not None:
        hi = levels[-3:]
        acc = {v: np.mean([e["correct"] for e in ev if e["view"] == v and e["level"] in hi]) for v in ("native", "32px")}
        s.update(qwen_native_top3=acc["native"], qwen_32px_top3=acc["32px"],
                 qwen_gap=acc["32px"] - acc["native"],
                 qwen_mass_min=min(float(e["mass"]) for e in ev))
    for rule, (key, op, thr) in RULES.items():
        if key in s:
            s[f"pass_{rule}"] = "PASS" if (s[key] < thr if op == "<" else s[key] >= thr) else "FAIL"
    return {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in s.items()}


def save_summary(row):
    f = QC_OUT / "summary.csv"
    old = list(csv.DictReader(open(f))) if f.exists() else []
    old = [r for r in old if r["method"] != row["method"]] + [row]
    cols = list(dict.fromkeys(k for r in old for k in r))
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(old)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="+")
    for method in ap.parse_args().methods:
        out = QC_OUT / method
        out.mkdir(parents=True, exist_ok=True)
        rows, ev = score(method), load_eval(method)
        keys = ["file", "scene", "letter", "seed", "level", "param", "lp_corr", "lp_signal", "edge_corr",
                "tex_gap", "hp_drift", "tm_correct", "tm_margin"]
        with open(out / "metrics.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
        contact_sheet(rows, method, out / "sheet.png")
        metric_charts(rows, ev, method, out / "metrics.png")
        s = summary(rows, ev, method)
        save_summary(s)
        print(" ".join(f"{k}={v}" for k, v in s.items()))


if __name__ == "__main__":
    main()
