"""Compare Qwen2-VL-2B (results.csv) with the Claude blind test (blind2/).

Scores blind2/answers_{native,coarse}.json against blind2/key.json and plots
hidden-letter accuracy vs strength for both observers at 224 px and 16 px.
Usage: python plot_comparison.py [out_dir]
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse(ans):
    """'M? (medium)' -> 'M', 'none? ...' -> 'none'."""
    a = ans.strip()
    return "none" if a.lower().startswith("none") else a[0]


def claude_acc(blind_dir, view):
    key = json.loads((blind_dir / "key.json").read_text())
    ans = json.loads((blind_dir / f"answers_{view}.json").read_text())
    by_s = {}
    for k, v in key.items():
        if v["kind"] != "hidden" or v["strength"] == 0.0:
            continue
        by_s.setdefault(v["strength"], []).append(parse(ans[k]) == v["answer"])
    return {s: (np.mean(x), len(x)) for s, x in sorted(by_s.items())}


def qwen_acc(csv_path, scale):
    rows = [r for r in csv.DictReader(open(csv_path)) if r["task"] == "hidden" and r["scale"] == str(scale)]
    out = {}
    for s in sorted({float(r["strength"]) for r in rows}):
        sel = [r["pred"] == r["target"] for r in rows if float(r["strength"]) == s]
        out[s] = (np.mean(sel), len(sel))
    return out


def main(out):
    q224, q16 = qwen_acc(out / "results.csv", 224), qwen_acc(out / "results.csv", 16)
    c224, c16 = claude_acc(out / "blind2", "native"), claude_acc(out / "blind2", "coarse")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(list(q224), [v[0] for v in q224.values()], "o-", c="tab:blue", label="Qwen2-VL-2B, view 224px")
    ax.plot(list(q16), [v[0] for v in q16.values()], "o--", c="tab:blue", alpha=0.6, label="Qwen2-VL-2B, view 16px")
    ax.plot(list(c224), [v[0] for v in c224.values()], "s-", c="tab:orange", label="Claude (blind), view 224px")
    ax.plot(list(c16), [v[0] for v in c16.values()], "s--", c="tab:orange", alpha=0.6, label="Claude (blind), view 16px")
    ax.axhline(0.1, ls=":", c="gray", lw=1, label="chance (10-way)")
    ax.set(xlabel="hidden-letter strength", ylabel="accuracy", ylim=(-0.03, 1.05),
           title="Hidden letter: small VLM vs large VLM\n(Qwen n=20/point, Claude n=3/point)")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "qwen_vs_claude.png", dpi=130)
    print("claude native", c224, "\nclaude coarse", c16)
    print(f"saved {out / 'qwen_vs_claude.png'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "out")
