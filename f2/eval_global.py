"""Qwen2.5-VL-3B on the graded set with whole-image attention in every vision layer (eval_f2.py is not edited).

As shipped, 28 of the 32 vision layers of Qwen2.5-VL-3B attend only within 112 x 112 px windows (see
demo/run_2x2_window.py). On the graded set 3B needs a stronger letter than 2B at 32 px (threshold level 4.9 vs
3.9). If the windows are part of the reason, 3B with whole-image attention everywhere should do better at 32 px.
Same prompt, options and views as eval_f2.py (native and 32 px, both 448 px = 256 tokens).
  python eval_global.py --sanity land2-qsc1024_sdxl   # GPU: eval_qwen25vl3b_glob.csv, sanity_qwen25vl3b_glob.txt
  python eval_global.py analyze [land2-qsc1024_sdxl]  # CPU: as shipped vs whole-image, per level and pooled
                                                      #      -> out/e2/report_global_<name>.txt
The model was never trained this way: the clean-letter check (--sanity) must still pass.
"""
import sys

import numpy as np

TAG, SHIPPED = "qwen25vl3b_glob", "qwen25vl3b"
NAME = "land2-qsc1024_sdxl"


def run():
    import eval_f2
    from transformers import Qwen2_5_VLForConditionalGeneration

    eval_f2.MODEL, eval_f2.TAG = "Qwen/Qwen2.5-VL-3B-Instruct", TAG
    eval_f2.Qwen2VLForConditionalGeneration = Qwen2_5_VLForConditionalGeneration   # looked up by eval_f2.Qwen

    class Whole(eval_f2.Qwen):
        def __init__(self):
            super().__init__()
            vis = next(m for m in self.model.modules() if hasattr(m, "fullatt_block_indexes") and hasattr(m, "blocks"))
            print(f"vision layers {len(vis.blocks)}; whole-image attention as shipped in {vis.fullatt_block_indexes}, "
                  "now in all", flush=True)
            vis.fullatt_block_indexes = list(range(len(vis.blocks)))

    eval_f2.Qwen = Whole   # eval_f2.main builds Qwen()
    eval_f2.main()


def analyze(name):
    import coco_screen as cs
    from common import QC_OUT
    from scipy.stats import binomtest

    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    acc = {}
    for label, tag in [("shipped", SHIPPED + "_e2"), ("shipped", SHIPPED), ("whole", TAG)]:
        if label in acc:
            continue
        ev = cs.load_eval(name, tag)
        if ev:
            acc[label] = {(e["file"], e["view"]): e["correct"] for e in ev if e["view"] in ("native", "32px")}
            acc[label + "_lvl"] = {e["file"]: e["level"] for e in ev}
    if "whole" not in acc or "shipped" not in acc:
        raise SystemExit(f"need eval_{SHIPPED}[_e2].csv and eval_{TAG}.csv for {name}")
    lvl = acc["whole_lvl"]
    say(f"{name}: Qwen2.5-VL-3B as shipped (windows) vs whole-image attention in all layers; 4-way, calibrated per "
        "view on level 0")
    say(f"{'level':>5s} {'native':>8s} {'native-whole':>13s} {'32px':>8s} {'32px-whole':>11s}")
    for L in sorted(set(lvl.values())):
        fs = [f for f, l in lvl.items() if l == L]
        say(f"{L:5d} " + " ".join(f"{np.mean([acc[k][(f, v)] for f in fs]):{w}.2f}"
                                  for v, k, w in [("native", "shipped", 8), ("native", "whole", 13),
                                                  ("32px", "shipped", 8), ("32px", "whole", 11)]))
    pool = [f for f, l in lvl.items() if l in (3, 4, 5)]
    say(f"\nlevels 3+4+5 pooled (n = {len(pool)}), whole - shipped on the same images (McNemar):")
    for v in ("native", "32px"):
        x = np.array([acc["shipped"][(f, v)] for f in pool])
        y = np.array([acc["whole"][(f, v)] for f in pool])
        n10, n01 = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
        p = binomtest(n01, n10 + n01).pvalue if n10 + n01 else 1.0
        say(f"  {v:6s}  shipped {x.mean():.2f}  whole {y.mean():.2f}  diff {y.mean() - x.mean():+.2f}   "
            f"(only whole right {n01}, only shipped right {n10}, p = {p:.2g})")
    say("thresholds: python squint_stats.py threshold (the '3B whole' rows)")
    out = QC_OUT / "e2"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"report_global_{name}.txt").write_text("\n".join(lines) + "\n")
    print(out / f"report_global_{name}.txt")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "analyze":
        analyze(sys.argv[2] if len(sys.argv) > 2 else NAME)
    else:
        run()
