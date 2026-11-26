"""Diagnostic: when Qwen fails on overlay images, is it the letter itself or the scene?

Puts the same blurred letter on a plain gray background (no scene) at the overlay amplitudes, with
the overlay blur (0.03 of the image size) and a sharper one (0.01), and asks Qwen the same 4-way
question at the native and 32 px views. Prints accuracy per level next to overlay_sd15 per scene.

Outputs in f2/out/diag/: gray-blur<b>/eval_qwen2vl2b.csv, gray_sheet.png (letter R, all levels).
Usage: python diag_letter_only.py
"""
import csv

import numpy as np
from PIL import Image

import qc_report
from common import LETTERS, QC_OUT, SYMBOLS, image_name, mask, options_for
from eval_f2 import TAG, VIEWS, Qwen, pick, view
from method_overlay import AMPS

BLURS = [0.03, 0.01]
OUT = QC_OUT / "diag"


def gray_letter(letter, amp, blur):
    m = mask(letter, blur=blur)
    x = 0.5 - 2 * amp * (m - m.mean())
    return Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8)).convert("RGB")


def run(model, blur):
    rows = []
    for L in LETTERS:
        for level, amp in enumerate(AMPS):
            opts, _ = options_for(image_name("gray", L, 0, level), L)
            img = gray_letter(L, amp, blur)
            for vname, px in VIEWS.items():
                lp, mass, _, _ = model.ask(view(img, px), opts)
                rows.append(dict(scene="gray", letter=L, level=level, param=amp, view=vname, options="".join(opts),
                                 pred=pick(lp, opts), mass=round(mass, 4),
                                 **{f"lp{k}": round(float(v), 4) for k, v in zip(SYMBOLS, lp)}))
    d = OUT / f"gray-blur{blur:g}"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"eval_{TAG}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return f"diag/gray-blur{blur:g}"


def by_level(ev, view_name, key, scene=None):
    return [np.mean([e[key] for e in ev if e["view"] == view_name and e["level"] == lv
                     and (scene is None or e["scene"] == scene)]) for lv in range(len(AMPS))]


def sheet(path):
    T = 160
    rows = [(b, px) for b in BLURS for px in VIEWS.values()]
    G = Image.new("RGB", (len(AMPS) * (T + 6), len(rows) * (T + 6)), "white")
    for r, (b, px) in enumerate(rows):
        for c, amp in enumerate(AMPS):
            G.paste(view(gray_letter("R", amp, b), px).resize((T, T)), (c * (T + 6), r * (T + 6)))
    G.save(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = Qwen()
    names = [run(model, b) for b in BLURS]
    sheet(OUT / "gray_sheet.png")
    print("levels:        " + " ".join(f"{a:5g}" for a in AMPS) + "   (amp)")
    for name in names:
        ev = qc_report.load_eval(name)
        for v in VIEWS:
            print(f"{name.split('/')[1]:15s} {v:6s} " + " ".join(f"{x:5.2f}" for x in by_level(ev, v, "correct")))
    ev = qc_report.load_eval("overlay_sd15")
    for s in ("forest", "village", "snow"):
        for v in VIEWS:
            print(f"overlay {s:7s} {v:6s} " + " ".join(f"{x:5.2f}" for x in by_level(ev, v, "correct", s)))
    print("(4-way, chance 0.25, bias-calibrated; gray: 10 letters per cell, overlay: 6 images per cell)")


if __name__ == "__main__":
    main()
