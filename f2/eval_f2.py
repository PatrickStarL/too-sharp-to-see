"""4-way letter choice with Qwen2-VL-2B on F2 methods, at the native view and a 32 px view.

Both views are 448 x 448 (256 visual tokens); the 32 px view is downscaled then upscaled back,
so only frequency content changes. The 4 options are letters (target + 3 distractors, fixed per
image via common.options_for) and the model answers with the letter itself. We read the next-token
probabilities of all 10 letters (lpA..lpX) and pick the best of the 4 options.
  mass    total probability of the 4 option letters (should be >= 0.9: the model is answering)
  mass10  total probability of all 10 letters
Bias calibration (subtract the per-letter mean from level-0 images) is done in qc_report.py.

Usage:
  python eval_f2.py --sanity                 clean black letters on white; must reach >= 95%, mass >= 0.9
  python eval_f2.py overlay_sd15 [more ...]  writes f2/out/<name>/eval_qwen2vl2b.csv
"""
import argparse
import csv
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from common import DATA, LETTERS, QC_OUT, SANITY_OUT, SIZE, image_name, letter_mask, load_rgb, options_for, read_meta

MODEL, TAG = "Qwen/Qwen2-VL-2B-Instruct", "qwen2vl2b"
NATIVE = 448
VIEWS = {"native": None, "32px": 32}
PROMPT = ("This image may contain a large capital letter formed by the overall pattern of the scene. "
          "Which letter is it? Options: {}. Answer with one letter only.")


def view(img, px):
    base = img.resize((NATIVE, NATIVE), Image.LANCZOS)
    return base if px is None else base.resize((px, px), Image.BOX).resize((NATIVE, NATIVE), Image.BILINEAR)


class Qwen:
    def __init__(self):
        self.proc = AutoProcessor.from_pretrained(MODEL, min_pixels=NATIVE * NATIVE, max_pixels=NATIVE * NATIVE)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL, torch_dtype=torch.bfloat16).to("cuda").eval()
        ids = [self.proc.tokenizer.encode(L, add_special_tokens=False) for L in LETTERS]
        assert all(len(x) == 1 for x in ids) and len({x[0] for x in ids}) == len(LETTERS), ids
        self.ids = [x[0] for x in ids]

    @torch.no_grad()
    def ask(self, img, options):
        """Returns (log-prob of each of the 10 letters, mass of the 4 options, mass of 10 letters, n_tok)."""
        msgs = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": PROMPT.format(", ".join(options))}]}]
        text = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[img], return_tensors="pt").to("cuda")
        n_tok = int(inp["image_grid_thw"].prod().item() // 4)
        p = torch.softmax(self.model(**inp).logits[0, -1].float(), -1)[self.ids].cpu().numpy()
        mass4 = float(p[[LETTERS.index(o) for o in options]].sum())
        return np.log(p + 1e-12), mass4, float(p.sum()), n_tok


def pick(lp, options):
    """Best of the 4 option letters under log-probs lp (10 values)."""
    return max(options, key=lambda o: lp[LETTERS.index(o)])


def sanity(model):
    """Clean black letters on white, 3 sizes x 10 letters, both views."""
    rows = []
    for frac, cx in [(0.7, 0.5), (0.5, 0.4), (0.35, 0.6)]:
        for L in LETTERS:
            m = letter_mask(L, SIZE, frac=frac, center=(cx, 0.5))
            img = Image.fromarray(((1 - m) * 255).astype(np.uint8)).convert("RGB")
            opts, _ = options_for(f"clean_{L}_{frac}", L)
            for vname, px in VIEWS.items():
                lp, mass, mass10, _ = model.ask(view(img, px), opts)
                rows.append((vname, pick(lp, opts) == L, mass, mass10))
    lines = []
    for vname in VIEWS:
        sel = [r for r in rows if r[0] == vname]
        acc, mass = np.mean([r[1] for r in sel]), np.array([r[2] for r in sel])
        ok = acc >= 0.95 and np.median(mass) >= 0.9
        lines.append(f"[{'PASS' if ok else 'FAIL'}] clean letters, {vname:6s}  n={len(sel)}  acc={acc:.2f}  "
                     f"mass median={np.median(mass):.2f} min={mass.min():.2f}  "
                     f"mass10 median={np.median([r[3] for r in sel]):.2f}")
    QC_OUT.mkdir(parents=True, exist_ok=True)
    SANITY_OUT.mkdir(parents=True, exist_ok=True)
    (SANITY_OUT / f"sanity_{TAG}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="*")
    ap.add_argument("--sanity", action="store_true")
    args = ap.parse_args()
    model = Qwen()
    if args.sanity:
        sanity(model)
    for method in args.methods:
        rows, out, t0 = read_meta(DATA / method), [], time.time()
        for r in rows:
            opts, _ = options_for(image_name(r["scene"], r["letter"], r["seed"], r["level"]), r["letter"])
            img = load_rgb(r["path"])
            for vname, px in VIEWS.items():
                lp, mass, mass10, n_tok = model.ask(view(img, px), opts)
                out.append(dict(file=r["file"], scene=r["scene"], letter=r["letter"], seed=r["seed"],
                                level=r["level"], param=r["param"], view=vname, options="".join(opts),
                                pred=pick(lp, opts), n_tok=n_tok, mass=round(mass, 4), mass10=round(mass10, 4),
                                **{f"lp{L}": round(float(v), 4) for L, v in zip(LETTERS, lp)}))
        d = QC_OUT / method
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"eval_{TAG}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        ms = np.array([o["mass"] for o in out])
        print(f"{method}: {len(out)} passes in {time.time() - t0:.0f}s, option mass median {np.median(ms):.2f} "
              f"min {ms.min():.2f} -> {d / f'eval_{TAG}.csv'}")


if __name__ == "__main__":
    main()
