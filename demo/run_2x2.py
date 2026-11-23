"""E2a: token count x frequency content, on procedural hidden letters (Qwen2-VL-2B).

Qwen2-VL uses 28 px per visual token, so 448 px -> 256 tokens and 112 px -> 16 tokens.
  A  448 px, full spectrum                 (256 tokens, texture present)
  B  448 px, Gaussian low-pass             (256 tokens, texture removed)   <- demo condition
  C  112 px, low-pass then downsample      (16 tokens,  texture removed)   <- SemVink-style zoom-out
  D  112 px, nearest downsample            (16 tokens,  texture kept: one pixel per 4-px noise cell)
Note: the noise cells are 4 px and grid-aligned, so a plain 4x BOX downsample would average each
cell to itself and KEEP the texture; low-pass conditions therefore use an explicit Gaussian filter.
Frequency hypothesis: B, C succeed; A, D fail.  Token-count hypothesis: C, D succeed; A, B fail.

Reads answers from the next-token logits over 10 letters. Reports raw accuracy and
bias-calibrated accuracy (log-prior from strength-0 images, per condition, subtracted).
Usage: python run_2x2.py [--seeds 3] [--out out/2x2]
"""
import argparse
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from stimuli import LETTERS, hidden_letter

MODEL = "Qwen/Qwen2-VL-2B-Instruct"
STRENGTHS = [0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.30]
LP_SIGMA = 4.0  # px at 448; removes the 4-px binary texture (fundamental 1/8 cyc/px), keeps the letter


def lowpass(im, sigma=LP_SIGMA):
    a = np.asarray(im.convert("L"), dtype=np.float32)
    return Image.fromarray(np.clip(gaussian_filter(a, sigma), 0, 255).astype(np.uint8), "L").convert("RGB")


CONDS = {
    "A: 448 full": lambda im: im,
    "B: 448 low-pass": lambda im: lowpass(im),
    "C: 112 low-pass": lambda im: lowpass(im).resize((112, 112), Image.BOX),
    "D: 112 full": lambda im: im.resize((112, 112), Image.NEAREST),
}
PROMPT = ("Look at the whole image. A single large capital letter may be formed by the "
          "image. Which letter is it? Answer with one letter from: " + ", ".join(LETTERS) + ".")


def hf_fraction(img):
    """Share of pixel variance at scales finer than 1/56 of the image width (same relative scale for all sizes)."""
    a = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    hp = a - gaussian_filter(a, sigma=a.shape[0] / 56)
    return float(hp.var() / max(a.var(), 1e-8))


class Scorer:
    def __init__(self, device):
        self.device = device
        self.proc = AutoProcessor.from_pretrained(MODEL, min_pixels=56 * 56, max_pixels=448 * 448)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(device).eval()
        tok = self.proc.tokenizer
        self.ids = [tok.encode(l, add_special_tokens=False)[0] for l in LETTERS]
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        self.text = self.proc.apply_chat_template(msgs, add_generation_prompt=True)

    @torch.no_grad()
    def logp(self, img):
        inp = self.proc(text=[self.text], images=[img], return_tensors="pt").to(self.device)
        n_tok = int(inp["image_grid_thw"].prod().item() // 4)
        lg = self.model(**inp).logits[0, -1, self.ids].float()
        return torch.log_softmax(lg, -1).cpu().numpy(), n_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=str(Path(__file__).parent / "out" / "2x2"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sc = Scorer("cuda" if torch.cuda.is_available() else "cpu")
    rows, t0 = [], time.time()
    for s in STRENGTHS:
        for seed in range(args.seeds):
            for li, L in enumerate(LETTERS):
                base = hidden_letter(L, s, size=448, seed=1000 + seed * 100 + li, cell=4)
                for cname, f in CONDS.items():
                    im = f(base)
                    lp, n_tok = sc.logp(im)
                    rows.append(dict(cond=cname, strength=s, target=li, n_tok=n_tok,
                                     hf=hf_fraction(im), **{f"lp{k}": float(v) for k, v in enumerate(lp)}))
        print(f"  strength {s:.2f} done [{time.time() - t0:.0f}s]")

    # bias calibration: per-condition mean log-prob on strength-0 images
    prior = {c: np.mean([[r[f"lp{k}"] for k in range(10)] for r in rows if r["cond"] == c and r["strength"] == 0.0], 0)
             for c in CONDS}
    for r in rows:
        lp = np.array([r[f"lp{k}"] for k in range(10)])
        r["pred_raw"] = int(lp.argmax())
        r["pred_cal"] = int((lp - prior[r["cond"]]).argmax())

    with open(out / "results_2x2.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def acc(c, s, key):
        sel = [r for r in rows if r["cond"] == c and r["strength"] == s]
        return np.mean([r[key] == r["target"] for r in sel])

    print("\ncondition        tokens  HF-energy  | calibrated accuracy by strength " + " ".join(f"{s:.2f}" for s in STRENGTHS))
    for c in CONDS:
        sel = [r for r in rows if r["cond"] == c]
        print(f"{c:16s} {sel[0]['n_tok']:6d}  {np.mean([r['hf'] for r in sel]):9.3f}  | "
              + " ".join(f"{acc(c, s, 'pred_cal'):4.2f}" for s in STRENGTHS))
    print("raw (uncalibrated) at s=0.20: " + ", ".join(f"{c.split(':')[0]}={acc(c, 0.20, 'pred_raw'):.2f}" for c in CONDS))
    print(f"total {len(rows)} forward passes in {time.time() - t0:.0f}s")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
    styles = {"A": ("tab:gray", "o-"), "B": ("tab:blue", "s-"), "C": ("tab:green", "^-"), "D": ("tab:red", "v--")}
    for c in CONDS:
        col, mk = styles[c[0]]
        axes[0].plot(STRENGTHS, [acc(c, s, "pred_cal") for s in STRENGTHS], mk, c=col, label=c)
    axes[0].axhline(0.1, ls=":", c="gray", lw=1)
    axes[0].set(xlabel="hidden-signal strength", ylabel="accuracy (bias-calibrated)", ylim=(-0.03, 1.05),
                title="Qwen2-VL-2B: token count x frequency content")
    axes[0].legend(fontsize=8)
    s_ref = 0.20
    m = np.array([[acc("A: 448 full", s_ref, "pred_cal"), acc("B: 448 low-pass", s_ref, "pred_cal")],
                  [acc("D: 112 full", s_ref, "pred_cal"), acc("C: 112 low-pass", s_ref, "pred_cal")]])
    im = axes[1].imshow(m, vmin=0, vmax=1, cmap="viridis")
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", color="w" if m[i, j] < 0.6 else "k", fontsize=12)
    axes[1].set_xticks([0, 1], ["full spectrum", "low-pass"])
    axes[1].set_yticks([0, 1], ["256 tokens\n(448 px)", "16 tokens\n(112 px)"])
    axes[1].set_title(f"accuracy at strength {s_ref}")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "2x2.png", dpi=130)

    ex = hidden_letter("R", 0.20, size=448, seed=0, cell=4)
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.8))
    for ax, (c, f) in zip(axes, CONDS.items()):
        ax.imshow(f(ex).resize((448, 448), Image.NEAREST))
        ax.set_title(c, fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out / "2x2_examples.png", dpi=100)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
