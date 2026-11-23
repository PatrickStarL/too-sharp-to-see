"""Mini psychometric experiment: does a small VLM see low-frequency content?

For each stimulus we ask a 10-way forced choice ("which letter?") and read the
answer from the next-token logits over the 10 letter tokens, so there is no
free-text parsing. Each viewing scale is downsampled and then upsampled back
to 224 px, so the model always gets the same number of visual tokens and only
the frequency content changes.

Usage (GPU env):
    python run_vlm.py [--model Qwen/Qwen2-VL-2B-Instruct] [--seeds 2]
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
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from stimuli import LETTERS, hidden_letter, hybrid_letters, small_letter, view

SCALES = [224, 64, 32, 16]
STRENGTHS = [0.0, 0.02, 0.04, 0.08, 0.12, 0.2]
PROMPT = ("Look at the whole image. A single large capital letter may be formed by the "
          "image. Which letter is it? Answer with one letter from: " + ", ".join(LETTERS) + ".")
PROMPT_SMALL = "Which capital letter is written in this image? Answer with one letter from: " + ", ".join(LETTERS) + "."


class LetterScorer:
    def __init__(self, model_id, device):
        self.device = device
        self.proc = AutoProcessor.from_pretrained(model_id, min_pixels=224 * 224, max_pixels=224 * 224)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16).to(device).eval()
        tok = self.proc.tokenizer
        self.letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in LETTERS]
        assert len(set(self.letter_ids)) == len(LETTERS), "letter tokens collide"

    @torch.no_grad()
    def probs(self, img, prompt):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = self.proc(text=[text], images=[img], return_tensors="pt").to(self.device)
        logits = self.model(**inputs).logits[0, -1, self.letter_ids].float()
        return torch.softmax(logits, -1).cpu().numpy()


def seen_at(img, px):
    """What the model gets when 'stepping back' to px: blur by down+up sampling."""
    return view(img, px).resize((224, 224), Image.BILINEAR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default=str(Path(__file__).parent / "out"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} " + (torch.cuda.get_device_name(0) if device == "cuda" else ""))
    t0 = time.time()
    scorer = LetterScorer(args.model, device)
    print(f"model loaded in {time.time() - t0:.0f}s")

    rows = []
    t0 = time.time()
    # 1) hidden letter: accuracy vs strength x viewing scale
    for s in STRENGTHS:
        for seed in range(args.seeds):
            for li, L in enumerate(LETTERS):
                img = hidden_letter(L, s, seed=seed * 100 + li)
                for px in SCALES:
                    p = scorer.probs(seen_at(img, px), PROMPT)
                    rows.append(dict(task="hidden", strength=s, scale=px, target=L,
                                     pred=LETTERS[int(p.argmax())], p_target=float(p[li])))
        acc = np.mean([r["pred"] == r["target"] for r in rows if r["task"] == "hidden" and r["strength"] == s])
        print(f"  hidden strength={s:<5} acc(all scales)={acc:.2f}  [{time.time() - t0:.0f}s]")

    # 2) control: small clean letter (fine detail) -> downscaling should hurt
    for seed in range(args.seeds):
        for li, L in enumerate(LETTERS):
            img = small_letter(L, seed=seed * 100 + li)
            for px in SCALES:
                p = scorer.probs(seen_at(img, px), PROMPT_SMALL)
                rows.append(dict(task="small", strength="", scale=px, target=L,
                                 pred=LETTERS[int(p.argmax())], p_target=float(p[li])))

    # 3) hybrid: which layer does the model report? (low letter vs high letter)
    rng = np.random.default_rng(0)
    for _ in range(10 * args.seeds):
        lo, hi = rng.choice(len(LETTERS), 2, replace=False)
        img = hybrid_letters(LETTERS[lo], LETTERS[hi])
        for px in SCALES:
            p = scorer.probs(seen_at(img, px), PROMPT)
            pred = LETTERS[int(p.argmax())]
            rows.append(dict(task="hybrid", strength="", scale=px, target=LETTERS[lo],
                             pred=pred, p_target=float(p[lo]),
                             hybrid_choice="low" if pred == LETTERS[lo] else "high" if pred == LETTERS[hi] else "other"))
    print(f"done {len(rows)} trials in {time.time() - t0:.0f}s")

    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "strength", "scale", "target", "pred", "p_target", "hybrid_choice"])
        w.writeheader()
        w.writerows(rows)
    plot(rows, out / "psychometric.png", args.model)
    save_examples(out / "examples.png")


def acc(rows, **kw):
    sel = [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    return np.mean([r["pred"] == r["target"] for r in sel]) if sel else np.nan


def plot(rows, path, model_id):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax = axes[0]
    for px in SCALES:
        ax.plot(STRENGTHS, [acc(rows, task="hidden", strength=s, scale=px) for s in STRENGTHS], "o-", label=f"view {px}px")
    ax.axhline(1 / len(LETTERS), ls="--", c="gray", lw=1, label="chance")
    ax.set(xlabel="hidden-letter strength", ylabel="accuracy", title="Hidden letter (low-freq content)", ylim=(0, 1.05))
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(SCALES, [acc(rows, task="hidden", strength=0.12, scale=px) for px in SCALES], "o-", label="hidden (s=0.12)")
    ax.plot(SCALES, [acc(rows, task="small", scale=px) for px in SCALES], "s-", label="small letter (detail)")
    ax.axhline(1 / len(LETTERS), ls="--", c="gray", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(SCALES, [str(s) for s in SCALES])
    ax.invert_xaxis()
    ax.set(xlabel="viewing scale (px), coarser →", ylabel="accuracy", title="Zoom-out helps one, hurts the other", ylim=(0, 1.05))
    ax.legend(fontsize=8)

    ax = axes[2]
    hyb = [r for r in rows if r["task"] == "hybrid"]
    for choice, mk in [("high", "o-"), ("low", "s-"), ("other", "x--")]:
        frac = [np.mean([r["hybrid_choice"] == choice for r in hyb if r["scale"] == px]) for px in SCALES]
        ax.plot(SCALES, frac, mk, label=f"reports {choice}-freq letter")
    ax.set_xscale("log", base=2)
    ax.set_xticks(SCALES, [str(s) for s in SCALES])
    ax.invert_xaxis()
    ax.set(xlabel="viewing scale (px), coarser →", ylabel="fraction", title="Hybrid image: which layer is read?", ylim=(0, 1.05))
    ax.legend(fontsize=8)
    fig.suptitle(model_id, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"saved {path}")


def save_examples(path):
    imgs = [hidden_letter("R", s, seed=0) for s in [0.04, 0.12, 0.2]] + [hybrid_letters("O", "X"), small_letter("M")]
    names = ["hidden s=0.04", "hidden s=0.12", "hidden s=0.20", "hybrid O/X", "small M"]
    fig, axes = plt.subplots(len(imgs), len(SCALES), figsize=(2 * len(SCALES), 2 * len(imgs)))
    for r, (img, n) in enumerate(zip(imgs, names)):
        for c, px in enumerate(SCALES):
            axes[r, c].imshow(seen_at(img, px))
            axes[r, c].set_xticks([]), axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(f"view {px}px", fontsize=8)
        axes[r, 0].set_ylabel(n, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
