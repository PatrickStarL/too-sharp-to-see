"""Reproduce SemVink's zoom-out effect on HC-Bench with Qwen2-VL-2B, as a 4-way choice.

For each hidden image (56 objects + 28 Latin words) the model chooses the hidden label among
the true one and 3 distractors from the same split (fixed seed). The answer is read from the
next-token logits over "A"-"D". Each image is shown at several viewing sizes (longest side),
either as a plain downscale (fewer tokens) or downscaled then upsampled back (same tokens as
native), so the zoom-out effect can be split into token count vs. frequency content.

Usage: python run_hcbench.py [--out out/hcbench]
"""
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

MODEL = "Qwen/Qwen2-VL-2B-Instruct"
NATIVE = 448                          # longest side for the "native" view (256-ish tokens)
SIZES = [448, 224, 128, 64, 32]       # longest side after zoom-out
OPTS = "ABCD"


def load_items(root):
    items = []
    for f in sorted((root / "object" / "hidden").glob("*.png")):
        items.append(dict(split="object", path=f, label=f.stem.replace("_", " ")))
    for f in sorted((root / "text" / "Latin").glob("*.png")):
        items.append(dict(split="latin", path=f, label=f.stem.replace("_", " ")))
    rng = np.random.default_rng(0)
    for it in items:
        pool = [x["label"] for x in items if x["split"] == it["split"] and x["label"] != it["label"]]
        opts = list(rng.choice(pool, 3, replace=False)) + [it["label"]]
        rng.shuffle(opts)
        it["options"], it["answer"] = opts, opts.index(it["label"])
    return items


def fit(img, side):
    w, h = img.size
    k = side / max(w, h)
    return img.resize((max(28, round(w * k)), max(28, round(h * k))), Image.BOX)


def views(img):
    base = fit(img.convert("RGB"), NATIVE)
    out = {}
    for s in SIZES:
        small = fit(base, s)
        out[("down", s)] = small                                   # fewer tokens
        out[("down-up", s)] = small.resize(base.size, Image.BILINEAR)  # same tokens as native
    return out


class Scorer:
    def __init__(self, device):
        self.device = device
        self.proc = AutoProcessor.from_pretrained(MODEL, min_pixels=56 * 56, max_pixels=NATIVE * NATIVE)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(device).eval()
        self.ids = [self.proc.tokenizer.encode(o, add_special_tokens=False)[0] for o in OPTS]

    @torch.no_grad()
    def choose(self, img, split, options):
        what = "word is written" if split == "latin" else "object or shape is depicted"
        q = (f"This image may contain a hidden {('word' if split == 'latin' else 'object')} that is visible only "
             f"when looking at the image as a whole. Which {what}?\n"
             + "\n".join(f"{o}. {t}" for o, t in zip(OPTS, options)) + "\nAnswer with the letter only.")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
        text = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[img], return_tensors="pt").to(self.device)
        n_tok = int(inp["image_grid_thw"].prod().item() // 4)
        lg = self.model(**inp).logits[0, -1, self.ids].float()
        return int(lg.argmax()), n_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "out" / "hcbench"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    root = Path(snapshot_download("JohnnyZeppelin/HC-Bench", repo_type="dataset", local_files_only=True))
    items = load_items(root)
    sc = Scorer("cuda" if torch.cuda.is_available() else "cpu")
    rows, t0 = [], time.time()
    for i, it in enumerate(items):
        for (mode, s), im in views(Image.open(it["path"])).items():
            pred, n_tok = sc.choose(im, it["split"], it["options"])
            rows.append(dict(split=it["split"], label=it["label"], mode=mode, size=s,
                             n_tok=n_tok, correct=int(pred == it["answer"])))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(items)} images [{time.time() - t0:.0f}s]")

    with open(out / "results_hcbench.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def acc(split, mode, s):
        sel = [r["correct"] for r in rows if r["split"] == split and r["mode"] == mode and r["size"] == s]
        return np.mean(sel), len(sel)

    summary = {}
    print(f"\nHC-Bench, Qwen2-VL-2B, 4-way choice (chance 0.25); {len(rows)} passes in {time.time() - t0:.0f}s")
    for split in ["object", "latin"]:
        print(f"[{split}]  size: " + "  ".join(f"{s:>4d}" for s in SIZES))
        for mode in ["down", "down-up"]:
            vals = [acc(split, mode, s)[0] for s in SIZES]
            toks = [next(r["n_tok"] for r in rows if r["split"] == split and r["mode"] == mode and r["size"] == s) for s in SIZES]
            summary[f"{split}/{mode}"] = dict(zip(SIZES, vals))
            print(f"  {mode:8s} acc: " + "  ".join(f"{v:4.2f}" for v in vals) + "   tokens: " + " ".join(map(str, toks)))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    x = np.arange(len(SIZES))
    for ax, split in zip(axes, ["object", "latin"]):
        for mode, mk, c in [("down", "o-", "tab:green"), ("down-up", "s--", "tab:blue")]:
            ax.plot(x, [acc(split, mode, s)[0] for s in SIZES], mk, c=c,
                    label={"down": "downscale (fewer tokens)", "down-up": "down then up (same tokens)"}[mode])
        ax.axhline(0.25, ls=":", c="gray", lw=1)
        ax.set_xticks(x, [str(s) for s in SIZES])
        ax.set(xlabel="viewing size, longest side (px)", title=f"HC-Bench {split} (n={acc(split, 'down', 448)[1]})", ylim=(0, 1.05))
    axes[0].set_ylabel("accuracy (4-way)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "hcbench.png", dpi=130)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
