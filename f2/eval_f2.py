"""4-way letter choice with Qwen2-VL-2B on one F2 method, at the native view and a 32 px view.

Both views are 448 x 448 (256 visual tokens); the 32 px view is downscaled then upscaled back,
so only frequency content changes. Options are numbered 1-4 (letters would clash with the
answers) and fixed per image via common.options_for. The answer is read from the next-token
logits of "1".."4"; `mass` is their total probability (should be > 0.9).
Bias calibration is done later, in qc_report.py, from the level-0 images.

Usage: python eval_f2.py overlay_sd15 [more names ...]
Writes f2/out/<method>/eval_qwen2vl2b.csv
"""
import argparse
import csv
import time

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from common import DATA, QC_OUT, image_name, load_rgb, options_for, read_meta

MODEL, TAG = "Qwen/Qwen2-VL-2B-Instruct", "qwen2vl2b"
NATIVE = 448
VIEWS = {"native": None, "32px": 32}
PROMPT = ("This image may contain a large capital letter formed by the overall pattern of the scene. "
          "Which letter is it?\n{}\nAnswer with the number only.")


def view(img, px):
    base = img.resize((NATIVE, NATIVE), Image.LANCZOS)
    return base if px is None else base.resize((px, px), Image.BOX).resize((NATIVE, NATIVE), Image.BILINEAR)


class Qwen:
    def __init__(self):
        self.proc = AutoProcessor.from_pretrained(MODEL, min_pixels=NATIVE * NATIVE, max_pixels=NATIVE * NATIVE)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL, torch_dtype=torch.bfloat16).to("cuda").eval()
        ids = [self.proc.tokenizer.encode(str(i), add_special_tokens=False) for i in range(1, 5)]
        assert all(len(x) == 1 for x in ids) and len({x[0] for x in ids}) == 4, ids
        self.ids = [x[0] for x in ids]

    @torch.no_grad()
    def ask(self, img, options):
        q = PROMPT.format("\n".join(f"{i}. {o}" for i, o in enumerate(options, 1)))
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
        text = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[img], return_tensors="pt").to("cuda")
        n_tok = int(inp["image_grid_thw"].prod().item() // 4)
        p = torch.softmax(self.model(**inp).logits[0, -1].float(), -1)[self.ids]
        return torch.log(p).cpu().numpy(), float(p.sum()), n_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="+")
    args = ap.parse_args()
    model = Qwen()
    for method in args.methods:
        rows, out, t0 = read_meta(DATA / method), [], time.time()
        for r in rows:
            opts, ans = options_for(image_name(r["scene"], r["letter"], r["seed"], r["level"]), r["letter"])
            img = load_rgb(r["path"])
            for vname, px in VIEWS.items():
                lp, mass, n_tok = model.ask(view(img, px), opts)
                out.append(dict(file=r["file"], scene=r["scene"], letter=r["letter"], seed=r["seed"],
                                level=r["level"], param=r["param"], view=vname, answer=ans,
                                options="".join(opts), n_tok=n_tok, mass=round(mass, 4),
                                **{f"lp{i + 1}": round(float(v), 4) for i, v in enumerate(lp)}))
        d = QC_OUT / method
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"eval_{TAG}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        print(f"{method}: {len(out)} passes in {time.time() - t0:.0f}s -> {d / f'eval_{TAG}.csv'}")


if __name__ == "__main__":
    main()
