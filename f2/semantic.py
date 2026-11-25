"""Semantic camouflage score: does the inside of the hidden letter still look like the scene?

The pixel metrics (visibility.py) say how much letter is in the image (lp_signal, tm_margin) and
whether the texture inside it differs (tex_gap). This adds the semantic level, with CLIP:

  Crops of CROP px are taken on a fixed grid, "inside" where >= 70% of the crop is letter and
  "outside" where <= 2% is. Each crop is embedded with CLIP and compared with the scene's own
  generation prompt (common.SCENES).

  sem_in, sem_out  mean CLIP score (cosine x 100) of the inside / outside crops vs the scene prompt
  sem_gap          (sem_out - sem_in) minus the same for the group's level-0 image.
                   ~0: inside the letter is as much "forest" as everywhere else (camouflaged).
                   > 0: the letter region lost the scene's meaning (e.g. it became a black patch).
  feat_gap         cos(mean inside embedding, mean outside embedding), level 0 minus this image.
                   The same question without a text prompt: does the inside look like the outside?

Both gaps are relative to level 0 because some crop positions are less scene-like than others even
without a letter. Like tex_gap, low = camouflaged.

Note: CLIP never sees the whole image or the letter here, only small crops, and is never asked about
letters, so the score does not reuse what the VLM under test is asked to do.

Usage: python semantic.py <method> [<method> ...]   -> out/<method>/semantic.csv
"""
import argparse
import csv

import numpy as np
import torch
from PIL import Image

from common import DATA, QC_OUT, SCENES, SIZE, load_rgb, mask, read_meta

CLIP_ID = "openai/clip-vit-base-patch16"
CROP = 64          # px of the 512 px image: smaller than a letter stroke (~75 px wide)
STRIDE = 32
IN_FRAC, OUT_FRAC = 0.7, 0.02
N_OUT = 32         # outside crops are plentiful; keep an evenly spaced subset


def crop_boxes(letter):
    """Fixed inside/outside crop boxes for one letter (the same for every image of that letter)."""
    m = mask(letter, blur=0.0) > 0.5
    boxes_in, boxes_out = [], []
    for y in range(0, SIZE - CROP + 1, STRIDE):
        for x in range(0, SIZE - CROP + 1, STRIDE):
            f = m[y:y + CROP, x:x + CROP].mean()
            if f >= IN_FRAC:
                boxes_in.append((x, y, x + CROP, y + CROP))
            elif f <= OUT_FRAC:
                boxes_out.append((x, y, x + CROP, y + CROP))
    keep = np.linspace(0, len(boxes_out) - 1, min(N_OUT, len(boxes_out))).round().astype(int)
    return boxes_in, [boxes_out[i] for i in keep]


class Clip:
    def __init__(self):
        from transformers import CLIPModel, CLIPProcessor
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(CLIP_ID).to(self.dev).eval()
        self.proc = CLIPProcessor.from_pretrained(CLIP_ID)
        self.text = {}

    @torch.no_grad()
    def text_emb(self, scene):
        if scene not in self.text:
            t = self.proc(text=[SCENES[scene]], return_tensors="pt", padding=True, truncation=True).to(self.dev)
            e = self.model.get_text_features(**t)[0]
            self.text[scene] = e / e.norm()
        return self.text[scene]

    @torch.no_grad()
    def image_emb(self, crops):
        x = self.proc(images=crops, return_tensors="pt").to(self.dev)
        e = self.model.get_image_features(**x)
        return e / e.norm(dim=-1, keepdim=True)


def raw_scores(clip, img, scene, boxes):
    bi, bo = boxes
    e = clip.image_emb([img.crop(b) for b in bi + bo])
    ei, eo = e[:len(bi)], e[len(bi):]
    t = clip.text_emb(scene)
    mi, mo = ei.mean(0), eo.mean(0)
    return dict(sem_in=100 * float((ei @ t).mean()), sem_out=100 * float((eo @ t).mean()),
                in_out=float(mi @ mo / (mi.norm() * mo.norm())))


def score(clip, method):
    rows = read_meta(DATA / method)
    boxes, raw = {}, {}
    for r in rows:
        if r["letter"] not in boxes:
            boxes[r["letter"]] = crop_boxes(r["letter"])
        raw[r["file"]] = raw_scores(clip, load_rgb(r["path"]), r["scene"], boxes[r["letter"]])
    refs = {(r["scene"], r["letter"], r["seed"]): raw[r["file"]] for r in rows if r["level"] == 0}
    out = []
    for r in rows:
        s, ref = raw[r["file"]], refs[(r["scene"], r["letter"], r["seed"])]
        out.append(dict(file=r["file"], scene=r["scene"], letter=r["letter"], seed=r["seed"], level=r["level"],
                        param=r["param"], sem_in=round(s["sem_in"], 3), sem_out=round(s["sem_out"], 3),
                        sem_gap=round((s["sem_out"] - s["sem_in"]) - (ref["sem_out"] - ref["sem_in"]), 3),
                        feat_gap=round(ref["in_out"] - s["in_out"], 4)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="+")
    args = ap.parse_args()
    clip = Clip()
    for method in args.methods:
        rows = score(clip, method)
        d = QC_OUT / method
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "semantic.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        top = [r for r in rows if r["level"] == max(x["level"] for x in rows)]
        print(f"{method}: {len(rows)} images, top level sem_gap median {np.median([r['sem_gap'] for r in top]):.2f}"
              f"  feat_gap median {np.median([r['feat_gap'] for r in top]):.3f} -> {d / 'semantic.csv'}", flush=True)


if __name__ == "__main__":
    main()
