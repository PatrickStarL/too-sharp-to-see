"""Generate the shared letter-free base scenes (3 scenes x 2 seeds) for one model.

Methods that start from a base (overlay, inpainting) use these, so they differ only in how the
letter is hidden. Existing files are skipped.
Usage: python gen_bases.py --model sd15
Writes data/f2/bases/<model>/<scene>_k<seed>.png
"""
import argparse
import time

from common import DATA, SCENES, SEEDS, base_rel, base_seed
from models import MODELS, generate, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sd15", choices=list(MODELS))
    model = ap.parse_args().model
    jobs = [(s, k) for s in SCENES for k in SEEDS if not (DATA / base_rel(model, s, k)).exists()]
    print(f"{len(jobs)} base images to generate -> {DATA / 'bases' / model}")
    if not jobs:
        return
    (DATA / "bases" / model).mkdir(parents=True, exist_ok=True)
    pipe = load(model, "txt2img")
    t0 = time.time()
    for scene, k in jobs:
        generate(pipe, SCENES[scene], base_seed(scene, k)).save(DATA / base_rel(model, scene, k))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
