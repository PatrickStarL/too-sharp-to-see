"""Register the old ControlNet sweep (SD1.5 + QR Code Monster v2, made by demo/gen_controlnet.py)
as method 'controlnet-v0_sd15', so it is scored with the same tools as the new methods.
No images are copied; meta.csv points at the original files.

It is a legacy reference and does NOT meet the pilot spec: only forest and village (with their own
prompts), and 7 of its 12 scales are used as levels. check_data.py will report the missing scene.
Usage: python import_controlnet_sweep.py [--src E:/824_data/controlnet_sweep]
"""
import argparse
from pathlib import Path

from common import DATA, PILOT_LETTERS, SEEDS, check_name, image_name, write_meta

NAME = check_name("controlnet-v0_sd15")
LEVEL_SCALES = [0.0, 0.8, 1.0, 1.2, 1.4, 1.7, 2.0]
SCENE_IDX = {"forest": 0, "village": 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="E:/824_data/controlnet_sweep")
    src = Path(ap.parse_args().src)
    rows = []
    for scene, si in SCENE_IDX.items():
        for k in SEEDS:
            for L in PILOT_LETTERS:
                for level, s in enumerate(LEVEL_SCALES):
                    f = src / f"scene{si}_{L}_k{k}_s{s:.1f}.png"
                    if not f.exists():
                        raise FileNotFoundError(f)
                    rows.append(dict(file=str(f), method=NAME, scene=scene, letter=L, seed=k, level=level,
                                     param=s, param_name="cn_scale",
                                     base=str(src / f"scene{si}_{L}_k{k}_s0.0.png")))
    write_meta(rows, DATA / NAME)
    print(f"registered {len(rows)} images -> {DATA / NAME / 'meta.csv'}  (example key: {image_name('forest', 'A', 0, 0)})")


if __name__ == "__main__":
    main()
