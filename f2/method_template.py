"""TEMPLATE for a new F2 method. Copy to method_<name>.py, fill in the three marked places, then:

  python method_<name>.py --model sd15
  python check_data.py <name>_sd15       # format must PASS
  python eval_f2.py <name>_sd15
  python qc_report.py <name>_sd15        # quality rules, pictures in out/<name>_sd15/

Rules (see f2/README.md): use run_grid; all 7 levels of a group use gen_seed(...); level 0 goes
through exactly the same processing as the other levels, only without a letter.
"""
import argparse

from common import SCENES, gen_seed, mask, method_name, run_grid  # noqa: F401  (mask: the letter shape)
from models import MODELS, generate, load

METHOD = "mymethod"                          # (1) lowercase, '-' allowed, no '_'
LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]  # (2) 7 increasing difficulty values; LEVELS[0] = no letter
PARAM_NAME = "strength"
USES_BASE = True                              # True: start from data/f2/bases/<model>/ (run gen_bases.py first)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sd15", choices=list(MODELS))
    model = ap.parse_args().model
    pipe = load(model, "inpaint")             # one of models.KINDS: txt2img, img2img, inpaint, controlnet, cn_img2img

    def make(scene, letter, seed, level, param, base):
        # (3) return one PIL image. Example for inpainting:
        #   m = Image.fromarray((mask(letter, blur=0.03) * 255).astype("uint8"))
        #   return generate(pipe, SCENES[scene], gen_seed(scene, letter, seed),
        #                   image=base, mask_image=m, strength=param)
        raise NotImplementedError

    run_grid(method_name(METHOD, model), make, LEVELS, PARAM_NAME, base_model=model if USES_BASE else None)


if __name__ == "__main__":
    main()
