import argparse
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from common import (
    DATA,
    SIZE,
    SCENES,
    PILOT_LETTERS,
    SEEDS,
    gen_seed,
    mask,
    method_name,
    run_grid,
    base_rel,
    load_rgb,
)

from models import generate, load
from visibility import metrics


METHOD = "inpaint-calibrated"
LEVELS = [0.0, 0.20, 0.32, 0.40, 0.48, 0.56, 1.0]
PARAM_NAME = "blend_alpha"

BLUR = 0.030

NEUTRAL_STRENGTH = 0.24
NEUTRAL_BLEND = 0.15

INPAINT_STRENGTH = 0.42

MAX_DARKEN = 0.44
LOCAL_DARKEN_LIMIT = 0.85

LOW_SIGMA = 12.0
DETAIL_SIGMA = 6.0

MODEL_LUMA_WEIGHT = 0.07
MODEL_DETAIL_WEIGHT = 0.12
DETAIL_BUDGET = 0.04

LUMA = np.array(
    [0.299, 0.587, 0.114],
    dtype=np.float32
)


def to_array(img):
    return np.asarray(
        img.convert("RGB"),
        dtype=np.float32
    ) / 255.0


def to_image(x):
    return Image.fromarray(
        np.rint(
            np.clip(x, 0.0, 1.0) * 255.0
        ).astype(np.uint8)
    )


def luminance(x):
    return x @ LUMA


def lowpass(x, sigma):
    if x.ndim == 3:
        return gaussian_filter(
            x,
            sigma=(sigma, sigma, 0)
        )

    return gaussian_filter(x, sigma=sigma)


def highpass(x, sigma):
    return x - lowpass(x, sigma)


def rms(x):
    return float(
        np.sqrt(np.mean(x ** 2))
    )


def replace_luminance(rgb, target_y):
    target_y = np.clip(
        target_y, 0.0, 1.0
    )

    y = luminance(rgb)

    chroma = rgb - y[..., None]

    upper = np.where(
        chroma > 0,
        (1.0 - target_y[..., None])
        / np.maximum(chroma, 1e-8),
        np.inf
    )

    lower = np.where(
        chroma < 0,
        target_y[..., None]
        / np.maximum(-chroma, 1e-8),
        np.inf
    )

    scale = np.minimum(
        1.0,
        np.minimum(
            upper.min(axis=-1),
            lower.min(axis=-1)
        )
    )

    scale = np.clip(scale, 0.0, 1.0)

    result = (
        target_y[..., None]
        + chroma * scale[..., None]
    )

    return np.clip(result, 0.0, 1.0)


def letter_masks(letter):
    soft = mask(
        letter,
        blur=BLUR
    ).astype(np.float32)

    soft = np.clip(soft, 0.0, 1.0)

    soft /= max(
        float(soft.max()),
        1e-8
    )

    hard = (
        (soft > 0.03).astype(np.uint8)
        * 255
    )

    return soft, Image.fromarray(hard)


def neutral_reference(pipe, base, scene, seed):
    full_mask = Image.new(
        "L",
        base.size,
        color=255
    )

    neutral = generate(
        pipe,
        SCENES[scene],
        seed,
        image=base,
        mask_image=full_mask,
        strength=NEUTRAL_STRENGTH
    )

    x = to_array(base)
    z = to_array(neutral)

    result = (
        (1.0 - NEUTRAL_BLEND) * x
        + NEUTRAL_BLEND * z
    )

    return to_array(to_image(result))


def make_guidance(reference, soft):
    y = luminance(reference)

    local_y = lowpass(
        y,
        LOW_SIGMA
    )

    darken = soft * np.minimum(
        MAX_DARKEN,
        LOCAL_DARKEN_LIMIT * local_y
    )

    target_y = np.clip(
        y - darken,
        0.0,
        1.0
    )

    guided = replace_luminance(
        reference,
        target_y
    )

    return guided, darken


def bounded_model_detail(
    reference,
    generated,
    soft
):
    residual = generated - reference

    detail = highpass(
        residual,
        DETAIL_SIGMA
    )

    detail *= soft[..., None]

    detail *= MODEL_DETAIL_WEIGHT

    reference_hp = highpass(
        luminance(reference),
        2.0
    )

    detail_hp = highpass(
        luminance(detail),
        2.0
    )

    budget = (
        DETAIL_BUDGET
        * rms(reference_hp)
    )

    scale = min(
        1.0,
        budget / max(
            rms(detail_hp),
            1e-8
        )
    )

    return detail * scale


def build_endpoint(
    reference,
    generated,
    soft,
    anchor_darken
):
    y = luminance(reference)

    local_y = lowpass(
        y,
        LOW_SIGMA
    )

    generated_y = luminance(
        generated
    )

    model_delta = lowpass(
        generated_y - y,
        LOW_SIGMA
    )

    natural_adjustment = (
        MODEL_LUMA_WEIGHT
        * np.tanh(
            -model_delta / 0.12
        )
        * soft
    )

    darken = np.clip(
        anchor_darken
        + natural_adjustment,
        0.0,
        soft
        * LOCAL_DARKEN_LIMIT
        * local_y
    )

    detail = bounded_model_detail(
        reference,
        generated,
        soft
    )

    target_y = np.clip(
        y
        - darken
        + luminance(detail),
        0.0,
        1.0
    )

    endpoint = replace_luminance(
        reference + detail,
        target_y
    )

    return endpoint


def render(reference, endpoint, alpha):
    result = (
        reference
        + alpha * (
            endpoint - reference
        )
    )

    return to_image(result)


def save_contact_sheet(images, path):
    thumb = 256
    header = 28
    gap = 6

    width = len(images) * (
        thumb + gap
    ) + gap

    height = (
        2 * thumb
        + header
        + 3 * gap
    )

    sheet = Image.new(
        "RGB",
        (width, height),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for level, img in enumerate(images):
        x = gap + level * (
            thumb + gap
        )

        draw.text(
            (x + 5, 7),
            f"L{level} alpha={LEVELS[level]:.2f}",
            fill="black"
        )

        native = img.resize(
            (thumb, thumb),
            Image.Resampling.LANCZOS
        )

        distant = img.resize(
            (32, 32),
            Image.Resampling.BOX
        ).resize(
            (thumb, thumb),
            Image.Resampling.BILINEAR
        )

        sheet.paste(
            native,
            (x, header + gap)
        )

        sheet.paste(
            distant,
            (
                x,
                header + thumb + 2 * gap
            )
        )

    sheet.save(path)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--model",
        default="sd15",
        choices=["sd15"]
    )

    ap.add_argument(
        "--preview",
        action="store_true"
    )

    ap.add_argument(
        "--scene",
        default="forest",
        choices=list(SCENES)
    )

    ap.add_argument(
        "--letter",
        default="A",
        choices=PILOT_LETTERS
    )

    ap.add_argument(
        "--seed",
        default=0,
        type=int,
        choices=SEEDS
    )

    args = ap.parse_args()

    model = args.model
    name = method_name(METHOD, model)

    pipe = load(
        model,
        "inpaint"
    )

    @lru_cache(maxsize=18)
    def prepare(scene, letter, seed):
        base = load_rgb(
            DATA / base_rel(
                model,
                scene,
                seed
            )
        )

        noise_seed = gen_seed(
            scene,
            letter,
            seed
        )

        print(
            f"Preparing {scene} "
            f"{letter} k{seed}",
            flush=True
        )

        reference = neutral_reference(
            pipe,
            base,
            scene,
            noise_seed
        )

        soft, hard = letter_masks(
            letter
        )

        guided, anchor_darken = (
            make_guidance(
                reference,
                soft
            )
        )

        edited = generate(
            pipe,
            SCENES[scene],
            noise_seed,
            image=to_image(guided),
            mask_image=hard,
            strength=INPAINT_STRENGTH
        )

        generated = to_array(
            edited
        )

        endpoint = build_endpoint(
            reference,
            generated,
            soft,
            anchor_darken
        )

        return (
            reference,
            endpoint,
            guided,
            generated,
            soft
        )

    def make(
        scene,
        letter,
        seed,
        level,
        param,
        base
    ):
        reference, endpoint, _, _, _ = (
            prepare(
                scene,
                letter,
                seed
            )
        )

        return render(
            reference,
            endpoint,
            param
        )

    if args.preview:
        scene = args.scene
        letter = args.letter
        seed = args.seed

        out = (
            DATA
            / f"preview_{name}"
            / f"{scene}_{letter}_k{seed}"
        )

        out.mkdir(
            parents=True,
            exist_ok=True
        )

        (
            reference,
            endpoint,
            guided,
            generated,
            soft
        ) = prepare(
            scene,
            letter,
            seed
        )

        to_image(reference).save(
            out / "01_reference.png"
        )

        Image.fromarray(
            np.rint(
                soft * 255
            ).astype(np.uint8)
        ).save(
            out / "02_mask.png"
        )

        to_image(guided).save(
            out / "03_guidance.png"
        )

        to_image(generated).save(
            out / "04_raw_inpaint.png"
        )

        to_image(endpoint).save(
            out / "05_endpoint.png"
        )

        images = []

        print()
        print(
            f"{'Level':<8}"
            f"{'Alpha':<8}"
            f"{'Signal':<12}"
            f"{'Edge':<12}"
            f"{'Drift':<12}"
            f"{'TM':<8}"
            f"{'Margin':<12}"
        )

        ref_lum = luminance(
            to_array(
                to_image(reference)
            )
        )

        for level, alpha in enumerate(
            LEVELS
        ):
            img = render(
                reference,
                endpoint,
                alpha
            )

            images.append(img)

            img.save(
                out
                / (
                    f"{scene}_{letter}"
                    f"_k{seed}_L{level}.png"
                )
            )

            current_lum = luminance(
                to_array(img)
            )

            m = metrics(
                current_lum,
                ref_lum,
                letter
            )

            print(
                f"{level:<8}"
                f"{alpha:<8.2f}"
                f"{m['lp_signal']:<12.4f}"
                f"{m['edge_corr']:<12.4f}"
                f"{m['hp_drift']:<12.4f}"
                f"{m['tm_correct']:<8}"
                f"{m['tm_margin']:<12.4f}"
            )

        save_contact_sheet(
            images,
            out / "sheet.png"
        )

        print()
        print(
            f"Preview saved to {out}"
        )

        return

    run_grid(
        name,
        make,
        LEVELS,
        PARAM_NAME,
        base_model=model
    )


if __name__ == "__main__":
    main()