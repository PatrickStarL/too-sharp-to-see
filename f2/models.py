"""Generation models. Every F2 script that generates images takes --model <key>.

key   model                                     native px   local 8GB GPU
sd15  Stable Diffusion 1.5                      512         yes, ~1-3 s per image
rv51  Realistic Vision V5.1 (photoreal SD1.5)   512         yes, same speed (no inpainting checkpoint)
sdxl  Stable Diffusion XL 1.0                   1024        with CPU offload, ~12 s per img2img image
FLUX.1 needs >= 24 GB and is not wired in yet.

To add a model: add one entry to MODELS (and its key to common.MODEL_KEYS).
"""
import torch
from diffusers import (AutoencoderKL, AutoPipelineForImage2Image, AutoPipelineForInpainting,
                       AutoPipelineForText2Image, ControlNetModel, DPMSolverMultistepScheduler,
                       StableDiffusionControlNetImg2ImgPipeline, StableDiffusionControlNetPipeline,
                       StableDiffusionXLControlNetImg2ImgPipeline, StableDiffusionXLControlNetPipeline)
from PIL import Image

from common import NEGATIVE, SIZE

STEPS, CFG = 25, 7.5
MODELS = {
    "sd15": dict(repo="stable-diffusion-v1-5/stable-diffusion-v1-5", variant="fp16", vae=None, xl=False, px=512,
                 inpaint="stable-diffusion-v1-5/stable-diffusion-inpainting",
                 qr=("monster-labs/control_v1p_sd15_qrcode_monster", "v2")),
    "rv51": dict(repo="SG161222/Realistic_Vision_V5.1_noVAE", variant=None, vae="stabilityai/sd-vae-ft-mse",
                 xl=False, px=512, inpaint=None,
                 qr=("monster-labs/control_v1p_sd15_qrcode_monster", "v2")),
    "sdxl": dict(repo="stabilityai/stable-diffusion-xl-base-1.0", variant="fp16",
                 vae="madebyollin/sdxl-vae-fp16-fix", xl=True, px=1024,
                 inpaint="diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
                 qr=("monster-labs/control_v1p_sdxl_qrcode_monster", None)),
}
KINDS = ("txt2img", "img2img", "inpaint", "controlnet", "cn_img2img")  # cn_img2img: img2img guided by QR Code Monster


def load(model, kind):
    """Load a pipeline of one kind for one model, on the GPU."""
    if model not in MODELS:
        raise SystemExit(f"unknown model {model!r}; choose from {list(MODELS)}")
    m = MODELS[model]
    kw = dict(torch_dtype=torch.float16, variant=m["variant"])
    if not m["xl"]:
        kw.update(safety_checker=None, requires_safety_checker=False)
    if m["vae"]:
        kw["vae"] = AutoencoderKL.from_pretrained(m["vae"], torch_dtype=torch.float16)
    if kind == "txt2img":
        pipe = AutoPipelineForText2Image.from_pretrained(m["repo"], **kw)
    elif kind == "img2img":
        pipe = AutoPipelineForImage2Image.from_pretrained(m["repo"], **kw)
    elif kind == "inpaint":
        if not m["inpaint"]:
            raise SystemExit(f"{model}: no inpainting checkpoint configured in models.py")
        pipe = AutoPipelineForInpainting.from_pretrained(m["inpaint"], **kw)
    elif kind in ("controlnet", "cn_img2img"):
        repo, sub = m["qr"]
        cn = ControlNetModel.from_pretrained(repo, subfolder=sub, torch_dtype=torch.float16)
        if kind == "controlnet":
            cls = StableDiffusionXLControlNetPipeline if m["xl"] else StableDiffusionControlNetPipeline
        else:
            cls = StableDiffusionXLControlNetImg2ImgPipeline if m["xl"] else StableDiffusionControlNetImg2ImgPipeline
        pipe = cls.from_pretrained(m["repo"], controlnet=cn, **kw)
    else:
        raise ValueError(f"kind must be one of {KINDS}")
    # algorithm_type is explicit because Realistic Vision ships a DEIS scheduler config, which DPMSolver rejects;
    # sd15 and sdxl configs have no algorithm_type, so for them this is the default and changes nothing
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True,
                                                             algorithm_type="dpmsolver++")
    pipe.set_progress_bar_config(disable=True)
    if m["xl"]:
        pipe.enable_model_cpu_offload()   # fits SDXL in 8 GB, at the cost of speed
    else:
        pipe.to("cuda")
    pipe.f2_model, pipe.f2_kind = model, kind
    return pipe


def generate(pipe, prompt, seed, image=None, mask_image=None, control_image=None, **kw):
    """One image at the model's native size, returned at 512 x 512.
    image: init image (img2img, inpaint, cn_img2img) or control image (controlnet);
    control_image: control image for cn_img2img; mask_image: white = redraw.
    Extra keyword arguments go to the pipeline (e.g. strength, controlnet_conditioning_scale)."""
    px = MODELS[pipe.f2_model]["px"]
    args = dict(prompt=prompt, negative_prompt=NEGATIVE, num_inference_steps=STEPS, guidance_scale=CFG,
                generator=torch.Generator("cuda").manual_seed(seed), **kw)
    if pipe.f2_kind not in ("img2img", "cn_img2img"):
        args.update(height=px, width=px)
    if control_image is not None:
        args["control_image"] = control_image.convert("RGB").resize((px, px), Image.LANCZOS)
    if image is not None:
        args["image"] = image.convert("RGB").resize((px, px), Image.LANCZOS)
    if mask_image is not None:
        args["mask_image"] = mask_image.convert("L").resize((px, px), Image.LANCZOS)
    img = pipe(**args).images[0]
    return img if img.size == (SIZE, SIZE) else img.resize((SIZE, SIZE), Image.LANCZOS)
