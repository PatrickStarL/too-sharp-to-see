# Too Sharp to See: When Blurring Helps VLMs Find Hidden Letters

Course project for 16-824 Visual Learning and Recognition (Fall 2026, Carnegie Mellon University).
Team: Jinyue Chen, Sixian Ding, Yihui Jin, Qingyang Ma.

Vision-language models (VLMs) often miss a large letter that is hidden in the overall light-and-dark pattern of a
scene. Shrinking the image to 32×32 pixels and enlarging it back (the "32 px view", which keeps the same 256 visual
tokens) often makes the letter readable. With generated images whose difficulty we control, we ask:

- **Threshold**: how strong must a letter be before a model reads it, and how much does the 32 px view lower that threshold?
- **Cause**: does the view help because it removes fine detail or because it changes the token count? (2×2 design)
- **Boundary**: does it still help when the letter is disguised as objects, built from scene structure, or asked about without answer options?

Models: Qwen2-VL-2B, Qwen2-VL-7B and Qwen2.5-VL-3B (local, with token probabilities); Qwen4-Max through its API for
the open question on a subset.

## Main findings

| Question | Finding | Key numbers (native → 32 px view) |
|---|---|---|
| Threshold | The 32 px view lowers the threshold | Level where 4-way accuracy reaches 0.625: 2B >6 → 3.9, 3B >6 → 4.9, 7B 5.8 → 3.7 |
| Cause | Mostly removed detail; the token count matters little | Graded set 2×2: removing detail +0.15 to +0.23 (p < 1e-13); 256 → 16 tokens −0.08 to +0.06 |
| Boundary | Not every letter benefits | Painted and graded letters: large gain; disguised letters: smaller gain (32 px 0.46–0.64 vs 0.86–0.93 painted); letters built from scene structure (E8): no clear gain (2B 0.59 → 0.58) |
| No options | More letters are reported, but 7B's false alarms rise | "Yes" at level 4: 2B 21.5% → 62%, 7B 38% → 91%, Qwen4-Max 48% → 66%; 7B false alarms 0.5% → 17% |

Every experiment and its report file are listed under [Experiments](#experiments).

## Repository layout

```
squintVLM/
├── README.md              this file
├── requirements.txt
├── f1/                    F1: procedural noise letters (2×2, window attention), HC-Bench reproduction,
│   │                      pixel ideal observer
│   ├── *.py               see "f1/ scripts" below
│   └── out/               F1 results: 2x2*/, hcbench*/, ideal/, controlnet/
└── f2/                    F2: letters hidden in natural-looking scenes (main experiments)
    ├── README.md          data format, evaluation protocol, commands for every experiment
    ├── *.py               generation, evaluation, analysis and figure scripts (they import each other,
    │                      so they live in one folder); see "f2/ scripts" below
    ├── aws/               batch scripts used on AWS GPU machines
    └── out/               all results (committed)
        ├── <dataset>/     per-image evaluation CSVs: land2-qsc1024_sdxl (graded set),
        │                  formal-*_sd15 (painted / disguised), curated_gpt (E8 structure set),
        │                  icons-paint_sd15, illusionbench-icon
        ├── stats/ qsc/ e2/ formal*/ views/ detect/ curated/ icons/ probe/
        │                  report.txt files and figures of each analysis
        ├── figures/       result figures, each with a CSV of the plotted numbers; media/ holds example images
        ├── sanity/        clean-letter checks of every model and evaluation script
        └── coco/ land/    links and captions of the base photos (no pixels)
```

Generated images are not included (see [Data](#data)); scripts write them to `data/` at the repository root.

## Setup

```bash
conda create -n vlm824 python=3.11
conda activate vlm824
# install torch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

Tested on an RTX 3070 Laptop GPU (8 GB, Windows, torch 2.8 + CUDA 12.6) and AWS g6.xlarge (L4, 24 GB).
Qwen2-VL-2B in bf16 needs about 5 GB of GPU memory, Qwen2.5-VL-3B about 9 GB and Qwen2-VL-7B about 16 GB.
Models are downloaded from Hugging Face on first use.

## Reproducing the analyses without a GPU

All per-image model outputs are committed under `f2/out/`, so every analysis below runs on a CPU in seconds to
minutes and rewrites the corresponding report and figures. Run from `f2/`:

```bash
cd f2
python squint_stats.py threshold samebg          # E4b thresholds, E5 same-background control -> out/stats/
python eval_tokens.py analyze land2-qsc1024_sdxl # E3 graded-set 2x2                          -> out/e2/
python qs_scale.py analyze                       # E4 accuracy by level                       -> out/qsc/
python eval_views.py analyze                     # E9 letter types x views                    -> out/views/
python eval_views.py fig
python eval_detect.py analyze land2-qsc1024_sdxl # E10 detection without options              -> out/detect/
python eval_detect.py analyze curated_gpt
python eval_api.py analyze                       # E10 Qwen4-Max
python curated.py analyze curated_gpt            # E8 structure set                           -> out/curated/
python eval_icons.py analyze                     # E7 hidden icons                            -> out/icons/
python make_figs.py                              # result figures                             -> out/figures/
```

A few parts need the generated images in `data/` and are skipped or left out without them: `formal_camo.py analyze`
(E6 selection of matched pairs), the per-letter lines of the E8 report, the 768 px comparison in the E4 report,
`make_media.py` (example images) and `probe_layers.py probe` (needs the extracted features). Their committed outputs
are the reference.

## Running the full pipeline (GPU)

Generation and evaluation commands for every experiment are in [f2/README.md](f2/README.md). In short, for the graded
set (run from `f2/`):

```bash
python eval_f2.py --sanity                         # clean letters must reach >= 95% in both views
python qs_scale.py run                             # generate the 1,400 graded images and evaluate Qwen2-VL-2B
python eval_3b.py land2-qsc1024_sdxl               # Qwen2.5-VL-3B
python eval_tokens.py --model 2b --sanity land2-qsc1024_sdxl   # 2x2 views, native and 32 px included (also --model 3b, 7b)
python eval_detect.py run land2-qsc1024_sdxl --model 2b        # open question (also --model 7b)
```

F1 (run from `f1/`): `python run_2x2.py --seeds 10`, `python run_2x2_3b.py --seeds 10`, `python run_2x2_window.py`,
`python run_hcbench.py` (needs `huggingface-cli download JohnnyZeppelin/HC-Bench --repo-type dataset`).

The Qwen4-Max script `f2/eval_api.py` reads the API key only from the environment variable `DASHSCOPE_API_KEY`; no
key is stored in this repository.

### On AWS

`f2/aws/` holds the batch scripts we used (one model at a time on a g6.xlarge). They assume the repository is in
`~/squintVLM` and the Python environment in `/opt/pytorch` (AWS Deep Learning AMI); set `SQUINT_ROOT` and `VENV` to
change either. Copy the code with `rsync -av --exclude data --exclude .git squintVLM/ <user>@<host>:~/squintVLM/`, then
start a script detached, e.g. `setsid nohup ~/run_qsc.sh > ~/run_qsc.log 2>&1 < /dev/null &`. When the log shows
"sync window", there are 5 minutes to copy `data/f2/<folder>/` and `f2/out/<folder>/` back before the machine shuts
down.

| Script | Runs |
|---|---|
| `run_qsc.sh [PX] [3b]` | `qs_scale.py`: 40-base pilot, then the other 160 bases (generation, 2B evaluation, scores); `3b` adds Qwen2.5-VL-3B |
| `run_3b.sh` | Qwen2.5-VL-3B: clean-letter check, graded set, painted and disguised sets |
| `run_e2.sh [NAME ...]` | `eval_tokens.py` with 2B and 3B (clean-letter check and 5 views) |
| `run_extra.sh [STEP ...]` | F1 2×2 with 100 images per cell (2B, 3B); 7B on the graded set's 5 views |
| `run_more.sh [STEP ...]` | E8 with 2B, 3B, 7B; F1 window attention; `eval_global.py`; HC-Bench with 3B; hidden icons; IllusionBench-ICON sample |
| `run_1130_part{1,2,3}.sh` | E8 and the formal sets with 7B; `eval_views.py` with three models; `probe_layers.py` |

## Experiments

All 4-way experiments name the four letters in the prompt and read the next-token probabilities of the four option
letters. Each answer is calibrated by subtracting the model's mean preference for that letter on the letter-free
level-0 images of the same set and view; chance is 0.25. Both views are 448 × 448 px (256 visual tokens); the 32 px
view is box-downsampled to 32 × 32 and enlarged back to 448 with bilinear interpolation.

| ID | Experiment | Result | Report |
|---|---|---|---|
| E1 | Clean-letter check | 30/30 in every view, including the 16-token inputs | `f2/out/sanity/`, `f2/out/views/sanity_*.txt` |
| E2 | F1 noise letters, 2×2 (10-way, 100 images per cell) | 2B: native 0.26 / detail removed 0.72 / tokens reduced 0.39 / both 0.89; 3B: 0.12 / 0.18 / 0.10 / 1.00 | `f1/out/2x2_n100*/`, `f1/out/2x2_window_3b/report.txt` |
| E3 | Graded set, 2×2 (levels 3–5, 600 images per cell) | Removing detail +0.22–0.23 (2B), +0.15–0.16 (3B), +0.23 (7B); fewer tokens −0.08 to +0.06 | `f2/out/e2/report_land2-qsc1024_sdxl.txt` |
| E4 | Graded set accuracy by level (200 scenes × 7 levels) | 32 px: 2B 0.22 → 0.90, 3B 0.28 → 0.82; native at most 0.62 (2B) and 0.41 (3B) | `f2/out/qsc/report_1024*.txt` |
| E4b | Thresholds | 32 px: 7B 3.7, 2B 3.9, 3B 4.9; native: 7B 5.8, 2B and 3B not reached by level 6 | `f2/out/stats/report.txt` |
| E5 | Same background, only the letter changes | Level 3: native 0.51, 32 px 0.89 (2B) | `f2/out/stats/report.txt` |
| E6 | Painted vs disguised letters (166 strict matched pairs) | 32 px: painted 0.93 / 0.86 / 0.92, disguised 0.46 / 0.59 / 0.64 (2B / 3B / 7B) | `f2/out/formal*/report.txt` |
| E7 | Hidden icons instead of letters; IllusionBench-ICON sample | Icons, levels 2–4: 32 px gain +0.26 / +0.17 / +0.31; IllusionBench 2B 0.39 → 0.69 | `f2/out/icons/report.txt` |
| E8 | Letters built from scene structure (110 pairs) | No gain: 2B 0.59 → 0.58, 3B 0.53 → 0.45, 7B 0.63 → 0.55 | `f2/out/curated/report_curated_gpt.txt` |
| E9 | Ten views (96–16 px, high-pass only, grayscale) | Native accuracy is close to the high-pass-only view; the best scale depends on the letter type; the pixel template observer is at 1.00 in every view | `f2/out/views/report.txt` |
| E10 | Detection without answer options | See "Main findings"; no clear gain on E8 | `f2/out/detect/report_*.txt` |
| E11 | Layer-wise linear probes (Qwen2-VL-2B) | Painted letters: native probe accuracy falls from 0.94 to 0.74 in the later ViT blocks, the 32 px view stays at 0.88 or above; disguised letters are weak from block 3 (native 0.52, 32 px 0.64); E8 letter present vs absent: 0.75–0.81 in both views | `f2/out/probe/report.txt` |

Limitations: only Qwen-family models were tested; no human study was run (the pixel observer only shows that the
letter is physically present).

## f1/ scripts

| File | Purpose |
|---|---|
| `stimuli.py` | F1 procedural stimuli: hidden letter under noise texture, hybrid letters, small-letter control. `f2/` reuses its letter renderer |
| `run_2x2.py` | F1 2×2: token count × frequency content (Qwen2-VL-2B) |
| `run_2x2_3b.py` | The same 2×2 with Qwen2.5-VL-3B |
| `run_2x2_window.py` | Qwen2.5-VL-3B window attention control: 448 / 224 / 112 px low-pass, and whole-image attention in all 32 layers |
| `run_hcbench.py`, `run_hcbench_3b.py` | Reproduction of the downscaling effect on HC-Bench (4-way), 2B and 3B |
| `ideal_observer.py` | Pixel ideal observer: matches the ten letter templates at several blur levels to measure how much letter signal an image holds |
| `gen_controlnet.py` | First ControlNet strength sweep (SD1.5 + QR Code Monster), used only for the ideal-observer demo |

## f2/ scripts

| File | Purpose |
|---|---|
| `common.py` | Data format, letter masks, file names, answer options, repository paths (`F1_DIR`, `FIG_OUT`, `SANITY_OUT`) |
| `models.py` | Model configuration; `load()` builds a pipeline, `generate()` makes one image |
| `coco_screen.py` | Shared helpers: `load_eval()` (calibrated evaluation results), `bases()` (base captions), scoring |
| `subtle_screen.py` | Shared helper `control_soft()`: the soft-letter control image used by the graded set |
| `gen_bases.py`, `method_overlay.py`, `method_overlay_wide.py` | Base scenes and painted letters for the formal sets |
| `formal_camo.py`, `formal_mix.py` | Formal sets: painted vs disguised (img2img 0.7) generation, matched pairs and analysis (E6); `formal_mix` replaces only the letter region |
| `check_data.py`, `qc_report.py`, `visibility.py`, `semantic.py`, `eye.py` | Format checks, evaluation summaries, pixel and CLIP camouflage measures |
| `qs_scale.py` | Graded set: soft-letter control at ControlNet scale 1.0–2.25 (levels 1–6) plus a letter-free level 0; 100 captions × 2 seeds |
| `eval_f2.py` | 4-way evaluation with Qwen2-VL-2B, native and 32 px views |
| `eval_3b.py`, `eval_7b.py` | The same evaluation with Qwen2.5-VL-3B and Qwen2-VL-7B |
| `eval_tokens.py` | Graded-set 2×2 (content 112 / 32 px × input 448 / 112 px = 256 / 16 tokens) and paired tests |
| `eval_views.py` | Four letter types × ten views; pixel observer; frequency analysis; figures |
| `eval_detect.py` | Detection without options (yes / no questions and naming the letter); false alarms, AUC, hits at 5% false alarms |
| `eval_api.py` | The same detection through an OpenAI-compatible API (Qwen4-Max) |
| `eval_global.py` | Qwen2.5-VL-3B with whole-image attention in every vision layer |
| `icons.py`, `eval_icons.py` | Hidden icons (Material Symbols) and their evaluation; IllusionBench-ICON sample |
| `curated.py` | E8 structure set: preparation, analysis and case sheets |
| `squint_stats.py` | Thresholds with scene-resampled intervals, detail within a level, same-background control |
| `probe_layers.py` | Layer-wise linear probes in Qwen2-VL-2B |
| `make_figs.py`, `make_media.py` | Result figures (CPU) and example images (needs `data/`) |

## Data

- Generated images are not in the repository. The scripts write them to `data/f2/` (set `F2_DATA` to use another
  folder); seeds and captions are fixed, so they can be regenerated with the commands in `f2/README.md`.
- The **E8 structure set** (110 pairs, 220 images of 512 × 512 px) is attached to the GitHub release `dataset` of this
  repository (`curated_candidates_512.zip`). The images were made by editing photos with an image-editing model; the
  licence of the source photos is not confirmed, so do not redistribute or publish them.
- Base photos are stored only as links and captions: `f2/out/coco/bases.csv` (COCO 2017 val) and
  `f2/out/land/bases.csv` (Unsplash Lite). The graded set is generated from the captions only and contains no photo
  pixels.

## Models

| Use | Model (Hugging Face) |
|---|---|
| Image generation | `stabilityai/stable-diffusion-xl-base-1.0` (fp16) with `madebyollin/sdxl-vae-fp16-fix` (graded set); `stable-diffusion-v1-5/stable-diffusion-v1-5` and its inpainting model (formal sets, icons) |
| ControlNet | `monster-labs/control_v1p_sdxl_qrcode_monster` (SDXL); `monster-labs/control_v1p_sd15_qrcode_monster` (SD1.5, subfolder `v2`) |
| Evaluation | `Qwen/Qwen2-VL-2B-Instruct`, `Qwen/Qwen2-VL-7B-Instruct`, `Qwen/Qwen2.5-VL-3B-Instruct`; Qwen4-Max (Alibaba Cloud Model Studio API) |
| Camouflage measure | `openai/clip-vit-base-patch16` (`semantic.py`) |

Generation settings: 25 steps, CFG 7.5, DPM++ 2M Karras, fp16; SDXL at 1024 px, everything saved at 512 × 512.

## Third-party content and licences

This repository contains our code, our numeric results and images we generated. The following third-party content is
not included; follow its terms when you use it.

| Content | Used for | Stored here | Terms |
|---|---|---|---|
| COCO 2017 val photos | Early multi-scene screen | Links and captions | Flickr licences of each image; annotations CC BY 4.0 |
| Unsplash Lite photos | Landscape captions | Links and captions | Unsplash Lite Dataset terms (no redistribution) |
| HC-Bench | Reproducing the downscaling effect | Accuracies and plots only | See `JohnnyZeppelin/HC-Bench` |
| IllusionBench-ICON | Icon control (960-image sample) | Sample ids and results | CC BY-NC 4.0 |
| Material Symbols | Hidden-icon experiment | Not included (`data/icons/`) | Apache 2.0 |

The models listed above are used under the licences on their model cards, which also apply to the generated images.
