# Too Sharp to See: When Blurring Helps VLMs Find Hidden Letters

Course project for 16-824 Visual Learning and Recognition (Fall 2026, Carnegie Mellon University).
Team: Jinyue Chen, Sixian Ding, Yihui Jin, Qingyang Ma.

Vision-language models (VLMs) often miss a large letter that is hidden in the overall light-and-dark pattern of a
scene. Shrinking the image to 32×32 pixels and enlarging it back (the "32 px view", which keeps the same 256 visual
tokens) often makes the letter readable. With generated images whose difficulty we control, we ask:

- **Threshold**: how strong must a letter be before a model reads it, and how much does the 32 px view lower that threshold?
- **Cause**: does the view help because it removes fine detail or because it changes the token count? (2×2 design)
- **Mechanism**: how much of the letter signal does a model use in each view, and at which stage of the model does
  the letter stop being decodable? (efficiency against a template observer; layer probes)
- **Boundary**: does it still help when the letter is disguised as objects, built from scene structure, or asked about without answer options?

Models: Qwen2-VL-2B, Qwen2-VL-7B and Qwen2.5-VL-3B (local, with token probabilities); Qwen4-Max through its API for
the open question on a subset.

![Overview of the study: (a) ten letters hidden in five ways, with a graded set over seven levels; (b) the 32 px view and the 2×2 design of detail × token count; (c) frozen Qwen VLMs with a four-way or a yes/no question, and linear probes on Qwen2-VL-2B; (d) the four questions](f2/out/figures/media/framework.png)

## Main findings

![Five kinds of hidden letters in the native and 32 px views (top), and accuracy by letter strength on the graded set for three models (bottom)](f2/out/figures/overview.png)

| Question | Finding | Figures |
|---|---|---|
| Threshold | The 32 px view lowers the strength a letter needs by one to more than two levels (4-way accuracy 0.625: 2B >6 → 3.9, 3B >6 → 4.9, 7B 5.8 → 3.7). | [curves](f2/out/figures/e4_curves.png), [thresholds](f2/out/figures/e4b_thresholds.png) |
| Cause | On the graded F2 set (E3), removing detail is the main cause in all three models (+0.15 to +0.23 at a fixed token count). The token count matters less, and its sign depends on the vision encoder: fewer tokens hurt Qwen2-VL (−0.05 to −0.08) and help Qwen2.5-VL-3B (+0.05/+0.06), which attends within 112 px windows. On the F1 noise letters (E2) Qwen2.5-VL-3B behaves differently: neither change helps alone (0.12 → 0.18 / 0.10), both together give 1.00. | [F2 2×2](f2/out/figures/e3_2x2_photo.png), [F1 2×2](f2/out/figures/e2_2x2_f1.png) |
| Efficiency | For a template observer, all four F1 views hold the same letter information (same threshold). The models use only 0.3–2% of it. Removing detail raises Qwen2-VL-2B's share 2.8× (0.37% → 1.04%): the model does not filter out the fine texture itself. Qwen2.5-VL-3B gains little from either change alone (< 0.32% → 0.36% with detail removed, 0.41% with 16 tokens) and reaches 1.99% only with both. | [efficiency](f1/out/efficiency/fig_efficiency.png), [SNR](f1/out/snr/fig_snr.png) |
| Mechanism | In Qwen2-VL-2B, painted letters stop being linearly decodable between vision block 7 and the merger in the native view (probe 0.94 → 0.72), but stay decodable in the 32 px view (0.94 → 0.87). The model's answer follows the last-token probe. | [decodability gap](f2/out/probe/fig_gap.png), [probes by layer](f2/out/probe/fig_probe.png) |
| Boundary | The gain shrinks for disguised letters and disappears for letters built from scene structure (E8: a gain above +0.09 is ruled out for every model). Without answer options the 32 px view also raises Qwen2-VL-7B's false alarms (0.5% → 17%). | [painted vs disguised](f2/out/figures/e6_rq3.png), [detection, graded set](f2/out/detect/detect_land2-qsc1024_sdxl_qwen2vl7b.png), [detection, structure](f2/out/detect/detect_curated_gpt_qwen2vl7b.png) |

Exact numbers, intervals and report files for each row are in [Experiments](#experiments).

### Working hypothesis

In the later blocks of Qwen's vision encoders, local texture dominates. A large low-frequency shape survives
when fine texture does not compete with it (removing detail), when the shape covers few patches or few attention
windows (shrinking the image), and best when both hold. Which of the two a model needs differs: Qwen2-VL-2B gains
from each change alone, while Qwen2.5-VL-3B on the F1 noise letters gains only from the two together.

- **Consistent with it:**
  - every F1 view holds the same information for the template observer, but the models use more of it once detail
    is removed (E2c);
  - the high-pass-only view scores about as well as the native view (E9);
  - the letter is linearly decodable in the early vision blocks and stops being so in the later ones, except in the
    32 px view (E11);
  - Qwen2.5-VL-3B reads F1 letters only when the detail is removed *and* the image is small, i.e. covers few
    112 px attention windows (E2: 1.00 with both, 0.18 and 0.10 with one; low-pass at 448 / 224 / 112 px, i.e.
    16 / 4 / 1 windows: 0.18 / 0.82 / 1.00; E2c: efficiency 1.99% with both, at most 0.41% with one), and at
    matched pixel SNR, fewer tokens help both models (E2b).
- **Not covered:** letters built from objects (E8), and only partly disguised letters (E6, smaller gain). There the
  letter is not a shading pattern; our guess, untested, is that part of the evidence is object structure, which
  the 32 px view removes along with the texture.
- **Not yet tested:**
  - the probes are linear and correlational, on Qwen2-VL-2B only; a causal test (patching 32 px activations into
    the native run, block by block) is still missing;
  - no vision encoder outside the Qwen family was tested;
  - on the graded F2 set, fewer tokens hurt Qwen2-VL, while on F1 at matched SNR they help it. This difference is
    unexplained.

None of these results depends on the level-0 calibration: the uncalibrated (raw argmax) thresholds, 2×2 effects,
same-background gaps and E6 pairs are within a few points of the calibrated ones, and the thresholds within 0.2
levels (`f2/out/stats/report_raw.txt`, `f2/out/e2/`).

## Related work and what is new here

- **SemVink and HC-Bench** (Li, Cai and Wang, EMNLP 2025) showed that VLMs score near zero on images with hidden
  text or objects, and that downscaling the input to 32–128 px restores accuracy. They attribute this to attention
  on background texture. We start from their observation (we reproduce it on HC-Bench, `f1/out/hcbench*/`) and add
  four things:
  1. a **graded** stimulus set, which gives thresholds with intervals, instead of accuracy on fixed images;
  2. a **2×2 design** that keeps the token count fixed while removing detail, and the reverse; it shows that both
     factors matter and that the token effect changes sign with the vision encoder;
  3. **boundaries**: disguised letters gain less, letters built from scene structure (E8) gain nothing, and without
     answer options the 32 px view raises false alarms (E10);
  4. **mechanism**: an efficiency analysis against a template observer (the models do not filter out fine
     texture themselves) and layer probes (where in Qwen2-VL-2B the letter stops being linearly decodable).
- **IllusionBench** (Hemmat et al., "Hidden in Plain Sight", NeurIPS 2024 Datasets and Benchmarks) tests shapes
  formed by an arrangement of scene elements; we use a sample of its ICON split as an outside check (E7).
- **Texture vs shape bias.** ImageNet CNNs rely on texture (Geirhos et al., ICLR 2019). VLMs are more shape-biased
  than their vision encoders, and the bias can be shifted by the prompt (Gavrikov et al., ICLR 2025). Our letters
  are pure global shape under natural texture, so the native-view failure fits a texture-first reading. The
  probes refine this: in Qwen2-VL-2B the shape is still linearly decodable in the early vision blocks and stops
  being so in the later blocks.
- **Low-level perception failures.** "Vision language models are blind" (Rahmanzadehgervi et al., ACCV 2024)
  shows failures on simple geometric tasks. Ours is a complementary failure: a large shape that is easy to see once
  the fine detail is removed.
- **Spatial frequency in human vision.** Hybrid images (Oliva, Torralba and Schyns, SIGGRAPH 2006) show that
  viewing distance selects which frequency band people perceive; the 32 px view is the model's version of
  stepping back.

## Repository layout

```
too-sharp-to-see/
├── README.md              this file
├── LICENSE                MIT (code)
├── requirements.txt
├── reproduce_cpu.sh       CPU check that committed reports match the code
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
        ├── figures/       result figures, each with a CSV of the plotted numbers; media/ holds example images and the
        │                  overview diagram (framework.png)
        ├── sanity/        clean-letter checks of every model and evaluation script
        └── coco/ land/    links and captions of the base photos (no pixels)
```

Generated images are not included (see [Data](#data)); scripts write them to `data/` at the repository root.

## Setup

```bash
git clone https://github.com/PatrickStarL/too-sharp-to-see.git
cd too-sharp-to-see
conda create -n vlm824 python=3.11
conda activate vlm824
# install torch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

Tested on an RTX 3070 Laptop GPU (8 GB, Windows, torch 2.8 + CUDA 12.6) and AWS g6.xlarge (L4, 24 GB).
Qwen2-VL-2B in bf16 needs about 5 GB of GPU memory, Qwen2.5-VL-3B about 9 GB and Qwen2-VL-7B about 16 GB.
Models are downloaded from Hugging Face on first use.

## Reproducing the analyses without a GPU

`./reproduce_cpu.sh` reruns every analysis below (about 6 minutes) and fails if a committed report or table no
longer matches what the code produces; run it before committing changes to analysis code.

All per-image model outputs are committed under `f2/out/`, so every analysis below runs on a CPU in seconds to
minutes and rewrites the corresponding report and figures. Run from `f2/`:

```bash
cd f2
python squint_stats.py                           # E4b thresholds, detail, E5 same background, results without
                                                 # calibration -> out/stats/report_{threshold,detail,samebg,raw}.txt
python eval_tokens.py analyze land2-qsc1024_sdxl # E3 graded-set 2x2 (scene-clustered CIs, GEE) -> out/e2/
python qs_scale.py analyze                       # E4 accuracy by level                       -> out/qsc/
python eval_views.py analyze                     # E9 letter types x views                    -> out/views/
python eval_views.py fig
python eval_detect.py analyze land2-qsc1024_sdxl # E10 detection without options              -> out/detect/
python eval_detect.py analyze curated_gpt
python eval_api.py analyze                       # E10 Qwen4-Max
python curated.py analyze curated_gpt            # E8 structure set                           -> out/curated/
python curated.py pairs curated_gpt              # E8 paired differences with intervals       -> out/curated/
python eval_icons.py analyze                     # E7 hidden icons                            -> out/icons/
python probe_layers.py gap                       # E11 probe vs the model's answer, by level   -> out/probe/
python make_figs.py                              # result figures                             -> out/figures/
cd ../f1 && python snr_2x2.py                    # E2b letter SNR (rebuilds the F1 images)     -> f1/out/snr/
python efficiency_2x2.py                         # E2c efficiency vs a template observer      -> f1/out/efficiency/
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
`~/too-sharp-to-see` and the Python environment in `/opt/pytorch` (AWS Deep Learning AMI); set `REPO_ROOT` and `VENV` to
change either. Copy the code with `rsync -av --exclude data --exclude .git too-sharp-to-see/ <user>@<host>:~/too-sharp-to-see/`, then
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
| E2b | F1 pixel SNR: the E2 images rebuilt on a CPU, accuracy against the letter-to-texture ratio (all frequencies counted alike) of the image each model receives | At matched pixel SNR the low-pass view is no better than the full image (2B: worse): the models behave as if the fine texture counted fully as noise, i.e. they filter little of it out. Fewer tokens help at matched SNR (2B +0.10/+0.11, 3B +0.14/+0.60) | `f1/out/snr/report.txt`, `fig_snr.png` |
| E2c | F1 efficiency against a pixel template observer: (observer threshold / model threshold)², threshold at 10-way accuracy 0.55 | The observer's threshold is the same in all four views (0.016–0.017), so the views hold the same information. Efficiency, 2B: full 0.37%, low-pass 1.04%, 112 px low-pass 1.43%, 112 px full 0.55%; 3B: < 0.32%, 0.36%, 1.99%, 0.41%. Relative to this observer, not to the true ideal observer | `f1/out/efficiency/report.txt`, `fig_efficiency.png` |
| E3 | Graded set, 2×2 (levels 3–5, 600 images per cell) | Removing detail +0.22–0.23 (2B), +0.15–0.16 (3B), +0.23 (7B); fewer tokens −0.05/−0.06 (2B), −0.07/−0.08 (7B), +0.05/+0.06 (3B). All of these hold with 95% intervals from resampling scenes, in a GEE logistic model clustered by scene, and without calibration | `f2/out/e2/report_land2-qsc1024_sdxl.txt` |
| E4 | Graded set accuracy by level (200 scenes × 7 levels) | 32 px: 2B 0.22 → 0.90, 3B 0.28 → 0.82; native at most 0.62 (2B) and 0.41 (3B) | `f2/out/qsc/report_1024*.txt` |
| E4b | Thresholds | 32 px: 7B 3.7, 2B 3.9, 3B 4.9; native: 7B 5.8, 2B and 3B not reached by level 6 | `f2/out/stats/report_threshold.txt` |
| E5 | Same background, only the letter changes | Level 3: native 0.51, 32 px 0.89 (2B) | `f2/out/stats/report_samebg.txt` |
| E6 | Painted vs disguised letters (166 strict matched pairs) | 32 px: painted 0.93 / 0.86 / 0.92, disguised 0.46 / 0.59 / 0.64 (2B / 3B / 7B) | `f2/out/formal*/report.txt` |
| E7 | Hidden icons instead of letters; IllusionBench-ICON sample | Icons, levels 2–4: 32 px gain +0.26 / +0.17 / +0.31; IllusionBench 2B 0.39 → 0.69 | `f2/out/icons/report.txt` |
| E8 | Letters built from scene structure (110 pairs) | Native → 32 px: 2B 0.59 → 0.58, 3B 0.53 → 0.45, 7B 0.63 → 0.55. Paired difference with 95% bootstrap interval: 2B −0.01 [−0.10, +0.09], 3B −0.08 [−0.19, +0.03], 7B −0.07 [−0.16, +0.01]; gains larger than +0.09 are ruled out for every model, against +0.13 to +0.29 on the other sets | `f2/out/curated/report_curated_gpt.txt`, `report_pairs_curated_gpt.txt` |
| E9 | Ten views (96–16 px, high-pass only, grayscale) | Native accuracy is close to the high-pass-only view; the best scale depends on the letter type; the pixel template observer is at 1.00 in every view | `f2/out/views/report.txt` |
| E10 | Detection without answer options | See "Main findings"; no clear gain on E8 | `f2/out/detect/report_*.txt` |
| E11 | Layer-wise linear probes (Qwen2-VL-2B): where the letter stops being decodable | Painted letters, native view: the letter is linearly decodable in the early vision blocks (block 7: 0.94, level mean) and much less so at the merger (0.72); in the 32 px view it stays decodable (0.87). Linear probes are correlational: they do not show that the model uses this information, and a non-linear readout might still find it. The model's own answer follows the last-token probe closely for painted letters (mean gap over levels +0.05 native, +0.02 at 32 px) and less closely for disguised ones (+0.10, +0.06). Disguised letters are weak from block 3 on; E8 letter present vs absent: 0.75–0.81 in both views | `f2/out/probe/report.txt`, `report_gap.txt`, `fig_gap.png`, `fig_probe.png` |
| — | Main results without calibration | Thresholds, same-background gaps and E6 pairs change by a few points at most | `f2/out/stats/report_raw.txt` |

Limitations: only Qwen-family models were tested; no human study was run (the pixel observer only shows that the
letter is physically present). The formal sets use two base scenes (the strict pairs only the forest), and E8 has
110 hand-picked pairs, so its intervals are wide. The SNR and efficiency analyses (E2b, E2c) are only possible on
the procedural F1 images, where letter and texture are known separately; the efficiencies are relative to a
template observer, not to the true ideal observer for binary noise. The probes (E11) are linear, were run on
Qwen2-VL-2B only and pool the image tokens to a 4 × 4 grid.

### Where each experiment's outputs are

Folder names follow the dataset or the script, not the experiment number:

| Folder | Experiments |
|---|---|
| `f1/out/2x2*`, `f1/out/snr/`, `f1/out/efficiency/` | E2, E2b, E2c |
| `f1/out/hcbench*/` | HC-Bench reproduction |
| `f2/out/sanity/` | E1 |
| `f2/out/e2/` | E3 (the graded-set 2×2; named after the F1 experiment it repeats) |
| `f2/out/qsc/` | E4 |
| `f2/out/stats/` | E4b, E5, results without calibration |
| `f2/out/formal/`, `formal_qwen25vl3b/`, `formal_qwen2vl7b/` | E6 (2B, 3B, 7B) |
| `f2/out/icons/`, `icons-paint_sd15/`, `illusionbench-icon/` | E7 |
| `f2/out/curated/`, `curated_gpt/` | E8 |
| `f2/out/views/` | E9 |
| `f2/out/detect/` | E10 |
| `f2/out/probe/` | E11 |
| `f2/out/<dataset>/` | per-image model outputs (`eval_*.csv`) behind all of the above |
| `f2/out/figures/` | result figures and example images |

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
| `conds_2x2.py` | The four 2×2 conditions, strengths and stimulus seeds, without torch (shared by the 2×2 scripts and `snr_2x2.py`) |
| `snr_2x2.py` | E2b: rebuilds the E2 images on a CPU and relates accuracy to the letter SNR of each view |
| `efficiency_2x2.py` | E2c: thresholds of the models and of the template observer in each view, and the models' efficiency |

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
| `curated.py` | E8 structure set: preparation, analysis, paired differences with intervals (`pairs`) and case sheets |
| `squint_stats.py` | Thresholds with scene-resampled intervals, detail within a level, same-background control, the same without calibration |
| `probe_layers.py` | Layer-wise linear probes in Qwen2-VL-2B; `gap` compares them with the model's own answers |
| `make_figs.py`, `make_media.py` | Result figures (CPU) and example images (needs `data/`) |

## Data

- Generated images are not in the repository. The scripts write them to `data/f2/` (set `F2_DATA` to use another
  folder); seeds and captions are fixed, so they can be regenerated with the commands in `f2/README.md`.
- The **E8 structure set** (110 pairs, 220 images of 512 × 512 px) is attached to the GitHub release `dataset` of this
  repository (`curated_candidates_512.zip`). The images were generated entirely with an OpenAI GPT image model, both
  the scenes and the letter edits; they contain no third-party photos.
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
The E8 structure set was made with an OpenAI GPT image model and is shared under OpenAI's terms of use.

## License

The code in this repository is released under the [MIT License](LICENSE). Generated images and model outputs also
follow the licences of the models that made them, and third-party content follows the terms listed above.
