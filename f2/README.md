# F2: data format, evaluation protocol and commands

F2 images hide a letter in a natural-looking scene. This file describes how the data are stored, how the models are
evaluated and how to rerun every experiment. Findings are in the [main README](../README.md).

Run every command from `f2/`. Steps marked GPU need a graphics card (about 5 GB for 2B, 9 GB for 3B, 16 GB for 7B);
the analysis steps run on a CPU and read the evaluation results committed under `out/`.

## 1. Data format

Generated images are not in the repository. By default they go to `data/f2/` at the repository root; set the
environment variable `F2_DATA` to use another folder.

```
data/f2/
  bases/<model>/<scene>_k<seed>.png                    letter-free base scenes
  <dataset>/<scene>_<letter>_k<seed>_L<level>.png      512 × 512 RGB PNG
  <dataset>/meta.csv                                   one row per image
```

- **Level 0 has no letter** and is otherwise processed exactly like the other levels (for redrawn sets, level 0 is
  redrawn too). It measures false alarms and calibrates each model's letter preferences.
- **All levels of one (scene, letter, seed) share the noise seed**, so levels differ only in letter strength.
- **The four answer options depend only on the file name** (`common.options_for`): an image gets the same question in
  every dataset and from every model, so answers can be paired image by image.
- Only the ten letters A E H K M O R S T X are used.

## 2. Datasets

| Dataset | Folder | How it is made | Size | Used in |
|---|---|---|---|---|
| Graded set | `land2-qsc1024_sdxl` | SDXL + QR Code Monster ControlNet; the control image is a soft-edged dark letter on gray; only the conditioning scale changes (1.0–2.25, levels 1–6) plus a letter-free level 0. Text-to-image from 100 landscape captions (`out/land/bases.csv`) × 2 seeds, no photo pixels | 200 scenes × 7 levels = 1,400 | E3, E4, E9, E10 |
| Formal set, painted | `formal-paint_sd15` | SD1.5 forest and snow bases; the letter region is darkened (7 strengths, 0–1.0); the background is identical at every level | 2 scenes × 10 letters × 10 seeds × 7 levels = 1,400 | E5, E6, E9 |
| Formal set, disguised | `formal-i2i0.7_sd15` | The same darkening, then the whole image is redrawn with img2img at strength 0.7, so the dark letter becomes shadowed trees or dark rock | 1,400 | E6, E9 |
| Formal controls | `formal-mix-*_sd15` | Only the letter region is swapped between the painted and disguised versions | 1,400 each | E6 control |
| Hidden icons | `icons-paint_sd15` | Ten Material Symbols icons instead of letters, same bases and strengths as the formal set | 1,400 | E7 |
| Structure set (E8) | `curated_gpt` | Scenes generated and edited with an OpenAI GPT image model (no third-party photos): L1 builds a letter from scene structures, L0 makes a comparable edit without a letter; picked by the team | 110 pairs | E8, E9, E10 |

The structure set is attached to the repository's GitHub release `dataset`. It was generated entirely with an OpenAI
GPT image model and contains no third-party photos. The other sets can be regenerated with the commands below.

## 3. Evaluation protocol

All 4-way evaluations follow `eval_f2.py`; the scripts for other models (`eval_3b.py`, `eval_7b.py`, ...) keep the same
rules:

- **Two views with the same token count.** The native view is the image resized to 448 × 448. The 32 px view is
  box-downsampled to 32 × 32 and enlarged back to 448 × 448 (bilinear). Both give 256 visual tokens; only their
  frequency content differs.
- **Options are letters**, and the model answers with the letter. We read the next-token probabilities of the four
  option letters and take the highest. Their total should be ≥ 0.9; otherwise the model is not answering the question.
- **Calibration.** On the level-0 images of the same dataset and view we estimate the model's mean preference for each
  letter and subtract it before comparing (`coco_screen.load_eval()` returns `correct` already calibrated). Every
  dataset therefore needs a level 0.
- **Clean-letter check first.** Black letters on white must reach ≥ 95% accuracy in both views with option mass ≥ 0.9
  (`python eval_f2.py --sanity`; results in `out/sanity/`).

```python
import coco_screen as cs
ev = cs.load_eval("land2-qsc1024_sdxl", "qwen2vl2b")   # "qwen25vl3b" for 3B, "qwen2vl7b" for 7B
# each row has level, view (native / 32px), letter and correct (calibrated, 0 or 1)
```

`load_eval()` also gives `correct_raw`, the uncalibrated answer (argmax of the raw option log-probabilities);
`squint_stats.py raw` and `eval_tokens.py analyze` report both, so that no conclusion rests on the calibration.

Detection without options (`eval_detect.py`) asks a yes / no question and scores it as log P(Yes) − log P(No); level 0
gives the false-alarm rate, and the analysis also reports the AUC and the hit rate at a 5% false-alarm cut.

## 4. Rerunning each experiment

| Experiment | Generate (GPU) | Evaluate (GPU) | Analyse (CPU) |
|---|---|---|---|
| E1 clean letters | — | `python eval_f2.py --sanity`; likewise `eval_3b.py`, `eval_7b.py` | results in `out/sanity/` |
| E2 F1 2×2 | — | `cd ../f1 && python run_2x2.py --seeds 10`; 3B: `run_2x2_3b.py`; window attention: `run_2x2_window.py` | results in `f1/out/2x2_n100*/`, `f1/out/2x2_window_3b/` |
| E3 graded 2×2 | — | `python eval_tokens.py --model 2b --sanity land2-qsc1024_sdxl` (also 3b, 7b) | `python eval_tokens.py analyze land2-qsc1024_sdxl` → `out/e2/` (calibrated and raw; scene-bootstrap intervals and a GEE model clustered by scene) |
| E4 accuracy by level | `python qs_scale.py run` | included in `run` (2B); 3B: `python eval_3b.py land2-qsc1024_sdxl`; 7B: from the E3 run (`eval_tokens.py --model 7b`, which includes both views) | `python qs_scale.py analyze [--vlm qwen25vl3b]` → `out/qsc/` |
| E4b thresholds, E5 same background, results without calibration | — | — | `python squint_stats.py` (or one of `threshold`, `detail`, `samebg`, `raw`) → `out/stats/report_<command>.txt` |
| E6 painted vs disguised | `python formal_camo.py gen paint`; `gen illusion`; controls: `python formal_mix.py make` | `python eval_f2.py <dataset>`, then `python qc_report.py <dataset>`, `python semantic.py <dataset>` | `python formal_camo.py analyze [--vlm qwen25vl3b]` → `out/formal*/` (needs the images); `python formal_mix.py analyze` |
| E7 hidden icons | `python icons.py fetch`; `python icons.py paint` | `python eval_icons.py --model 2b --sanity`; `python eval_icons.py --model 2b icons-paint_sd15`; IllusionBench sample: `ib-fetch`, then `--ib` | `python eval_icons.py analyze` → `out/icons/` |
| E8 structure set | `python curated.py prep <folder>` | `python eval_f2.py curated_gpt` (likewise 3B, 7B) | `python curated.py analyze curated_gpt`, `python curated.py pairs curated_gpt` → `out/curated/` |
| E9 ten views | — | `python eval_views.py run --model 2b --sanity` (also 3b, 7b) | `python eval_views.py analyze`, `observer`, `freq`, `fig` → `out/views/` |
| E10 no options | — | `python eval_detect.py sanity --model 2b`; `python eval_detect.py run land2-qsc1024_sdxl --model 2b`; Qwen4-Max: `eval_api.py` (set `DASHSCOPE_API_KEY` first) | `python eval_detect.py analyze land2-qsc1024_sdxl` → `out/detect/` |
| E11 layer probes | — | `python probe_layers.py extract` | `python probe_layers.py probe`, `fig`, `gap` (probe vs the model's answer by level) → `out/probe/` |
| Figures | — | — | `python make_figs.py` → `out/figures/`; example images: `python make_media.py` → `out/figures/media/` (needs the images) |

The batch scripts we ran on AWS are in `aws/`; see the main README.

## 5. Generation settings

- 25 steps, CFG 7.5, DPM++ 2M Karras, fp16. SDXL generates at 1024 px, SD1.5 at 512 px; every image is saved at
  512 × 512.
- The negative prompt is `common.NEGATIVE` (it excludes text, letters and similar words).
- Pipelines are built and run in `models.py` (`load()`, `generate()`). The smallest example for one graded image:

```python
from models import load, generate
import subtle_screen as ss
pipe = load("sdxl", "controlnet")
ctrl = ss.control_soft("A", 128)        # soft letter control image
img = generate(pipe, caption, seed, image=ctrl, controlnet_conditioning_scale=1.5)
```
