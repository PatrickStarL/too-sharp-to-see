# 16-824 Final Project: Global-Shape Blindness in VLMs

VLM 看不出藏在纹理里的大字母，但把图缩小（token 数不变）就能看出来。本项目用难度连续可调的图片，测量多个开源 VLM 的识别阈值，判断缩小有效的原因，并找出隐藏信息在模型哪一层丢失。

**当前任务和时间线：[1126TASKS.md](1126TASKS.md)**

## 目录

| 位置 | 内容 |
|---|---|
| [1126TASKS.md](1126TASKS.md) | 本周任务、数据统计表、时间线 |
| `f2/` | F2（自然场景隐藏字母）的工具：底图生成、生成方法、难度指标、Qwen 评测、质检报告；模型和脚本见下面"F2 的模型和脚本" |
| `f2/aws/` | 在 AWS 上跑的脚本（结束前留 5 分钟同步结果，然后自动关机） |
| `f2/out/` | 每种 F2 方法的对照图、指标图，以及汇总表 `summary.csv`；`explore/` 是 11-23 的探索图 |
| `demo/` | 提案阶段的实验代码和结果（F1 刺激、2×2、HC-Bench、旧 ControlNet 生成） |
| `proposal/` | 提案的 LaTeX 源文件和 PDF |
| `planning/` | 提案前的方案、选题和文献调研（存档，不再更新）；`planning/pdf/` 放论文和课程说明，只在本地，不进 git |
| `meetings/` | 会议记录，只在本地，不进 git |
| `data/` | 生成的原图，不进 git |

## demo/ 里的文件

| 文件 | 作用 |
|---|---|
| `stimuli.py` | F1 程序化刺激：隐藏字母、混合图、小字母对照。`f2/` 也用它画字母 |
| `run_vlm.py` | Qwen2-VL-2B 在 F1 上的初版实验（10 选 1） |
| `run_2x2.py` | 2×2 实验：token 数 × 频率（F1） |
| `run_2x2_3b.py` | 同样的 2×2，换成 Qwen2.5-VL-3B（不改 `run_2x2.py`） |
| `run_hcbench.py` | 在 HC-Bench 上复现缩小效果（4 选 1） |
| `run_hcbench_3b.py` | 同样的 HC-Bench 实验，换成 Qwen2.5-VL-3B，结果在 `out/hcbench_3b/` |
| `run_2x2_window.py` | 3B 的窗口注意力对照（F1，同一批图）：448/224/112px 低通，以及 448px 时 32 层都改成全图注意力；结果在 `out/2x2_window_3b/` |
| `gen_controlnet.py` | 旧的 ControlNet 扫强度生成（SD1.5 + QR Code Monster），输出到 `E:/824_data/controlnet_sweep` |
| `out/` | 以上脚本的结果和图 |

## F2 的模型和脚本

### 模型（Hugging Face）

| 用途 | 模型 |
|---|---|
| 生成底座 | [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)（fp16） |
| SDXL 的 VAE | [madebyollin/sdxl-vae-fp16-fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) |
| ControlNet（qr 和 qs 共用） | [monster-labs/control_v1p_sdxl_qrcode_monster](https://huggingface.co/monster-labs/control_v1p_sdxl_qrcode_monster) |
| SD1.5 版 ControlNet（柔和控制图下画不出字母，qs 不用） | [monster-labs/control_v1p_sd15_qrcode_monster](https://huggingface.co/monster-labs/control_v1p_sd15_qrcode_monster)（子文件夹 `v2`） |
| 评测 | [Qwen/Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct)、[Qwen/Qwen2-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct)、[Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) |

### 生成设置

- 25 步，CFG 7.5，DPM++ 2M Karras 调度器，fp16。SDXL 原生尺寸 1024，`qs_scale.py` 也用 1024（`--px`）。768 的试点在高强度下出现拼贴和发白，字母也更弱，已停用。所有图都存成 512×512。
- 负面提示词见 `common.py` 的 `NEGATIVE`，里面禁了 text、letters 等词。
- 控制图有两种：
  - **qr**：灰底 128 上的锐利黑字母（`coco_screen.control_image`）。
  - **qs**：灰底 128 减去"暗度 × 字母掩模"，字母边缘模糊 0.05（`subtle_screen.control_soft`）。
- 第 0 档是同一种子、没有字母的图。qs 的第 0 档用平灰控制图。
- qr 和 qs 都只用底图的文字描述做文生图，不用照片本身，所以生成的图里没有 Unsplash 像素。
- 速度（AWS L4，SDXL + ControlNet）：1024px 每张约 15 秒，768px 每张约 8.3 秒。

### 脚本

| 文件 | 作用 |
|---|---|
| `f2/models.py` | 模型配置、`load()` 加载管线、`generate()` 生成一张图 |
| `f2/common.py` | 字母掩模 `mask()`、负面提示词、文件命名、选项生成 |
| `f2/coco_screen.py` | 多场景筛选：COCO 40 张 + 风景 100 张（`--set land`），多种生成方法；评测、打分、汇总 |
| `f2/subtle_screen.py` | 11-28 的柔和字母筛选：qs1.1 / qs1.5（暗度 0/32/64/128）、柔和叠加、叠加后重绘 |
| `f2/qs_scale.py` | 分级数据集：qs 控制图暗度固定为 128，控制强度 1.0–2.25 共 6 档，外加第 0 档；200 张底图（100 条描述 × 2 个种子），共 1,400 张 |
| `f2/eval_f2.py` | Qwen2-VL-2B 四选一评测，原图和 32px 两种视图（都是 448px、256 个 token） |
| `f2/eval_7b.py`、`f2/eval_3b.py` | 同样的评测，换成 Qwen2-VL-7B、Qwen2.5-VL-3B（不改 `eval_f2.py`） |
| `f2/squint_stats.py` | 只用 CPU 的分析：门槛估计（按场景重抽样求区间）、同一档内细节和准确率的关系、正式集同背景对照；输出 `f2/out/stats/` |
| `f2/eval_global.py` | Qwen2.5-VL-3B 在分级集上改成 32 层都做全图注意力（原图和 32px），和原版比；`analyze` 出逐档对比 |
| `f2/icons.py` | 藏图标（代替字母）：Material Symbols 填充版剪影（Apache 2.0，SVG 在 `data/icons/material_symbols/`），按字母平均面积归一化；`screen` 出候选图和两两相似度，`paint` 生成"画上去"试点集 `data/f2/icons-paint_sd15/`（正式集同样的 20 张底图和 7 个幅度） |
| `f2/eval_icons.py` | 图标评测：答案是物体名这个 token（和字母同样读法与校准）；`--sanity` 干净剪影自检，`--ib` 测 IllusionBench-ICON 抽样（960 张，CC BY-NC 4.0，`ib-fetch` 下载），`ideal` 算像素参照观察者 v，`analyze` 出 `f2/out/icons/report.txt` |
| `f2/slide_figs.py` | 汇报用图的底稿（只用 CPU）：分级曲线、门槛、两张 2×2、同背景对照、画上去 vs 藏成物体和配对样图；输出 `f2/out/slides/`，每张图配一份同名 CSV |
| `f2/curated.py` | 精选集（E8+）：`prep <文件夹>` 把交来的图裁成正方形、存成 512px PNG、写 meta.csv，放到 `data/f2/curated_gpt/`；评测后 `analyze` 出准确率和配对检验，`sheet` 出案例页 `f2/out/curated/cases_<name>.jpg` |
| `f2/eval_views.py` | 11-30：四类字母（画上去、QR、伪装、E8 结构字母）× 10 种视图（原图、96–16px、只留高频、灰度、灰度 32px）。`run --model 2b/3b/7b` 评测（GPU），`observer` 像素观察者（四选一、自己选模糊档），`freq` 字母能量落在低频的比例，`analyze` 出报告，`fig` 出三张图；输出 `f2/out/views/`。`sheet` 出的样图含 E8 的图，不进 git |
| `f2/probe_layers.py` | 11-30：Qwen2-VL-2B 逐层线性探针。`extract`（GPU）抽像素、编码器各层、merger、语言模型各层的特征（4×4 池化，`.npz` 很大，不进 git），`probe`（CPU）按底图分组 5 折交叉验证，`fig` 出图；输出 `f2/out/probe/` |
| `f2/eval_tokens.py` | 照片上的 2×2（token 数 × 细节）：5 种视图，448px 输入 256 个 token，112px 输入 16 个 token；`analyze` 出 2×2 表和配对检验 |
| `f2/eye.py` | 肉眼可见度估计（只对明暗式字母可靠，对 qr 这类字母失效） |
| `f2/subtle_gallery.py` | 本地 HTML 图库，生成在 `data/` 下，不进 git |

生成一张 qs 图的最简写法：

```python
from models import load, generate
import subtle_screen as ss
pipe = load("sdxl", "controlnet")
ctrl = ss.control_soft("A", 128)       # 柔和字母控制图
img = generate(pipe, caption, seed, image=ctrl, controlnet_conditioning_scale=1.5)
```

### 在 AWS 上跑

AWS 机器（g6.xlarge）只有 16 GB 内存，一次只能跑一个模型任务。

1. 在本机把代码传上去：`rsync -av --exclude data --exclude .git --exclude __pycache__ squintVLM/ ubuntu@HOST:~/squintVLM/`，再把 `f2/aws/` 里要用的脚本传到 `~/`。
2. 在机器上后台运行，断开 SSH 也不会停：`setsid nohup ~/run_qsc.sh > ~/run_qsc.log 2>&1 < /dev/null &`
3. 日志里出现 "sync window" 后，有 5 分钟时间把结果 rsync 回本机（`data/f2/<文件夹>/` 和 `f2/out/<文件夹>/`），之后机器自动关机。

| 脚本 | 内容 |
|---|---|
| `f2/aws/run_qsc.sh [PX] [3b]` | `qs_scale.py`：先跑 40 张底图的试点，再跑其余 160 张；每段都包括生成、2B 评测、打分。加 `3b` 时接着跑 Qwen2.5-VL-3B（同 `run_3b.sh`） |
| `f2/aws/run_extra.sh [STEP ...]` | 1：F1 的 2×2 每格 100 张（2B）；2：同样用 3B；3：7B 跑分级集的 5 种视图。默认三步都跑，约 1 小时 |
| `f2/aws/run_more.sh [STEP ...]` | c：精选集用 2B、3B、7B 评测（需要先把 `data/f2/curated_gpt/` 传上去，没有就跳过）；w：`run_2x2_window.py`；g：`eval_global.py`；h：HC-Bench 用 3B；i：图标试点（生成 + 2B、3B、7B 自检和评测，需要把 `data/icons/` 传上去）；x：IllusionBench-ICON 抽样。默认全跑，约 1.5 小时 |
| `f2/aws/run_e2.sh [NAME ...]` | `eval_tokens.py`：2B、3B 各跑干净字母自检和 5 种视图，默认分级集 |
| `f2/aws/run_3b.sh` | Qwen2.5-VL-3B：干净字母自检，然后评测分级数据集和正式集的两组（画上去、重绘） |
| `f2/aws/run_1130_part{1,2,3}.sh` | 11-30 的三段接力：1 精选集 E8 用 2B、3B、7B，正式集两组用 7B；2 `eval_views.py` 三个模型；3 `probe_layers.py`（先 3 张图冒烟测试）。每段等上一段结束再开始，最后一段留同步窗口后关机 |

## 环境

```bash
conda create -n vlm824 python=3.11
# 先按自己的 CUDA 版本装 torch: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

已测试：RTX 3070 Laptop 8GB，Windows，torch 2.8 + cu126。Qwen2-VL-2B 用 bf16 约占 5GB 显存。模型第一次运行时会从 Hugging Face 下载。

`run_hcbench.py` 需要先下载 HC-Bench：

```bash
huggingface-cli download JohnnyZeppelin/HC-Bench --repo-type dataset
```

## 已有结果（Qwen2-VL-2B）

- **HC-Bench**（4 选 1，随机 0.25）：原尺寸 448px 时物体 0.34、文字 0.32；缩小后最高物体 0.82、文字 0.89。
- **2×2（F1，10 选 1，随机 0.10，强度 0.2）**：448px 原图 0.33，448px 模糊 0.83，112px 模糊 0.87，112px 保留纹理 0.33。强度 0.3 时四格是 0.67、1.00、1.00、0.93，只减少 token 也有明显帮助。所以只能说主要因素是纹理，不能说和 token 数无关。每格 30 张。
- **2×2（F1）补到每格 100 张**（`demo/out/2x2_n100*`，强度 0.20，四格顺序同上）：2B 0.26、0.72、0.89、0.39，去掉细节 +0.46 到 +0.50，减少 token 也有 +0.13 到 +0.17；Qwen2.5-VL-3B 0.12、0.18、1.00、0.10，只去细节或只减 token 都没用，两者都做才到 1.00。3B 的视觉编码器 32 层里有 28 层只在 112×112 像素的窗口里做注意力（`window_size` 112），112px 输入时整张图正好在一个窗口里，这可能是原因，还没验证。
- **F2**：生成方法还在比较，见 [1126TASKS.md](1126TASKS.md) 第三节。
- **F2 分级数据集**（`land2-qsc1024_sdxl`，200 张底图 × 7 档，每档 n=200，见 `f2/out/qsc/report_1024*.txt`）：32px 准确率随档位从 0.22 升到 0.90（2B）、0.28 升到 0.82（3B）；原图第 6 档才到 0.62（2B）、0.41（3B）。
- **照片上的 2×2**（分级集第 3–5 档，每格 600 张，见 `f2/out/e2/report_land2-qsc1024_sdxl.txt`）：去掉细节（112px → 32px 内容）准确率升 0.22–0.23（2B）、0.15–0.16（3B）、0.23（Qwen2-VL-7B），p < 1e-13；token 从 256 减到 16，变化只有 −0.08 到 +0.06，2B、7B 略降，3B 略升。
- **门槛**（`f2/out/stats/report.txt`，准确率 0.625 时的档位）：32px 下 7B 第 3.7 档、2B 第 3.9 档、3B 第 4.9 档；原图下 7B 第 5.8 档，2B、3B 在第 6 档以上。
- **正式集，Qwen2.5-VL-3B**（`f2/out/formal_qwen25vl3b/report.txt`）：在 v 相同的严格配对上，画上去的字母仍比重绘的字母好认（原图 0.74 对 0.32，32px 0.86 对 0.59）。但 3B 缩小后的提升在重绘字母上反而更大（+0.27 对 +0.12），和 2B（+0.12 对 +0.23）相反。
