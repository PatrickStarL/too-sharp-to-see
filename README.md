# Too Sharp to See: When Blurring Helps VLMs Find Hidden Letters

16-824 Visual Learning and Recognition（Fall 2026）课程项目。成员：Jinyue Chen、Sixian Ding、Yihui Jin、Qingyang Ma。

视觉语言模型（VLM）常常看不出藏在场景纹理里的大字母；把图缩小到 32×32 再放大回原尺寸（视觉 token 数不变），反而能看出来。本项目用难度可调的生成图，回答三个问题：

- **门槛**：字母要多明显，模型才认得出？缩小能把门槛降多少？
- **原因**：缩小有效，是因为细节少了，还是 token 少了？（2×2 设计）
- **边界**：字母被伪装成物体、由场景结构构成、或者不给选项时，缩小还有没有用？

评测模型：Qwen2-VL-2B、Qwen2-VL-7B、Qwen2.5-VL-3B，无选项检测另测 Qwen4-Max（API，子集）。

## 主要结论

| 问题 | 结论 | 关键数字 |
|---|---|---|
| 门槛 | 缩小明显降低门槛 | 准确率 0.625 的档位，原图 → 32px：2B >6 → 3.9，3B >6 → 4.9，7B 5.8 → 3.7 |
| 原因 | 主要是细节，token 数影响小 | 照片 2×2：去掉细节 +0.15 至 +0.23（p < 1e-13），token 256 → 16 只有 −0.08 至 +0.06；噪声图上 3B 必须两者都做 |
| 边界 | 不是所有字母都有效 | 画上去、分级集：明显提升；伪装成物体：有提升但仍低于画上去（32px 0.46–0.64 vs 0.86–0.93）；由场景结构构成（E8）：没有明显提升（2B 0.59 → 0.58） |
| 无选项 | 缩小让模型自己报出更多字母，但 7B 误报上升 | 第 4 档说"有"：2B 21.5% → 62%，7B 38% → 91%，Qwen4-Max 48% → 66%；误报 7B 0.5% → 17% |

细节和每个实验的报告见下面"实验结果"。

## 目录

| 位置 | 内容 |
|---|---|
| `demo/` | F1 程序化刺激、F1 上的 2×2、HC-Bench 复现、旧 ControlNet 生成 |
| `f2/` | F2（自然场景藏字母）：生成方法、难度指标、Qwen 评测、各项分析；格式标准见 [f2/README.md](f2/README.md) |
| `f2/aws/` | 在 AWS 上跑的脚本 |
| `f2/out/` | 各方法和各实验的结果：评测 CSV、`report.txt`、指标图、对照图；`figs_B/` 是汇报用图 |
| `f2/archive/1125_digits/` | 11-25 加数字的试跑代码快照 |
| `proposal/` | 提案的 LaTeX 源文件和 PDF |
| `planning/` | 提案前的方案和文献调研（存档） |
| [1126TASKS.md](1126TASKS.md)、[1127GUIDE.md](1127GUIDE.md)、[TASK2_README.md](TASK2_README.md) | 过程记录：11-24 的方法筛选计划、11-27 的分工指南、任务 2 的报告 |
| `data/` | 生成的原图，不进 git（见"数据"） |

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
| `f2/eval_detect.py` | 无选项检测：yes/no 三种问法（form、light、any）加不给选项的报字母（name）；`sanity` 干净字母自检，`run` 评测（2B、7B），`analyze` 出误报率、AUC 和 5% 误报下的命中率；输出 `f2/out/detect/` |
| `f2/eval_api.py` | 同样的无选项检测，通过 OpenAI 兼容接口调用 Qwen4-Max（分级集子集）；API key 只从环境变量 `DASHSCOPE_API_KEY` 读取 |
| `f2/b_figs.py` | 汇报定稿图（复用 `slide_figs.py`）：E2–E6，输出 `f2/out/figs_B/` |
| `f2/method_inpaint_guided.py`、`f2/method_inpaint_calibrated.py` | 11-26 的两种 SD1.5 inpainting 变体（引导式、按难度校准），结果在 `f2/out/inpaint-guided_sd15/`、`f2/out/inpaint-calibrated_sd15/` |
| `f2/archive/1125_digits/` | 11-25 过夜试跑的冻结快照：加入数字 2–9 的 `common.py`、`eval_f2.py`、`qc_report.py` 等，以及 `overnight.py`、`method_cn_redraw.py`、`explore_guided_i2i.py`、`make_site.py`、`diag_letter_only.py`。和 `f2/` 里的同名模块不兼容，只用来复现 `f2/out/overnight/` 和 `f2/out/explore_guided/` |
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

## 实验结果

所有四选一实验：选项直接写字母，读 4 个字母 token 的概率；用同一文件夹第 0 档（无字母）的图做偏好校准；随机水平 0.25。两种视图都是 448px、256 个 token，"32px" 是先缩到 32×32 再放大回 448。

| 编号 | 实验 | 结果 | 报告 |
|---|---|---|---|
| E1 | 干净字母自检 | 每种视图 30/30，16 个 token 也全对 | `f2/out/sanity_*.txt`、`f2/out/views/sanity_*.txt` |
| E2 | F1 噪声图 2×2（十选一，每格 100 张） | 2B：原图 0.26 / 只去细节 0.72 / 只减 token 0.39 / 都做 0.89；3B：0.12 / 0.18 / 0.10 / 1.00 | `demo/out/2x2_n100*`、`demo/out/2x2_window_3b/report.txt` |
| E3 | 分级集 2×2（第 3–5 档，每格 600 张） | 去掉细节 +0.22–0.23（2B）、+0.15–0.16（3B）、+0.23（7B）；减 token −0.08 至 +0.06 | `f2/out/e2/report_land2-qsc1024_sdxl.txt` |
| E4 | 分级曲线（200 场景 × 7 档） | 32px：2B 0.22 → 0.90，3B 0.28 → 0.82；原图最高 2B 0.62，3B 0.41 | `f2/out/qsc/report_1024*.txt` |
| E4b | 门槛 | 32px：7B 3.7、2B 3.9、3B 4.9 档；原图：7B 5.8，2B、3B 到第 6 档未达到 | `f2/out/stats/report.txt` |
| E5 | 同背景对照（只变字母） | 第 3 档：原图 0.51，32px 0.89 | `f2/out/stats/report.txt` |
| E6 | 画上去 vs 伪装成物体（166 对严格配对） | 32px：画上去 0.93 / 0.86 / 0.92，伪装 0.46 / 0.59 / 0.64（2B / 3B / 7B） | `f2/out/formal*/report.txt` |
| E7 | 图标代替字母、IllusionBench-ICON 抽样 | 图标第 2–4 档眯眼增益 +0.26 / +0.17 / +0.31；IllusionBench 2B 0.39 → 0.69 | `f2/out/icons/report.txt` |
| E8 | 由场景结构构成的字母（110 对） | 缩小无效：2B 0.59 → 0.58，3B 0.53 → 0.45，7B 0.63 → 0.55 | `f2/out/curated/report_curated_gpt.txt` |
| E9 | 10 种视图（96–16px、只留高频、灰度） | 原图准确率接近"只留高频"；最佳尺度因字母类型而异；像素模板观察者在所有视图都是 1.00 | `f2/out/views/report.txt` |
| E10 | 无选项检测 | 见"主要结论"；E8 上没有明显增益，7B 误报上升 | `f2/out/detect/report_*.txt` |

还没完成：逐层探针（`f2/probe_layers.py` 已写，结果未提交）；非 Qwen 模型。

## 数据

- 原图都不在 git 里（`data/` 被忽略）。脚本按 `f2/README.md` 的约定生成到 `data/f2/`，也可以用环境变量 `F2_DATA` 指到别处。
- **E8 精选集**（110 对、220 张 512×512 PNG 和元数据）作为本仓库的 GitHub release `dataset` 附件发布（`curated_candidates_512.zip`）。图由 gpt-image-2.6 生成。
- 照片底图只存链接和文字描述：`f2/out/coco/bases.csv`（COCO 2017 验证集）、`f2/out/land/bases.csv`（Unsplash Lite）。第一次运行时自动下载到 `data/f2/bases/`。

## 版权和第三方许可

本仓库只包含本组的代码、结果数字和本组生成的图。下面这些第三方内容**没有**放进仓库，使用时请遵守各自的条款：

| 内容 | 用途 | 仓库里存了什么 | 条款 |
|---|---|---|---|
| COCO 2017 val 照片 | 多场景筛选的底图 | 图片链接和 caption | 图片按 Flickr 上各自的授权；标注为 CC BY 4.0（见 cocodataset.org 的 Terms of Use） |
| Unsplash Lite 照片 | 风景底图 | 图片链接和描述 | Unsplash Lite Dataset 条款，不允许再分发数据集 |
| HC-Bench | 复现缩小效果 | 只有准确率和图表 | 见数据集页面 `JohnnyZeppelin/HC-Bench` |
| IllusionBench-ICON | 图标对照（960 张抽样） | 抽样编号和评测结果 | CC BY-NC 4.0 |
| Material Symbols | 藏图标实验 | 不含 SVG（放在 `data/icons/`） | Apache 2.0 |
| 论文、课程材料 | 文献调研 | 不含 PDF（`planning/pdf/` 被忽略） | 各自版权 |

用到的模型（Stable Diffusion 1.5、Realistic Vision V5.1、SDXL、QR Code Monster、CLIP、Qwen2-VL、Qwen2.5-VL）都从 Hugging Face 下载，许可以各自的 model card 为准。生成图和评测结果的使用也受这些许可约束。

为避免把照片像素放进仓库，以下文件只在本地生成、不进 git：`f2/out/coco/*.jpg`、`f2/out/land/*.jpg`（照片拼图和对照图）、`f2/out/explore/*hcbench*`（HC-Bench 样图）。
