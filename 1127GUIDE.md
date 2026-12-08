# F2 指南和样本生成分工（11-27）

* **分支：** `baseline`。它包含 Qingyang 11-25 到 11-27 的全部 F2 代码和结果，下面的命令都基于这个分支。
* **这份文件给谁看：** 组里四个人。读完应该能做到三件事：知道 F2 现在做到哪一步；在自己的 GPU 上跑分到的那份数据；按约定把结果交回来。
* **本周目标：** 周五（11-27）每人跑一批样本，周六（11-28）一起 review，选定正式数据用哪种生成方法、哪个模型、哪种 prompt。

## 0. 一页总结

1. **原来的难度指标 `lp_signal` 有三个缺陷：**
   * 不同场景之间不可比。强度 0.25 时，forest 和 village 的分数差不多，但 Qwen 在 32px 下 forest 答对 0.83，village 是 0.00。
   * 会饱和。
   * 只有一个维度，分不清字母是被"涂黑"了还是被"伪装"了。

   现在的做法是把难度拆成两个维度：**信号**（ideal observer 的 v）和**伪装**（纹理差 `tex_gap`、CLIP 语义差 `sem_gap`）。
2. **生成方法分两种：**
   * **涂黑：** 先把字母区域压暗，强度最高到 1.0。
   * **伪装：** 压暗之后再用 img2img 以 0.7 的强度重绘。暗的字母会被画成场景内容，比如阴影里的树。

   inpainting 不行：SD 会把字母区域的亮度补得和周围一样，字母就消失了。
3. **正式实验结论：眯眼能救回涂黑的字母，救不回伪装的字母。**
   * 数据：forest 和 snow，每个条件 1,400 张。
   * 在信号相同的 311 对配对图里，涂黑 → 伪装：原图准确率 0.59 → 0.32，32px 准确率 0.89 → 0.41（p < 1e-10）。
4. **还没解决的问题：**
   * 只有两个生成场景，而且 snow 一重绘，字母形状常常坏掉。
   * 生成模型只用了 SD1.5。
   * 整张图都被重绘，不只是字母区域。**已用 `formal_mix` 对照检查（11-27）：** 准确率下降完全来自字母区域被重绘（原图 0.71 → 0.32），重绘其余部分对原图准确率没有影响（0.32 vs 0.32，p = 1）；在 32px 下，重绘其余部分反而让字母更难认（0.48 → 0.39，p = 3e-8）。
   * 只测了 Qwen2-VL-2B 一个 VLM。

   **这次的样本就是为了解决前两个问题：** 换成两套真实照片作底图——40 张 COCO（复杂场景）和 100 张 Unsplash 风景（简单场景），在多个模型和多种写法上各跑一些。

## 1. 分支里有什么

### 1.1 相比 main 新增的内容

| 提交 | 内容 |
|---|---|
| `8b0ab04` | 11-25 pilot：强度范围扩到 1.0（`method_overlay_wide.py`）；inpainting 的几种试法（`method_inpaint.py`）；天花板检查（`sanity_blur.py`）；指标检验工具（`validate_metric.py`、`metric_check.py`、`demo/ideal_observer.py`） |
| `15a3b58` | 语义伪装分数（`semantic.py`）；"压暗强度 × 重绘强度"的扫描（`camouflage_check.py`） |
| `0f9ca33` | 正式实验脚本 `formal_camo.py` |
| `a1c08b5` | 正式实验结果（`f2/out/formal/`） |
| 11-27 新增 | `formal_mix.py`（2×2 对照）、`coco_screen.py`（多场景筛选）、`f2/out/coco/bases.csv`（40 张底图和 caption）、这份指南；修复 `models.py` 加载 RV5.1 时的报错（RV5.1 自带 DEIS 采样器配置，换成 DPMSolver 时要显式指定算法类型；SD1.5 和 SDXL 不受影响） |

### 1.2 结果在哪

| 位置 | 内容 |
|---|---|
| `f2/out/formal/report.txt` | 正式实验的全部数字：阈值、配对比较、挑出的伪装图集 |
| `f2/out/formal/psychometric.png` | 准确率随信号 v 变化的曲线，涂黑和伪装各一条 |
| `f2/out/formal/strict_pairs_sheet.jpg` | 166 对严格配对图（forest），**请每人肉眼看一遍**，判断人能不能认出字母 |
| `f2/out/camouflage/` | 压暗强度 × 重绘强度的扫描（3 个场景） |
| `f2/out/metric_check/`、`f2/out/validity/` | 指标检验：为什么 `lp_signal` 不能做主轴 |
| `f2/out/<方法名>/` | 每种方法各自的结果：Qwen 评测（`eval_qwen2vl2b.csv`）、像素指标（`metrics.csv`）、语义分数（`semantic.csv`）、对照图 |

原图（`data/f2/`）不进 git，正式实验的图在 Qingyang 的 AWS 和本机上。

### 1.3 主要数字（Qwen2-VL-2B，4 选 1，瞎猜是 0.25）

正式实验每一档的准确率，原图 / 32px。每个格子 200 张图（2 个场景 × 10 个字母 × 10 个 seed）：

| 压暗强度 | 0.11 | 0.25 | 0.4 | 0.55 | 0.75 | 1.0 |
|---|---|---|---|---|---|---|
| 涂黑 | 0.26 / 0.38 | 0.32 / 0.64 | 0.51 / 0.89 | 0.69 / 0.98 | 0.94 / 1.00 | 0.97 / 1.00 |
| 伪装（重绘 0.7） | 0.29 / 0.26 | 0.25 / 0.25 | 0.27 / 0.30 | 0.30 / 0.33 | 0.38 / 0.53 | 0.42 / 0.67 |

## 2. 架构和方法

### 2.1 流水线

```
底图：SD 生成的场景（bases/<模型>/），或 COCO 真实照片（bases/coco/）
  │
  ├─ overlay：把模糊的字母区域压暗，强度 amp       → 涂黑条件
  │    └─ img2img 重绘：强度 S，用 prompt          → 伪装条件
  │                                                （ControlNet 是另一条路：只用 prompt 和字母图生成，不用底图）
  ▼
data/f2/<方法>_<模型>/*.png + meta.csv
  ▼
eval_f2.py     Qwen2-VL-2B，原图和 32px 两种视图，4 选 1   → out/<名字>/eval_qwen2vl2b.csv
visibility.py  像素指标：tex_gap、lp_signal、tm_margin
semantic.py    CLIP 语义分数：sem_gap
demo/ideal_observer.py  信号 v
  ▼
分析：formal_camo.py / formal_mix.py / coco_screen.py analyze → out/<分析名>/report.txt + 图
```

### 2.2 数据约定（所有脚本都遵守）

* **文件夹名** 是 `<方法>_<模型>`。方法部分只能用小写字母、数字、`.` 和 `-`。模型是 `sd15`、`rv51`、`sdxl` 之一。
* **文件名** 是 `<场景>_<字母>_k<种子>_L<档位>.png`，每个文件夹有一个 `meta.csv`，每张图一行。
* **第 0 档** 没有字母，但要和其他档**走完全相同的处理**，比如重绘的方法第 0 档也要重绘。它有两个用处：做"无字母"的参照，以及给 Qwen 做偏好校准。
* **同一组的所有档位用同一个噪声种子。** 一组指同场景、同字母、同 seed。这样档位之间只有字母强度不同。
* **4 个选项由文件名决定**（`common.options_for`）。同名的图在任何方法下，题目都完全一样，所以不同方法可以逐张配对比较。
* 原图默认存在 `squintVLM/data/f2/`。想放到别的盘，就设环境变量 `F2_DATA`。

### 2.3 生成方法和现状

| 方法 | 文件夹 | 做法 | 结论 |
|---|---|---|---|
| 叠加（旧） | `overlay_sd15` | 压暗，强度 ≤ 0.25 | 强度太低，Qwen 一直在瞎猜 |
| **涂黑** | `overlay-wide_sd15`、`formal-paint_sd15` | 压暗，强度到 1.0 | **可用。** 只改一个变量，准确率平滑上升，适合 RQ1 曲线和 RQ2 |
| inpainting | `inpaint-*_sd15` | 只重绘字母区域 | 不行，SD 会把亮度补平，字母消失 |
| 压暗后局部重绘 | `overlay-inpaint0.5_sd15` | 压暗，再 inpaint 0.5 | 和只压暗几乎一样 |
| **伪装** | `overlay-wide-i2i*_sd15`、`formal-i2i0.7_sd15` | 压暗，再整图 img2img | **forest 可用**；snow 字母常被改坏；难度不能靠强度精确调，要"先生成、再测量、再挑图" |
| ControlNet v0 | `controlnet-v0_sd15` | QR Code Monster | 整张图跟着强度一起变，不适合作难度轴；这次在 COCO 上重新看一次 |

### 2.4 Qwen 评测（`eval_f2.py`）

* **两种视图，token 数相同（都是 256）：**
  * 原图：缩放到 448×448。
  * 32px：先缩到 32×32，再放大回 448，相当于"眯眼"。
* **4 选 1，选项直接写字母。** 读 Qwen 对 4 个选项字母的概率，取最高的那个。
* **校准：** 用同一文件夹、同一视图下第 0 档（无字母）的图，估出 Qwen 对每个字母的平均偏好，答题时先减掉偏好再取最大（`qc_report.load_eval`）。所以**每个文件夹都必须有第 0 档**。

### 2.5 指标

两类分数分开看：v 衡量"图里有多少字母信号"，`tex_gap` 和 `sem_gap` 衡量"字母伪装得多好"。两个伪装分数都减去了同组第 0 档的值，**数值越低，伪装得越好**。

* **信号 v**（`demo/ideal_observer.py`）：
  * 设想一个知道字母位置和大小的理想观察者，手里有 10 个字母的模板。
  * 把图和模板用 6 种程度一起模糊，算真字母模板和图的相关，减去 9 个错字母里最高的那个相关，得到一个余量。v 是 6 种模糊程度下最大的余量。
  * 无字母的图有 99% 的 v 低于 0.114。干净字母图的 v 也只有 0.25（K、X、S、E）到 0.61（T）。
  * v 适合判断"有没有字母信息"。但它在 0.2 左右就饱和，**不能**用来给强信号的图排难度。
* **纹理差 `tex_gap`**（`visibility.py`）：
  ```
  E = (亮度 − 2px 高斯模糊后的亮度)²
  tex_gap = |ln(字母内的 E 均值 / 字母外的 E 均值)| − 第 0 档的同一个值
  ```
* **语义差 `sem_gap`**（`semantic.py`）：
  ```
  取 64×64 的小块（字母内 ≥ 70% / 字母外 ≤ 2%），每块和场景 prompt 算 CLIP 相似度（×100）
  sem_gap = (字母外均值 − 字母内均值) − 第 0 档的同一个值
  ```
  `coco_screen.py` 把场景 prompt 换成了每张照片自己的 caption。
* **局限：** 伪装分数只解释了一部分。在配对图里，涂黑和伪装的 sem_gap 只差一点（5.13 vs 4.61），Qwen 准确率却差了一倍。另外，"人能不能认出字母"这件事，这几个分数都回答不了，要靠肉眼看。

## 3. 环境和运行

### 3.1 环境

```bash
git fetch origin
git checkout -b <你的名字>-coco origin/baseline
pip install -r requirements.txt      # torch 先按自己的 CUDA 版本单独装
```

* **torch 至少 2.6。** 新版 transformers 用低版本 torch 加载不了 CLIP 的权重，`semantic.py` 会报错。requirements 里写的是 2.8。
* **第一次运行会自动下载模型。** SD1.5 约 2 GB，RV5.1 约 2–4 GB，QR Code Monster 约 1.5 GB，CLIP 约 0.6 GB，Qwen2-VL-2B 约 4.5 GB。这些模型都不需要登录 Hugging Face。
* **底图不用另外下载。** 照片的地址在 `f2/out/coco/bases.csv` 和 `f2/out/land/bases.csv` 里，第一次运行时会自动下载、裁剪到 `data/f2/bases/coco/` 和 `data/f2/bases/land/`，需要能联网。Unsplash 的条款不允许再分发数据集，所以 git 里只存链接，原图不要传到公开的地方。

### 3.2 第一次运行先自检（在 `f2/` 目录下）

```bash
python eval_f2.py --sanity     # 白底黑字的干净字母，原图和 32px 都要 PASS
```

### 3.3 多场景筛选：`coco_screen.py`

一条 `run` 命令依次完成：生成 → Qwen 评测 → 打分 → 出对照图。Windows 和 Linux 都能用。已经生成好的图会跳过，所以中断了可以直接重跑。

```bash
cd f2
python coco_screen.py run sd15 --cfg a0.4,a0.55          # 只跑指定的条件（COCO 底图）
python coco_screen.py run sd15 --cfg a0.4,a0.55 --set land   # 同样的条件，风景底图
python coco_screen.py gen paint                          # 涂黑组（CPU，几秒），对照图里会多一列；风景加 --set land
python coco_screen.py analyze                            # 汇总所有已有结果 -> out/coco/report.txt、对照图
python coco_screen.py analyze --set land                 # -> out/land/report.txt
python coco_screen.py sheet --level 3                    # 只重画某一档的对照图
python coco_screen.py folders sd15                       # 列出本机已生成的文件夹
```

**两套底图**，用 `--set` 选，默认是 `coco`：

* **`coco`（复杂场景）：** 40 张 COCO 2017 验证集的照片，见 `f2/out/coco/bases.jpg`（`coco_screen.py analyze` 在本地生成；含 COCO 照片，不进 git）。
* **`land`（简单场景）：** 100 张 Unsplash Lite 的风景照，见 `f2/out/land/bases.jpg`（本地生成；含 Unsplash 照片，不进 git）。分 10 类：森林、河、湖、瀑布、山、海、沙漠、草地、雪、岩石，每类 10 张，每类里 10 个字母各出现一次。没有人、动物、建筑、车和文字，也没有黑白照片；有 7 张是肉眼检查后换掉的。prompt 用照片自带的一句描述，比如 `brown sand dune`。

COCO 底图的组成：

| 场景组 | 张数 |
|---|---|
| 自然：草地、森林、海边、雪地 | 16 |
| 城市 | 8 |
| 室内 | 8 |
| 近景：食物、动物群、花 | 8 |

COCO 的选图规则：人物占画面不超过 2%；画面里本身有文字的照片都排除了。每张底图配一个字母，10 个字母轮流用，所以每个字母出现 4 次。prompt 用这张照片的第一条 caption。

**条件**（`--cfg` 的名字）。压暗强度分 4 档：0、0.4、0.55、0.75。

| 条件 | 做法 | 想回答的问题 |
|---|---|---|
| `a0.4` `a0.55` `a0.7` `a0.85` | 压暗后重绘，强度 S；caption；原来的负向 prompt（里面有 "letters"） | 重绘强度多少时，字母既保得住、又伪装得好？ |
| `b` | 强度 0.7；负向 prompt 去掉 text、letters 这类词 | 原来的负向 prompt 是不是把字母冲掉了？ |
| `c` | 和 b 一样，正向加 `with deep dark shadows` | 能不能让暗的字母被画成阴影？ |
| `d` | 和 b 一样，正向加 `faintly forming the letter X`；第 0 档用不带字母的 caption | 在 prompt 里点名字母，效果会不会更好？ |
| `dleak` | 用 d 的 prompt，但**不压暗**（第 1 档） | 光靠 prompt，模型会不会自己把字母画出来？如果会，d 就不能用 |
| `qr` | ControlNet QR Code Monster；caption；控制图是灰底黑字；4 档是控制强度 0 / 0.8 / 1.1 / 1.4 | 组里原来的错觉方法，在多场景上效果如何？ |
| `qre` | 和 qr 一样，但控制只作用在前 60% 的步数 | 控制早点停，画面会不会更自然？ |

SDXL 的强度是 `a0.55`、`a0.7`、`a0.85`、`a0.9`：SDXL 在 0.7 时几乎不改原图，黑字母还压在画面上，所以 11-27 补了 0.85 和 0.9。其他条件和 SD1.5 一样。

每个条件每个模型：COCO 生成 160 张（40 × 4 档），风景 400 张（100 × 4 档）；`dleak` 分别是 80 张和 200 张。结果写在 `f2/out/coco-<条件>_<模型>/` 和 `f2/out/land-<条件>_<模型>/`：Qwen 评测是 `eval_qwen2vl2b.csv`，指标是 `scores.csv`。

**第一批结果（COCO，11-27）：** 下表是字母保住的图上 Qwen 的准确率；"眯眼增益" = 32px − 原图。完整表在 `f2/out/coco/report.txt`。

| 条件 | 字母保住的比例 | Qwen 原图 / 32px | 眯眼增益 |
|---|---|---|---|
| 涂黑（对照） | 0.90 | 0.66 / 0.87 | +0.21 |
| `b` SD1.5 / RV5.1 | 0.78 / 0.66 | 0.37 / 0.43、0.29 / 0.38 | +0.06、+0.09 |
| `c` SD1.5 / RV5.1 | 0.78 / 0.64 | 0.33 / 0.45、0.35 / 0.45 | +0.12、+0.10 |
| `d` SD1.5 / RV5.1 / SDXL | 0.79 / 0.72 / 0.91 | 0.60 / 0.65、0.58 / 0.64、0.85 / 0.85 | 约 0 |
| `a0.7` SDXL | 0.85 | 0.51 / 0.64 | +0.13 |
| `qr` SDXL，控制强度 1.4 | 0.88（全部 3 档） | 0.45 / 0.88（这一档的全部图） | **+0.43** |
| `qr` SDXL，控制强度 1.1 | | 0.33 / 0.55 | +0.22 |

* **b、c**（SD1.5、RV5.1）：暗的字母被画成场景里的物体（黑狗、公交车尾部、红绿灯），原图上藏住了，但眯眼也几乎救不回来。c 和 b 几乎一样。
* **d**：三个模型都会直接画出清楚的黑体字母，不是隐藏的字母，不能用。
* **dleak**：SD1.5 和 RV5.1 光靠 prompt 不会画出字母（准确率在随机水平）；**SDXL 会**（原图 0.47），所以 SDXL 上 d 更不能用。
* **SDXL img2img 0.7 太弱**：黑字母还压在图上（见本地生成的 `f2/out/coco/sheet_sdxl_L3.jpg`），已补跑 0.85、0.9。
* **ControlNet（qr，SDXL）目前最像"眯眼才看得出"**：原图准确率低，32px 高，字母区域的纹理和周围一致（tex_gap ≈ 0），CLIP 语义差也最小。但它不用底图，只按 caption 重新生成一张图；有些字母会被画成很显眼的物体（比如披萨上的大 M）。
* **qre 和 qr**：画面几乎一样（控制在前 60% 的步数就把构图定了），qr 在 32px 下更好认（强度 1.4 时 12 对 1 张）。
* 任务 3 要回答的就是：SD1.5 和 RV5.1 上的 ControlNet 也有这么大的眯眼增益吗？

**风景结果（11-27）：** 字母保住的图上 Qwen 的准确率，完整表在 `f2/out/land/report.txt`。

| 条件 | 字母保住的比例 | Qwen 原图 / 32px | 眯眼增益 |
|---|---|---|---|
| 涂黑（对照） | 0.95 | 0.83 / 0.98 | +0.15 |
| `b` SD1.5 / RV5.1 | 0.85 / 0.79 | 0.49 / 0.67、0.39 / 0.52 | +0.18、+0.13 |
| `c` SD1.5 / RV5.1 | 0.84 / 0.81 | 0.48 / 0.70、0.41 / 0.59 | +0.22、+0.18 |
| `d` SD1.5 / RV5.1 | 0.88 / 0.86 | 0.80 / 0.87、0.77 / 0.82 | 约 +0.06 |
| `a0.85` / `a0.9` SDXL | 0.75 / 0.64 | 0.44 / 0.55、0.40 / 0.47 | +0.11、+0.07 |
| `qr` SDXL（3 档合计） | 0.83 | 0.44 / 0.77 | **+0.33** |

* 风景比 COCO 简单：涂黑组的原图准确率是 0.83（COCO 是 0.66）。b、c 在风景上的眯眼增益也比在 COCO 上大。
* SDXL 用 0.85、0.9 重绘时，暗的字母会变成黑色的岩石拱门、山洞或黑色板子，字母形状常常坏掉。强度越高，字母保住的比例越低。
* SD1.5 的 b、c 在最高一档时，字母大多还是一块黑色的字母形剪影。
* `qr` 仍然最好：字母是用场景本身的材料拼出来的（绿地拼成的 E、树拼成的 A、沙丘里的 E），CLIP 语义差只有 0.2–0.5，其他条件是 3–4。控制强度 1.1 时是 0.43 / 0.79，1.4 时是 0.59 / 0.93。
* `dleak` 在风景上也在随机水平：SD1.5 和 RV5.1 光靠 prompt 不会画出字母。

### 3.4 其他脚本速查（在 `f2/` 目录下）

```bash
# 正式实验（forest/snow × 10 字母 × 10 seed × 7 档）
python formal_camo.py gen paint ; python formal_camo.py gen illusion
python formal_camo.py check formal-paint_sd15 formal-i2i0.7_sd15
python eval_f2.py <名字> ; python qc_report.py <名字> ; python semantic.py <名字>
python formal_camo.py analyze                       # -> out/formal/

# 2×2 对照（需要先有正式实验的图）
python formal_mix.py make ; python formal_mix.py analyze   # -> out/formal_mix/

# pilot 规格（3 场景 × A、K、R × 2 seed × 7 档）的单个方法
python method_overlay_wide.py --i2i 0.7 ; python check_data.py <名字> ; python eval_f2.py <名字> ; python qc_report.py <名字>
```

## 4. 样本生成分工（11-27）

### 4.1 分工

Qingyang 负责 prompt 写法，以及只能在 AWS 上跑的部分；这些已经在 AWS 上跑起来了。剩下的任务 1、2、3 由其他三位在群里各认领一个，把名字填进"认领"一列。显存不够的话，选要求低的那个。

| 任务 | 内容 | 命令（在 `f2/` 下） | 张数 | 显存 | 预计时间（8 GB 卡） | 认领 |
|---|---|---|---|---|---|---|
| **prompt 写法** + AWS 部分 | 方法 2：prompt 写法（SD1.5、RV5.1，两套底图）；2×2 对照 `formal_mix`；涂黑组的评测和打分；SDXL（COCO 全部条件；风景跑 qr、a0.85、a0.9）；汇总和 review 材料 | AWS 脚本自动跑 | 约 9,000 | 24 GB | AWS 上约 9 小时 | Qingyang |
| **任务 1** | 方法 1：重绘强度扫描，SD1.5 | `python coco_screen.py run sd15 --cfg a0.4,a0.55,a0.7,a0.85`<br>`python coco_screen.py run sd15 --cfg a0.4,a0.55,a0.7,a0.85 --set land` | 640 + 1,600 | ≥ 6 GB | 约 2.5 小时 | |
| **任务 2** | 方法 1：重绘强度扫描，RV5.1（写实版 SD1.5） | `python coco_screen.py run rv51 --cfg a0.4,a0.55,a0.7,a0.85`<br>`python coco_screen.py run rv51 --cfg a0.4,a0.55,a0.7,a0.85 --set land` | 640 + 1,600 | ≥ 6 GB | 约 2.5 小时 | |
| **任务 3** | 方法 3：ControlNet 错觉（QR Code Monster），SD1.5 和 RV5.1 | `python coco_screen.py run sd15 --cfg qr,qre`<br>`python coco_screen.py run rv51 --cfg qr,qre`<br>再各跑一遍，末尾加 `--set land` | 640 + 1,600 | ≥ 8 GB | 约 3 小时 | |

时间紧的话，先跑风景底图（`--set land`）：内容简单，更接近我们要的"藏在风景里的字母"。

开始前每人先跑一次 `python coco_screen.py gen paint` 和 `python coco_screen.py gen paint --set land`（CPU，几秒钟），这样自己的对照图里会有涂黑那一列作参照。涂黑组的评测和打分由 Qingyang 统一做。

先做完的人，可以开始第 5 节的"第二、三个 VLM"。

### 4.2 跑完之后怎么交

1. **提交结果。** 只加你自己那几个条件的文件夹，**不要**提交 `out/coco/`、`out/land/` 和两个涂黑组文件夹（`*-paint_sd15`），这些由 Qingyang 统一生成，避免冲突。下面的命令在仓库根目录 `squintVLM/` 下运行：
   ```bash
   git add f2/out/coco-a*_sd15 f2/out/land-a*_sd15          # 任务 1
   git add f2/out/coco-a*_rv51 f2/out/land-a*_rv51          # 任务 2
   git add f2/out/*-qr_* f2/out/*-qre_*                     # 任务 3
   git commit -m "F2 coco screen: <条件> on sd15 and rv51"
   git push -u origin <你的名字>-coco
   ```
2. **上传原图。** 把 `data/f2/` 下自己的 `coco-<条件>_<模型>` 和 `land-<条件>_<模型>` 文件夹打包，传到组里的网盘 `F2/coco_screen/`（只在组内共享）。对照图和合并分析要用到原图。
3. **在群里说一声。** Qingyang 会合并各分支，分别跑 `analyze` 和 `analyze --set land`，把汇总表和对照图放进 `f2/out/coco/` 和 `f2/out/land/`。

自己想先看结果的话，可以在本地跑 `python coco_screen.py analyze`，它只汇总你本机已有的条件。

### 4.3 review 看什么（11-28）

**先看数字**，在 `f2/out/coco/report.txt` 和 `f2/out/land/report.txt` 里：

| 列 | 意思 | 好的条件应该 |
|---|---|---|
| `surv` | 字母"保住"的比例：v 高于该字母无字母图的 99% 分位 + 0.02 | 高 |
| `native_s` / `32_s` | 只算字母保住的图，Qwen 原图和 32px 的准确率 | 原图接近瞎猜（0.25）；32px 也救不回来，这才是"错觉" |
| `tex` / `sem` | 伪装分数的中位数 | 低 |
| 和涂黑配对 | 同一张底图、同一档，涂黑 vs 这个条件 | 涂黑高、这个条件低，差距越大越好 |
| 按场景组 | COCO 分自然、城市、室内、近景；风景分 10 类 | 看哪类场景适合藏字母 |
| `dleak` | 不压暗、只靠 prompt 时的 v 和 Qwen 准确率 | 都接近无字母的水平；如果明显更高，说明 prompt 自己就把字母画出来了，d 条件作废 |

**再用肉眼看对照图**，在 `f2/out/coco/` 和 `f2/out/land/` 下的 `sheet_<模型>_L2.jpg` 和 `_L3.jpg`（`analyze` 在本地生成，含照片像素，不进 git）。每人给自己负责的条件打分：

| 条件 | 人眼能认出字母（0 认不出 / 1 勉强 / 2 能） | 画面自然（0 / 1 / 2） | 字母变成了明显的物体，比如湖、路 | 出现了真的文字 | 备注 |
|---|---|---|---|---|---|
| | | | | | |

**理想的条件**同时满足五点：字母保得住；人眼能认出来；Qwen 原图接近瞎猜；32px 也救不回来；画面自然。

## 5. 接下来的任务（按 12-02 展示倒排）

| 日期 | 任务 | 负责（建议） |
|---|---|---|
| 11-27（五） | 第 4 节的样本；每人看一遍 `f2/out/formal/strict_pairs_sheet.jpg` | 全员 |
| 11-28（六） | review，决定正式数据用哪个模型、哪个条件、哪些场景组 | 全员 |
| 11-28 至 11-29 | **正式 F2 数据：** 选定的条件，每个条件要有更多底图（比如 200 张 COCO 照片）和全部 10 个字母。按场景组分给四个人生成，再加涂黑对照 | 全员，按场景组分 |
| 11-28 至 11-29 | **第二、三个 VLM：** 给 `eval_f2.py` 接 Qwen2.5-VL-3B 和 InternVL3-2B（同样的 4 选 1，同样读字母概率，先过 `--sanity`），然后在正式集上跑。展示要求至少 2 个模型的曲线 | 先做完样本的人可以先开始 |
| 11-29 至 11-30 | **RQ2：** 在 F2 配对图上做 2×2（token 数 × 有无高频纹理），F1 上已经有结果（`demo/run_2x2.py`） | 待定 |
| 11-29 至 11-30 | **RQ3：** 在配对图上做逐层探针，找出涂黑和伪装的字母信息在哪一层开始分开 | 待定 |
| 11-30（一） | 汇总出图，做 slides 初稿 | 全员 |
| 12-01（二） | 排练，定稿 | 全员 |
| **12-02（三）** | **展示** | |

**正式数据生成前要确认的事：**
* 选定的条件在 `dleak` 下没有泄露字母；
* 选定的模型在至少两类场景上 `surv` 都够高；
* 正式数据按 2.2 的约定生成：第 0 档要有；同一组用同一个种子；涂黑对照和伪装条件用同一批底图。

## 附：常见问题

| 现象 | 处理 |
|---|---|
| `semantic.py` 报 `torch.load` 和 CVE 相关的错 | torch 版本低于 2.6，按 requirements 升级 |
| 显存不够（`CUDA out of memory`） | 关掉其他占显存的程序。SDXL 在显存不到 20 GB 时会自动把一部分模型放到内存里 |
| 跑到一半中断了 | 直接重跑同一条命令，已生成的图会跳过。评测和打分会对整个文件夹重算，几分钟就够 |
| 底图下载失败 | 检查网络；照片地址在 `f2/out/coco/bases.csv` 的 `coco_url` 列 |
| 想换模型存放位置 | 设环境变量 `HF_HOME`；原图位置用 `F2_DATA` |
