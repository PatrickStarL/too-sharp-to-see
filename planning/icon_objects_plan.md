# 隐藏物体（图标）数据方案

2026-11-29 草稿，供组内讨论。

## 1. 要回答什么

- **主问题：** 我们的三个结论在"藏起来的东西是物体"时是否仍然成立？
  - 三个结论是：主要靠去掉细节；缩小能降低门槛；藏成场景里的物体后，缩小也补不齐。
  - 之所以要验证，是因为字母属于文字，而 VLM 专门学过读字，有人会质疑结论只对字母成立。
- **和故事的关系：** 审核场景里藏的往往是符号。Hate in Plain Sight 的 62 条仇恨信息里，一部分就是仇恨符号。图标可以当无害的替身，第 3 页的审核 demo 也能直接用。
- **不做：** 不做"图标识别"的 benchmark。IllusionBench 已经做过（见第 2 节）。

## 2. 已有工作，先说清楚区别

| 工作 | 藏的东西 | 规模 | 有没有分档 | 和我们的区别 |
|---|---|---|---|---|
| IllusionBench（NeurIPS 2024 D&B）Illusion-ICON 子集 | 456 个 icons8 的 emoji 当控制图，分 6 个大类 | 11 种场景 × 4 档强度（0.85 / 1.05 / 1.25 / 1.40），共 20,064 张；SD1.5 + QR Code Monster；许可 CC BY-NC 4.0 | 有 4 档，但没有按档分析，也没有缩小实验 | 没有门槛、没有像素参照观察者、没有把细节和 token 分开、没有"画上去 vs 藏成物体"的对比 |
| HC-Bench（SemVink，EMNLP 2025） | 7 类物体 × 8 个 | 56 张藏物体的图 | 无 | 只有一个难度 |
| Hate in Plain Sight（ICCV 2025） | 62 条仇恨信息，包括文字和符号 | 1,571 张 | 无 | 只有安全动机，没有机制分析 |
| Now You See the Hate（arXiv 2607.19061）、ControlTrace（arXiv 2609.34807） | 同上 / 一般的隐藏内容 | — | — | 都是防御方法：多视图检索、恢复控制图。在把"缩小"讲成防御手段之前，要先读这两篇 |

**我们能讲的不同之处：**
- 用像素参照观察者的 v 把字母和图标放在同一把尺上比较：信号一样强时，藏起来的物体比藏起来的字母更难认，还是更容易？
- 门槛和"眯眼增益"；
- 2×2（去细节 vs 减 token）；
- 画上去 vs 藏成物体的配对。

## 3. 设计

### 3.1 选 10 个图标类（和 10 个字母对应）

**筛选标准：**
1. 常见物体，名字是单个英文词，并且在 Qwen 分词器里是单个 token。查过的结果如下（Qwen2-VL 和 Qwen2.5-VL 一样）：
   - 单 token：star, heart, house, car, tree, fish, bird, key, bell, apple, moon, plane, anchor, cup, hand, cat, dog, boat, sun, cloud, leaf, bolt, rabbit, horse, flower。
   - 不是单 token：airplane, umbrella, crown, lightning, butterfly。
2. 剪影粗、没有细部。细线在生成和缩小时都会消失，所以 key、bicycle 这类风险高。
3. 两两之间可以区分：把剪影模糊到 32px 的程度后算相关，相关太高的一对去掉一个（星星和太阳、猫和兔子要特别检查）。
4. 干净剪影自检：白底黑剪影，3 种大小 × 10 类，在原图、32px、16 token 三种视图下，3 个模型都要 ≥ 95%，选项概率之和 ≥ 0.9。做法和字母自检相同。
5. 不用品牌标志、不用任何仇恨或政治符号，也不用长得像字母的形状（比如圆环像 O）。

**初选：** star, heart, house, car, tree, fish, bird, bell, apple, moon。备选：anchor, cup, hand, boat, leaf, cloud, rabbit, horse, flower, plane。

**大小：** 按面积归一化，让每个图标的面积等于 10 个字母的平均面积。不能只按高度对齐，否则同一档的信号强弱会随形状变化。

### 3.2 图标来源调研

| 来源 | 规模 | 风格 | 许可 | 适合度 |
|---|---|---|---|---|
| **Google Material Symbols** | 每种风格约 3,000–4,000 个（官方没有给准确数，第三方统计不一致）；有 Outlined / Rounded / Sharp 三种，用 FILL 轴切换填充 | 统一的 24px 网格，填充版是干净的剪影 | Apache 2.0，不要求署名 | **首选**：许可最干净，风格统一 |
| **game-icons.net** | 约 4,100 个（数字来自 Iconify 镜像） | 粗的实心剪影，基本铺满画布 | CC BY 3.0，必须署名 | **备选**：剪影更粗，更适合 ControlNet；可以当第二种风格，检查结论是否依赖图标风格 |
| Twemoji / Noto Emoji / OpenMoji | 各约 3,600 个 emoji | 彩色；OpenMoji 有黑白线稿版 | CC BY 4.0 / Apache 2.0 / CC BY-SA 4.0 | 不太适合：彩色 emoji 取轮廓后多半是一团圆形 |
| Quick, Draw! | 345 类，约 5,000 万张手绘 | 众包线稿，风格差异大 | CC BY 4.0 | 可以拿来做"同一类多个样子"，但线条太细，要加粗填充 |
| MPEG-7 CE-Shape-1 | 70 类 × 20 个二值剪影 = 1,400 张 | 经典形状集，有旋转、缩放 | 没找到明确许可 | 不建议公开分发 |
| Icons-50 | 50 类，10,000 张 | 各厂商的 emoji | 没找到许可 | 不建议使用 |
| IllusionBench-ICON 的 icons8 emoji | 456 个 | 彩色 emoji | icons8 要求链接署名；数据集本身 CC BY-NC 4.0 | 只当外部测试集（见 3.3） |
| Iconify（工具，不是数据集） | 汇集了 150 多套开源图标，每套都标了许可 | — | 各套不同 | 用来批量下载 SVG |

**建议：** 用 Material Symbols 的填充版做主集；如果有时间，再用 game-icons 做一套第二风格。

### 3.3 生成：复用现有流程

| 集合 | 做法 | 规模 | 成本 |
|---|---|---|---|
| 画上去 | 和正式集一样：在现有 20 张底图上叠加图标，7 个幅度 | 20 × 10 × 7 = 1,400 张 | 只要 CPU，几分钟 |
| 藏成物体 | 在"画上去"的图上用 img2img 重绘，强度 0.7 | 1,400 张 | AWS 上 SD1.5，约 1 小时（估计值） |
| 分级 | 和分级集一样：SDXL + ControlNet 柔和控制图，7 档 | 先试点 20 条描述 × 7 档 = 140 张；正式 100 × 7 = 700 张 | 1024px 每张约 15 秒：试点约 35 分钟，正式约 3 小时 |
| 外部测试（可选） | IllusionBench-ICON，按强度分层抽约 1,000 张，比较原图和 32px | 1,000 张 | 评测约 10 分钟。如果数据集里带控制图，还能算 v（要先查 HF 上的文件） |

### 3.4 评测

- **复用 `eval_f2.py` 的做法：** 答案就是物体名这个 token。读 10 个名字的 log 概率，从中挑 4 个选项里最高的；在第 0 档（没有图标的图）上按类别减去偏好来校准，和字母完全一样。
  - 只换三样：类别列表、掩模函数、提示词。
  - 额外处理：模型可能回答首字母大写的 "Star"，所以把 star 和 Star 两个 token 的概率合起来（logsumexp）。
- **提示词：** "This image may contain a large object formed by the overall pattern of the scene. Which object is it? Options: star, car, bell, moon. Answer with one word."
- **视图：** 原图、32px；可选 5 种视图的 2×2（`eval_tokens.py`）。
- **模型：** 2B、3B、7B。
- **像素参照观察者：** 模板换成 10 个图标剪影，v 的定义不变；没有图标时的基线按类别分别取。

### 3.5 分析

1. 图标 vs 字母：按 v 分组比较，看信号一样强时，模型认物体是否比认字母更早或更晚。
2. 原图和 32px 的门槛，按模型分别算（同 E4b）。
3. 画上去 vs 藏成物体的配对（同 E6）。
4. 按类别看：哪些形状从缩小里得到的帮助最大。

## 4. 风险

- **名字偏好和同义词：** 比如 plane / airplane、house / home。用 4 选 1 加校准来处理；自检不过的类别直接换掉。
- **细部消失：** 第 3.1 节第 2、3 条筛选。
- **不同图标面积不同，同一档的信号不一样：** 用 v 对齐比较，不直接按档位比。
- **和 IllusionBench 重复：** 汇报和报告里只讲第 2 节列出的不同之处。
- **时间：** 汇报前最多做"画上去"的试点。
- **许可：** Material Symbols 是 Apache 2.0；game-icons 要署名；我们生成的图可以公开。IllusionBench 是 CC BY-NC，课程里用没有问题，但它的图放进 slides 要署名。

## 5. 时间线

| 日期 | 做什么 | 角色 | 资源 |
|---|---|---|---|
| 11-30 | 渲染 25 个候选剪影，算两两相似度，面积归一化，选出 10 个；写图标版评测（包一层 `eval_f2.py`，不改原文件） | A（或 D 帮忙选图标） | CPU，约半天 |
| 12-01 | 和 `run_more.sh` 一起开机：干净图标自检（3 个模型），"画上去"集用 2B、3B 评测 | A | GPU 约 20 分钟 |
| 12-01 | 结果好的话，做一页备用 slide："Icons behave like letters?" | B | — |
| 12-03–06 | 藏成物体的重绘、分级集先试点再正式、分析，写进报告 | A、D | GPU 约 4–5 小时 |

## 6. 已定（11-29）

- 图标用 **Material Symbols 填充版**。
- 汇报前先做"画上去"的试点；IllusionBench-ICON 当外部测试集。
- **选出的 10 类**（`f2/icons.py` 的 `ICONS`）：heart, house, car, bird, apple, moon, anchor, plane, key, rocket。
  - 选法：在 18 个候选里，选"模糊后两两相关最高的那一对"最低的一组。这组最高 0.736、平均 0.395，字母是 0.787 和 0.428，所以这组图标比字母更好区分。
  - 备选：star, sun, leaf, hand。干净图标自检不过的类别用备选替换。
  - 14 个名字的小写和首字母大写都是 Qwen 的单个 token。
- **试点集** `data/f2/icons-paint_sd15`：20 张底图 × 10 类 × 7 个幅度 = 1,400 张，和正式集"画上去"组用的是同一批底图、同一组幅度，可以直接逐档和字母比较。
- **IllusionBench-ICON 的实际情况**（从 HF 文件名统计）：
  - 共 20,064 张，6 类：animal 7,304、face_emoji 880、music 1,892、sport 2,464、stationary（原文拼法）3,124、vehicle 4,400；
  - 11 种场景；Easy 用强度 1.5、1.6，Hard 用 1.1、1.2，各 5,016 张；
  - **没有放出控制图**，所以不能算 v，只比较原图和 32px；
  - 抽样：8 个文件，每类每种强度 40 张，共 960 张（清单 `f2/illusionbench_icon_sample.csv`）；用 A–D 四选一，不做校准。

## 7. 原来的待定问题（已回答）

1. 主图标集用 Material Symbols 还是 game-icons？
2. 汇报前要不要做"画上去"的试点？
3. 要不要用 IllusionBench-ICON 当外部测试集？

## 参考

- IllusionBench: https://arxiv.org/abs/2411.06287 ，项目页 https://arshiahemmat.github.io/illusionbench/ ，数据 https://huggingface.co/datasets/arshiahemmat/IllusionBench
- HC-Bench: https://huggingface.co/datasets/JohnnyZeppelin/HC-Bench
- Hate in Plain Sight: https://arxiv.org/abs/2507.22617
- Now You See the Hate: https://arxiv.org/abs/2607.19061 ；ControlTrace: https://arxiv.org/abs/2609.34807
- Material Symbols: https://developers.google.com/fonts/docs/material_symbols
- game-icons.net: https://game-icons.net/about.html
- Quick, Draw!: https://github.com/googlecreativelab/quickdraw-dataset
- MPEG-7 CE-Shape-1: https://dabi.temple.edu/external/shape/MPEG7/dataset.html
- OpenMoji: https://openmoji.org/faq
