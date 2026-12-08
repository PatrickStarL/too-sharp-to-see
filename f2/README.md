# F2 数据：结构和标准

F2 是"自然场景里藏字母"的图。这个文件说明代码怎么组织、组员按什么标准生成图、什么样的数据算合格。

## 一、文件结构

```
f2/                          代码（进 git）
  common.py                  数据标准：场景、字母、种子、档位、文件名、meta.csv 格式；生成循环 run_grid
  models.py                  生成模型：sd15、rv51、sdxl 的加载和生成
  gen_bases.py               生成无字母底图
  method_overlay.py          方法：叠加（加 --i2i 就是叠加后重绘）
  method_overlay_wide.py     方法：叠加，强度扩到 1.0（加 --inpaint 就是先压暗再局部重绘）
  method_inpaint.py          方法：局部重绘字母区域（11-25 试跑：字母看不出来）
  method_inpaint_guided.py   方法：引导式 inpainting（11-26）
  method_inpaint_calibrated.py  同上，按难度校准混合强度（11-26）
  method_template.py         新方法的模板
  sanity_blur.py             天花板检查：灰底上的模糊字母，Qwen 能不能读
  validate_metric.py         难度指标检验：换方法后，同一难度下准确率是否一致
  metric_check.py            难度指标肉眼检查：同一指标值、不同场景，看起来和测出来是否一样难
  semantic.py                语义伪装分数（CLIP）：字母内部是否仍像场景 -> out/<名字>/semantic.csv
  camouflage_check.py        信号 x 伪装：强度 x 重绘强度的对照图、热力图、回归
  formal_camo.py             正式实验：涂黑 vs 伪装（重绘 0.7），forest/snow x 10 字母 x 10 种子；
                             生成、格式检查、按实测信号和伪装挑图、配对比较 -> out/formal/
  formal_mix.py              正式实验的对照：字母区域和其余场景分别取涂黑图或伪装图，拼成 2x2，
                             看伪装效果来自字母本身还是整图重绘 -> out/formal_mix/
  coco_screen.py             多场景筛选：40 张 COCO 真实照片作底图，比较 SD1.5 / RV5.1 / SDXL、
                             重绘强度、prompt 写法和 ControlNet -> out/coco/（用法见仓库根目录 1127GUIDE.md）
  import_controlnet_sweep.py 登记旧的 ControlNet 图
  check_data.py              第一关：格式检查
  visibility.py              难度指标
  eval_f2.py                 Qwen2-VL-2B 评测
  qc_report.py               第二关：质量报告
  （分级集、2×2、视图、探针、无选项检测等后续脚本见仓库根目录 README 的"脚本"表）
  archive/1125_digits/       11-25 加数字的过夜试跑代码快照，和本目录的同名模块不兼容
  out/<名字>/                每种方法的对照图、指标图、Qwen 结果（进 git）
  out/summary.csv            所有方法的汇总表

data/f2/                     原图（不进 git）
  bases/<模型>/<场景>_k<种子>.png
  <方法>_<模型>/<场景>_<字母>_k<种子>_L<档位>.png
  <方法>_<模型>/meta.csv     每张图一行
```

## 二、命名

文件夹名是 `<方法>_<模型>`：
- 方法部分用小写字母、数字、`.` 和 `-`，**不能有下划线**；
- 模型是 `sd15`、`rv51`、`sdxl`、`flux` 之一。

例子：`overlay_sd15`、`overlay-i2i0.3_sd15`、`inpaint-blur3_rv51`。

## 三、生成标准（每种方法都要遵守）

1. **规格固定**：3 个场景 × 3 个字母（A、K、R）× 2 个种子 × 7 档 = 126 张。场景 prompt 用 `common.SCENES`，负面 prompt 用 `common.NEGATIVE`，不要自己改。
2. **用 `run_grid` 生成**。文件名、meta.csv、断点续跑都由它处理。
3. **7 档难度值从小到大**，所有组的同一档用同一个值。第 0 档没有字母。
4. **第 0 档要走完全相同的处理**，只是不加字母。比如重绘的方法，第 0 档也要重绘。不然第 0 档和其他档的差别就不只是字母了。
5. **同一组的 7 档用同一个噪声种子** `gen_seed(场景, 字母, 种子)`。
6. **图片是 512×512 的 RGB PNG**。`run_grid` 会自动缩放；SDXL 在 1024 下生成，存图时缩到 512。
7. **要用底图的方法**，用 `data/f2/bases/<模型>/` 里的图，不要自己另外生成。

## 四、什么是合格的数据

要过两关。

**第一关：格式**，`python check_data.py <名字>`，必须 PASS。检查这些：
- 文件夹名符合命名规则；
- meta.csv 的列名正确；
- 每张图都存在，并且是 512×512 的 RGB PNG；
- 126 个格子一个不缺、没有重复；
- 难度值随档位递增，同一档所有组的值相同；
- 底图存在。

**第二关：质量**，`python qc_report.py <名字>`，结果写进 `out/summary.csv` 里 `pass_` 开头的列：

| 规则 | 指标 | 合格线 | 意思 |
|---|---|---|---|
| `one_variable` | 细节变化中位数 | < 0.1 | 换档时只有字母变了，其他细节基本不变 |
| `monotonic` | 字母信号的等级相关 | ≥ 0.9 | 档位越高，字母越明显 |
| `hidden_edges` | 最高档的细节轮廓 | < 0.05 | 细节里看不出字母的边，字母只藏在整体明暗里 |
| `visible_far` | 最高档的 32px 模板比对认对率 | ≥ 0.9 | 退后一步能看出字母 |
| `smooth` | 模板比对在 0.2–0.8 之间的档位数 | ≥ 3 | 难度过渡平滑，不是一下跳过去 |

另外两项要人看：
- 打开 `out/<名字>/sheet.png`，确认没有崩坏的图，也没有出现真的文字；
- Qwen 的结果只有在 4 个选项字母的概率合计 ≥ 0.9 时才能信（见 summary 里的 `qwen_mass_min`）。11-24 修过评测后，三个方法都在 0.93 以上。

**换模型或改问法后，先跑 `python eval_f2.py --sanity`**：在白底黑字的干净字母上，准确率要 ≥ 95%、概率合计要 ≥ 0.9，两个尺寸都要 PASS。结果写在 `out/sanity_qwen2vl2b.txt`。

合格线是 11-24 提的，要在 11-26 组会上确认。

## 五、统一评测：所有人都用 `eval_f2.py`

**不要自己另写评测脚本。** 每个人的结果要能放进同一张表，前提是题目、问法、读答案的方式完全一样。

固定的设置（都写在 `eval_f2.py` 里，不要改）：

| 项目 | 设置 |
|---|---|
| 模型 | Qwen2-VL-2B-Instruct，bf16 |
| 输入尺寸 | 448×448，256 个视觉 token |
| 两种视图 | 原尺寸；32px（先缩到 32px 再放大回 448，token 数不变） |
| 题型 | 4 选 1，选项直接写字母，比如 `Options: K, R, A, X`。**不用 1–4 编号** |
| 选项 | `common.options_for(图片名, 字母)` 生成，同一张图在所有方法里选项都一样 |
| 问法 | `eval_f2.py` 里的 `PROMPT`，所有方法共用一句 |
| 读答案 | 读下一个词是这 4 个字母的概率，取最大的 |
| 偏好校准 | 在 `qc_report.py` 里做：用第 0 档（无字母）的图估计模型对每个字母的偏好，再减掉 |

**用法：**

```bash
python eval_f2.py --sanity          # 先自检：干净字母上两个视图都要 PASS
python eval_f2.py <名字> [<名字> ...]
python qc_report.py <名字> [...]    # 读评测结果，出图，写 summary.csv
```

- 11-24 之前用 1–4 编号跑出来的结果作废。`qc_report.py` 遇到旧格式会直接报错，提示重跑。
- 要加别的 VLM（比如 InternVL3），在 `eval_f2.py` 里加一个类，和 `Qwen` 类一样提供 `ask(img, options)`，返回值也一样。加完先跑 `--sanity`，PASS 了再用。结果文件名里的 `TAG` 要换成新模型的名字。
- 想试别的问法，先在群里说，所有方法一起换，不要只改自己的。

## 六、加一种新方法

```bash
cd f2
cp method_template.py method_mine.py      # 改文件里标了 (1)(2)(3) 的三处
python gen_bases.py --model sd15          # 如果要用底图，而且还没生成
python method_mine.py --model sd15
python check_data.py mine_sd15            # 第一关
python eval_f2.py mine_sd15               # Qwen 评测，约 1 分钟
python qc_report.py mine_sd15             # 第二关
```

提交 `f2/` 里的代码和 `f2/out/<名字>/`。`data/` 不提交。

## 七、换生成模型

所有生成脚本都有 `--model` 参数。换模型前先跑 `python gen_bases.py --model <模型>`，生成这个模型自己的底图。

| 模型 | 状态 |
|---|---|
| `sd15` | 已测试 |
| `rv51`（Realistic Vision V5.1） | 已接入，没跑过；还没有配 inpainting 模型 |
| `sdxl` | 已接入，没跑过；开了 CPU offload，8GB 能跑但慢 |
| `flux` | 只占了名字，还没接入，需要 AWS |

第一次运行会从 Hugging Face 下载模型。要加别的模型，在 `models.py` 的 `MODELS` 里加一项。
