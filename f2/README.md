# F2：数据格式、评测协议和复现命令

F2 是"自然场景里藏字母"的图。这里说明数据怎么存、模型怎么评、每个实验怎么重跑。实验结论见仓库根目录的 [README](../README.md)。

所有命令都在 `f2/` 目录下运行。标 GPU 的步骤要显卡（2B 约 5 GB 显存，3B 约 9 GB，7B 约 16 GB）；其余只用 CPU，读的是 git 里已有的评测结果。

## 一、数据格式

原图不进 git，默认放在 `data/f2/`（仓库根目录下）；想放到别处，设环境变量 `F2_DATA`。

```
data/f2/
  bases/<模型>/<场景>_k<种子>.png                  无字母的底图
  <数据集>/<场景>_<字母>_k<种子>_L<档位>.png        512×512 RGB PNG
  <数据集>/meta.csv                               每张图一行
```

- **第 0 档没有字母**，其余处理和别的档完全相同（比如要重绘的数据集，第 0 档也重绘）。它有两个用处：测误报，以及给模型做字母偏好校准。
- **同一组（场景、字母、种子）的所有档位用同一个噪声种子**，档位之间只有字母强度不同。
- **四个选项由文件名决定**（`common.options_for`），同名的图在任何数据集、任何模型上题目都一样，可以逐张配对。
- 字母只用 A E H K M O R S T X 这 10 个。

## 二、数据集

| 数据集 | 文件夹 | 怎么做 | 规模 | 用于 |
|---|---|---|---|---|
| 分级集 | `land2-qsc1024_sdxl` | SDXL + QR Code Monster ControlNet，控制图是灰底上边缘模糊的暗字母；只改控制强度（1.0–2.25 共 6 档）加第 0 档。按 100 条风景描述（`out/land/bases.csv`）× 2 个种子文生图，不含照片像素 | 200 场景 × 7 档 = 1,400 | E3、E4、E9、E10 |
| 正式集：画上去 | `formal-paint_sd15` | SD1.5 生成森林、雪地底图，把字母区域压暗（强度 0–1.0 共 7 档），同一底图的背景不变 | 2 场景 × 10 字母 × 10 种子 × 7 档 = 1,400 | E5、E6、E9 |
| 正式集：伪装 | `formal-i2i0.7_sd15` | 同样压暗后，用 img2img 以 0.7 的强度重绘整张图，暗字母被画成阴影里的树、暗色岩石 | 1,400 | E6、E9 |
| 正式集对照 | `formal-mix-*_sd15` | 只把字母区域换成伪装图（或反过来），其余不变 | — | E6 对照 |
| 藏图标 | `icons-paint_sd15` | 10 个 Material Symbols 图标代替字母，底图和压暗强度同正式集 | 1,400 | E7 |
| 精选集 E8 | `curated_gpt` | 用 gpt-image 在原图上编辑：L1 由场景结构拼出字母，L0 做同样程度的编辑但没有字母 | 110 对 | E8、E9、E10 |

分级集和正式集的原图在组里的共享网盘上（只分享给组员）。E8 在本仓库的 release `dataset` 里，原图来源的授权还没有确认。

## 三、评测协议

所有四选一评测都按 `eval_f2.py` 的做法，换模型的脚本（`eval_3b.py`、`eval_7b.py` 等）不改这套规则：

- **两种视图，token 数相同**：原图缩放到 448×448；"32px" 先缩到 32×32 再放大回 448。两种视图都是 256 个视觉 token，只有频率内容不同。
- **选项直接写字母**，模型回答字母本身。读模型对 4 个选项字母的下一个 token 概率，取最高的那个。4 个选项的概率合计应该 ≥ 0.9，否则说明模型没有在回答这道题。
- **偏好校准**：用同一数据集、同一视图下第 0 档的图，估出模型对每个字母的平均偏好，答题时先减掉再比较（`coco_screen.load_eval()` 读出来的 `correct` 已经校准过）。所以每个数据集都必须有第 0 档。
- **先做自检**：白底黑字的干净字母，原图和 32px 都要准确率 ≥ 95%，概率合计 ≥ 0.9（`python eval_f2.py --sanity`）。

```python
import coco_screen as cs
ev = cs.load_eval("land2-qsc1024_sdxl", "qwen2vl2b")   # 3B 用 "qwen25vl3b"，7B 用 "qwen2vl7b"
# 每行有 level、view（native / 32px）、letter、correct（已校准，0 或 1）
```

无选项检测（`eval_detect.py`）另有规则：问 yes/no，用 log P(Yes) − log P(No) 打分，第 0 档给出误报率，另外报 AUC 和 5% 误报下的命中率。

## 四、复现每个实验

| 实验 | 生成（GPU） | 评测（GPU） | 分析（CPU） |
|---|---|---|---|
| E1 自检 | — | `python eval_f2.py --sanity`；`eval_3b.py`、`eval_7b.py` 同样 | 结果在 `out/sanity_*.txt` |
| E2 F1 2×2 | — | `cd ../demo && python run_2x2.py --seeds 10`；3B 用 `run_2x2_3b.py`；窗口注意力对照 `run_2x2_window.py` | 结果在 `demo/out/2x2_n100*`、`demo/out/2x2_window_3b/` |
| E3 照片 2×2 | — | `python eval_tokens.py --model 2b --sanity land2-qsc1024_sdxl`（3b、7b 同样） | `python eval_tokens.py analyze land2-qsc1024_sdxl` → `out/e2/` |
| E4 分级曲线 | `python qs_scale.py run` | 包含在 `run` 里（2B）；3B：`python eval_3b.py land2-qsc1024_sdxl` | `python qs_scale.py analyze [--vlm qwen25vl3b]` → `out/qsc/` |
| E4b 门槛、E5 同背景 | — | — | `python squint_stats.py threshold samebg` → `out/stats/report.txt` |
| E6 画上去 vs 伪装 | `python formal_camo.py gen paint`；`gen illusion`；对照：`python formal_mix.py make` | `python eval_f2.py <数据集>`，再 `python qc_report.py <数据集>`、`python semantic.py <数据集>` | `python formal_camo.py analyze [--vlm qwen25vl3b]` → `out/formal*/`；`python formal_mix.py analyze` |
| E7 藏图标 | `python icons.py fetch`；`python icons.py paint` | `python eval_icons.py --model 2b --sanity`；`python eval_icons.py --model 2b icons-paint_sd15`；IllusionBench 抽样：`ib-fetch` 后加 `--ib` | `python eval_icons.py analyze` → `out/icons/report.txt` |
| E8 精选集 | `python curated.py prep <交来的文件夹>` | `python eval_f2.py curated_gpt`（3B、7B 同样） | `python curated.py analyze curated_gpt` → `out/curated/` |
| E9 10 种视图 | — | `python eval_views.py run --model 2b --sanity`（3b、7b 同样） | `python eval_views.py analyze`、`observer`、`freq`、`fig` → `out/views/` |
| E10 无选项检测 | — | `python eval_detect.py sanity --model 2b`；`python eval_detect.py run land2-qsc1024_sdxl --model 2b`；Qwen4-Max：`eval_api.py`（先设 `DASHSCOPE_API_KEY`） | `python eval_detect.py analyze land2-qsc1024_sdxl` → `out/detect/` |
| 逐层探针 | — | `python probe_layers.py extract` | `python probe_layers.py probe`、`fig` → `out/probe/`（结果还没提交） |
| 汇报图 | — | — | `python slide_figs.py` → `out/slides/`；`python b_figs.py --jpg <正式集 JPEG 目录>` → `out/figs_B/` |

在 AWS 上跑的批处理脚本在 `aws/`，用法见根目录 README。

## 五、生成设置

- 25 步，CFG 7.5，DPM++ 2M Karras，fp16。SDXL 在 1024px 生成，其余在 512px；所有图存成 512×512。
- 负面提示词是 `common.NEGATIVE`，禁了 text、letters 等词。
- 模型的加载和生成在 `models.py`（`load()`、`generate()`）。
