# 16-824 Final Project: Global-Shape Blindness in VLMs

VLM 看不出藏在纹理里的大字母，但把图缩小（token 数不变）就能看出来。本项目用难度连续可调的图片，测量多个开源 VLM 的识别阈值，判断缩小有效的原因，并找出隐藏信息在模型哪一层丢失。

**当前任务和时间线：[1126TASKS.md](1126TASKS.md)**

## 目录

| 位置 | 内容 |
|---|---|
| [1126TASKS.md](1126TASKS.md) | 本周任务、数据统计表、时间线 |
| `f2/` | F2（自然场景隐藏字母）的工具：底图生成、生成方法、难度指标、Qwen 评测、质检报告 |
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
| `run_hcbench.py` | 在 HC-Bench 上复现缩小效果（4 选 1） |
| `gen_controlnet.py` | 旧的 ControlNet 扫强度生成（SD1.5 + QR Code Monster），输出到 `E:/824_data/controlnet_sweep` |
| `out/` | 以上脚本的结果和图 |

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
- **2×2（F1，10 选 1，随机 0.10，强度 0.2）**：448px 原图 0.33，448px 模糊 0.83，112px 模糊 0.87，112px 保留纹理 0.33。主要因素是纹理，不是 token 数。
- **F2**：生成方法还在比较，见 [1126TASKS.md](1126TASKS.md) 第三节。
