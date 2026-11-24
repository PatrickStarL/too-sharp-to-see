# 16-824 Final Project: Global-Shape Blindness in VLMs

VLM 看不出藏在纹理里的大字母，但把图缩小（同样的 token 数）就能看出来。本项目用难度连续可调的刺激，测量多个开源 VLM 的心理测量阈值，并逐层定位隐藏内容在模型哪一层丢失。

本周任务和时间线见 [1126TASKS.md](1126TASKS.md)。完整方案见 [project_plan.md](project_plan.md)，文献见 [literature_review.md](literature_review.md)。

## 环境

```bash
conda create -n vlm824 python=3.11
# 先按自己的 CUDA 版本装 torch: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

已测试：RTX 3070 Laptop 8GB，Windows，torch 2.8 + cu126。Qwen2-VL-2B 用 bf16 约占 5GB 显存。

模型和数据第一次运行时会从 Hugging Face 下载。`run_hcbench.py` 要先下载 HC-Bench：

```bash
huggingface-cli download JohnnyZeppelin/HC-Bench --repo-type dataset
```

## 文件

| 文件 | 作用 |
|---|---|
| `demo/stimuli.py` | F1 程序化刺激：隐藏字母、混合图、小字母对照、缩小视图 |
| `demo/gen_controlnet.py` | F2 ControlNet 隐藏字母（SD1.5 + QR Code Monster v2），2 场景 × 10 字母 × 2 种子 × 12 档强度，输出到 `E:/824_data/controlnet_sweep`（用 `--out` 改路径） |
| `demo/run_vlm.py` | Qwen2-VL-2B 在 F1 上的初版实验（10 选 1，强度 × 尺度、小字母、混合图） |
| `demo/run_2x2.py` | E2a：token 数 × 频率 2×2（F1） |
| `demo/run_hcbench.py` | 在 HC-Bench 上复现缩小效果（4 选 1） |
| `demo/power_sim.py` | 人类被试人数估算（人类实验已砍掉，留作参考） |
| `demo/make_*.py`, `plot_comparison.py` | 出图、盲测网格 |
| `demo/out/` | 以上脚本的结果和图 |
| `proposal/` | 提案 LaTeX 源文件和 PDF |

## 已有结果（Qwen2-VL-2B）

- **HC-Bench**：原尺寸 448px 时物体 0.34、文字 0.32（4 选 1，随机水平 0.25）；缩小后最高物体 0.82、文字 0.89。缩小再放大回原尺寸（token 数不变）的效果不比直接缩小差。
- **2×2（F1，强度 0.2）**：448px 原图 0.33，448px 低通 0.83，112px 低通 0.87，112px 保留纹理 0.33。起作用的是频率，不是 token 数。
- **F2**：480 张图已生成，还没有跑模型。

## 数据

F2 原图约 267MB，不进 git。可以从共享网盘下载（链接见组内群），也可以自己运行 `python demo/gen_controlnet.py` 重新生成。
