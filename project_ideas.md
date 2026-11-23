# 16-824 项目idea

## Instruction:

- 必须包含具体的计算机视觉部分，可以结合语言、音频等其他模态。
- 不要求 SOTA，重视创新想法，以及对"为什么有效或无效"的分析。
- 提案截止 2026-10-28 23:59 ET，不能用 late day。
- 提案最多 2 页（含参考文献），推荐 CVPR 模板。
- 提案需包含：问题与动机、相关文献、方法、未来意义；建议附示意图，时间线可选。
- 开头写全体成员的全名和 Andrew ID，提交到 Gradescope，一人提交即可。

## 1. 人看整体，模型看纹理：VLM 全局形状感知的心理物理学与归因

**一句话**：用可连续控制难度的生成刺激，第一次同时画出人和 VLM 对"只由全局结构承载的内容"的心理测量曲线；再沿视觉编码器、投影层、LLM 逐层定位信息在哪里丢失；最后据此做一个免训练的"缩小多少"自适应方法，并量化它对细节任务的代价。

**研究对象**：只靠全局、低频结构才能看出的内容，例如藏在纹理里的文字和人脸、由场景元素排列成的形状、混合图像的低频层、Kanizsa 错觉轮廓。人眯眼或扫一眼就能看出，VLM 往往只描述表面纹理。

**研究问题**
1. 人和 VLM 分别在什么刺激强度、什么频段下开始看出隐藏内容？两者的差距随模型、编码器、内容类别如何变化？
2. 信息丢在视觉编码器、投影层，还是 LLM？
3. 编码器的整体形状能力能否预测 VLM 的盲区？
4. 模型能否按图像本身判断"该退后多远"，同时不损害细节任务？

> 调研说明：[F] 表示读过全文，[A] 表示只读了摘要或 README，其余为检索所得。截至 2026-10-21。

### 1.1 最新研究成果

**(a) 现象：VLM 看不出隐藏内容**

| 论文 | 年份 / 会议 | 主要结果 |
|---|---|---|
| Hidden in Plain Sight / IllusionBench [1] [F] | NeurIPS'24 D&B | 场景元素排列成形状。人 95.6–97.2%，多数 VLM 10–30%；上下文学习无效；CLIP 全量微调加 mixup 约 73% |
| SemVink / HC-Bench [2] [F] | EMNLP'25 | 112 张 ControlNet 图（56 文字、56 物体）。12 个 VLM 为 0–5.4%，缩小到 32–128px 后 91–100%；高分辨率下约 1000 个 patch token 几乎重复（cos>0.95）。没有人类基线，没有测正常任务 |
| SMSP / IlluChar [3] [F] | 2026 | 隐藏字符。人 99%（只看 1 秒时 60%）；Qwen3-VL-8B 从 13% 到 84%；归因为"高频注意力偏置" |
| Hate in Plain Sight [4] [F] | ICCV'25 | 1,571 张 ControlNet 错觉，用仇恨信息作隐藏内容。9 个 VLM 都不超过 0.10；模糊加直方图均衡让 GPT-4o 从 0.03 到 0.70；CLIP 注意力集中在表面细节；微调 CLIP 后 0.94 |
| Squint Text / SquintBench [5] [F] | 2026-10 | 1,076 张真实图加合成集。原图最佳 24.4 ANLS，缩小后 68.6，蒸馏方法 OPSD 88.6 |
| DecoyBench [6] [A] | EMNLP'26 Workshop | 高频轮廓字和低频阴影字叠加（文字版混合图像）。512px 时模型只读出轮廓字，64px 时反转；人在原分辨率下两层都能读出 |
| Illusory VQA [7] [A] | CVPRW'25 | IllusionMNIST 等数据集；低通滤波显著提升 |
| Perceive or Recall / VI-Probe [8] [A] | CVPR'26 | 经典错觉的分级扰动，GPT-5 出现"记忆覆盖"；DataCV 2026 挑战赛的基础 |
| Seeing Is Believing / VIA-Bench [9] [A] | 2026 | 6 类错觉含格式塔；思维链几乎无帮助 |
| More Accurate, Less Human [10] [A] | VIS'26 Workshop | 45 个模型的格式塔分组测试；闭源模型准确率高，但和人的一致性低 |
| IllusionBench+ [11]、HallusionBench [12]、Faces in Things [13]、Pareidolia 诊断 [14] | 2024–2026 | 经典错觉、幻觉、空想性错视（如物体上看出人脸）相关 benchmark |

**(b) 机制：形状和纹理、整体和局部、频率**

| 论文 | 主要结论 |
|---|---|
| Geirhos et al. [15]，ICLR'19 | ImageNet 上训练的 CNN 偏纹理；提供 cue-conflict 刺激 |
| model-vs-human [16]，NeurIPS'21 | 形状偏好、误差一致性的人机对比工具箱 |
| VLM shape bias [17]，ICLR'25 | VLM 比纯视觉模型更偏形状，但仍低于人；prompt 可以把形状偏好从约 49% 拉到 72% |
| Configural Shape Score [18]，NeurIPS'25 | 测了 86 个编码器，DINOv2、SigLIP2、EVA-CLIP 最强；与 ImageNet 准确率无关；依赖中间层的长程注意力 |
| MAE 中的格式塔 / DiSRT [19] | MAE 的 ViT 会出现错觉轮廓补全；分类微调会破坏全局敏感性。作者 Tai Sing Lee 在 CMU |
| CLIP 训练中的偏好演化 [20] | 训练过程中从纹理偏好转向形状偏好 |
| HAFI-VLM [21] [F] | 编码器各层的频带能量轨迹固定，微调后几乎不变（"频谱僵化"）；提出由问题调制的频率注入 |
| 低通对齐 [22] [A] | 推理时对 CLIP 输入做低通，人机差距减半；最优模糊宽度接近人的对比敏感函数（CSF） |
| MLLM 的 CSF [23] [A] | 把 MLLM 当被试测对比敏感函数；有的模型形状像人、有的尺度像人，没有两者都像的；对 prompt 很敏感 |

**(c) 归因：信息丢在哪一层（两派结论矛盾）**

| 论文 | 结论 |
|---|---|
| VLMs are Blind [24] | 简单几何任务上，编码器的线性探针能解对，是 LLM 没解码出来 |
| Hidden in Plain Sight (Fu et al.) [25]，COLM'25 Outstanding | 4 个只有编码器不同（DINOv2、SigLIP、CLIP、IN1k ViT）、LLM 相同的 VLM：整个 VLM 的表现远低于直接读编码器，瓶颈在 LLM |
| VLMs Need Words [26]，COLM'26 | 能命名的东西 VLM 用语言绕过视觉；任务微调可修复，说明是学到的捷径 |
| Arbitration Failure [27] | 10 个 VLM 中属性信息在早期层可线性解码（AUC>0.86）；在中间层对图像 token 做整序列 patching 可翻转 60–84% 的输出 |
| Neo et al. [28]，ICLR'25 | LLaVA 中物体信息在中后层被读出；提供 llava-interp 工具 |
| Lost in Embeddings [29] | 投影层改变了 40–60% 的近邻关系；重建损失能预测 VQA 失败 |

矛盾在这里：一般细节任务上，证据指向 LLM 瓶颈 [24–27]；隐藏图案任务上，看过模型内部的工作 [2,3,4] 都指向编码器和高频。还没有人在错觉图上从编码器到 LLM 做逐层探针。

**(d) 现有修复方法**

| 方法 | 类型 | 是否自适应 | 备注 |
|---|---|---|---|
| SemVink [2] | 固定缩小 | 否 | 32–128px，范围由单张图的扫描选定 |
| SMSP [3] | 3 个固定低通/缩小视图加原图一起输入 | 否 | token 从 1023 增至 2949；去掉原图后通用 VQA 崩掉 |
| Illusory VQA [7]、低通对齐 [22] | 固定低通 | 否 | |
| DDP [30]，CVPRW'26 | 先分类任务，再路由到缩小、模糊等工具 | 部分 | 有代码 |
| Tool-guided VLM [31]，CVPRW'26 | 画线、裁剪、比较等工具 | 由模型调用 | 没有缩小工具 |
| Squint OPSD [5] | 蒸馏：教师看 1/8 图 | 推理时不缩放 | 用熵挑教师视图反而更差（74–83 对比 88.6） |
| **VACoT [32] [F]**，CVPR'26 Findings | **RL 学会调用裁剪、放大、缩小、去噪等工具** | **是，离散工具调用** | **HC-Bench 61.2（基座 2.7）**；AdvOCR 上 44% 的回答调用了缩小；OCRBench 上 67% 不调用工具 |
| CARES [33]，ACL'26 | 350M 外部选择器选最小足够分辨率 | 是 | 目标是省算力，没测错觉 |
| AdaptVision [34]、ZoomEye [35]、ViCrop [36]、DeepEyes [37]、Thyme [38] | 主动感知 | 是 | 都是"放大看细节"，不是"缩小看整体" |
| Starve to Perceive [39] | 训练时限制视觉 token 预算 | — | 把粗略全局视图当成捷径，方向相反，可作对比 |

**(e) 缩小的代价：已经有人部分测过**
- Squint Text [5]：基座模型固定看 1/8 图时，AI2D 从 86.7 降到 52.4，OCRBench 从 879 降到 834。
- SMSP [3]：MMStar 从 71.0 降到 68.0。
- VACoT [32]：8 个图表和文档 benchmark 没有退化。
- 还没有人系统画出"缩小倍数对细节任务准确率"的权衡曲线，例如在 TextVQA、V*、HR-Bench、计数任务上。

### 1.2 空白与创新点（据此修正）

| # | 空白 | 现状 | 本项目的切入 | 新颖度 |
|---|---|---|---|---|
| 1 | **人机心理测量曲线** | 人类数据只有 DecoyBench 的 2 个分辨率、SMSP 的 1 秒一个条件、SemVink 的单图扫描 | 在 ControlNet 强度、低通截止频率等连续参数上，同时拟合人和多个 VLM 的心理测量函数，比较阈值和斜率 | **最高** |
| 2 | **逐层归因** | 有 SMSP 的注意力分析、SemVink 的冗余分析；CSS 只测编码器 | 在生成式 VLM 内做编码器各层、投影层、LLM 各层的探针，加激活 patching（从缩小图的成功运行 patch 到原图的失败运行），回答"LLM 瓶颈派"和"编码器/频率派"之争 | 高 |
| 3 | **编码器能力和 VLM 盲区的关系** | 编码器级研究（CSS）和 VLM 级研究各自独立 | 利用 Fu et al. 的同 LLM、不同编码器 VLM 做受控对比，把 CSS、形状偏好和盲区阈值关联起来 | 高 |
| 4 | **"缩小多少"与代价** | VACoT 已能用 RL 决定是否缩小，但只针对 OCR 和隐藏文字，且是离散工具；还没有权衡曲线 | 免训练、按图像频谱或置信度连续选择尺度；推广到场景形状、格式塔、混合图像；系统画出"尺度对细节任务"的权衡曲线；与 VACoT、SMSP、SemVink 对比 | 中（VACoT 是最接近的前作，必须引用并区分） |

**结论**：提案里不能声称"首个自适应缩小"。主贡献应放在 1 和 2（分析型，最能体现课程要求的"为什么"），3 作为分析延伸，4 作为方法加分项。

### 1.3 项目意义
- **安全**：仇恨信息可以藏进 ControlNet 错觉图，躲过 VLM 内容审核 [4]，对抗性隐藏文字也能欺骗 OCR [32]。弄清盲区的阈值和成因，是设计防御的前提。
- **人类对齐的感知**：现有 benchmark 只看准确率，"准确率高但不像人"[10] 说明需要心理物理学式的评测。本项目提供一套可复用的参数化评测流程。
- **架构设计**：如果信息丢在编码器，就该换编码器或加多尺度通路（如 HAFI）；如果丢在 LLM，就该改对齐或训练数据。归因结论能直接指导 VLM 设计和编码器选择。
- **实际应用**：遥感、医学影像、文档版面这类场景都依赖全局结构。"什么时候该退后看"的策略可以直接迁移。

### 1.4 可复现项目与资源

**刺激生成**

| 资源 | 链接 | 可控参数 | 备注 |
|---|---|---|---|
| QR Code Monster v2（SD1.5） | [HF](https://huggingface.co/monster-labs/control_v1p_sd15_qrcode_monster) | `controlnet_conditioning_scale` | openrail++，约 6–8GB |
| IllusionDiffusion | [Space](https://huggingface.co/spaces/AP123/IllusionDiffusion) | "Illusion strength" 0–5 | 可直接照搬 app.py 的流程 |
| IllusionBench 生成器 | [代码](https://github.com/arshiahemmat/IllusionBench_codebase) / [数据](https://huggingface.co/datasets/arshiahemmat/IllusionBench) | scale 0.75–1.60 | 文件名带 scale，已经是粗粒度扫描；脚本有 bug |
| SMSP / IlluChar | [代码](https://github.com/Tujz2023/SMSP) / [数据](https://huggingface.co/datasets/Tujz/IlluChar) | 噪声类型、大小 | 包含生成、SMSP 方法、评测脚本 |
| HC-Bench | [数据](https://huggingface.co/datasets/JohnnyZeppelin/HC-Bench) / [代码](https://github.com/johnnyZeppelin/vlm-semvink) | — | MIT，没有生成代码 |
| Visual Anagrams / Factorized Diffusion | [代码](https://github.com/dangeng/visual_anagrams) | 低通 sigma（`--view_args`） | MIT；DeepFloyd IF，约 16GB；也可用于重建 CSS 刺激 |
| 格式塔/Kanizsa | 自己用 NumPy/PIL 写；参考 [stimupy](https://github.com/computational-psychology/stimupy) | 缺口大小、支撑比 | 只需 CPU |

**评测与归因**

| 资源 | 链接 | 用途 |
|---|---|---|
| lmms-eval | [代码](https://github.com/EvolvingLMMs-Lab/lmms-eval) | 已有 illusionvqa、hallusion_bench、vlmsareblind、vstar_bench、hrbench；可加自定义任务 |
| VLMEvalKit | [代码](https://github.com/open-compass/VLMEvalKit) | 已有 HallusionBench、BLINK、VisOnlyQA |
| Fu et al. hidden-plain-sight | [代码](https://github.com/stephanie-fu/hidden-plain-sight) | 同 LLM、不同编码器的 VLM，带 `blind_vlm` 对照 |
| llava-interp | [代码](https://github.com/clemneo/llava-interp) | LLaVA 的 logit lens、注意力阻断 |
| nnsight / ViT-Prisma | [nnsight](https://github.com/ndif-team/nnsight) / [ViT-Prisma](https://github.com/Prisma-Multimodal/ViT-Prisma) | 激活读取、patching |
| model-vs-human | [代码](https://github.com/bethgelab/model-vs-human) | 编码器的形状偏好 |
| VLM shape bias | [代码](https://github.com/paulgavrikov/vlm_shapebias) | VLM 的形状偏好 |
| HatefulIllusion | [代码](https://github.com/TrustAIRLab/HatefulIllusion) | 安全方向的数据和 CLIP 分析 |

**主动感知基线（"缩小"方法的对照）**

| 方法 | 链接 | 是否需要训练 | 基座 |
|---|---|---|---|
| VACoT（最接近的前作） | [论文](https://arxiv.org/abs/2512.02361) | RL | 3B |
| DDP | [代码](https://github.com/ziplab/DDP) | 否 | — |
| ZoomEye | [代码](https://github.com/om-ai-lab/ZoomEye) | 否（树搜索） | LLaVA-OV、InternVL2.5、Qwen2.5-VL |
| ViCrop | [代码](https://github.com/saccharomycetes/mllms_know) | 否 | LLaVA-1.5、Qwen2.5-VL |
| Visual Sketchpad | [代码](https://github.com/Yushi-Hu/VisualSketchpad) | 否 | GPT-4o；加缩小/模糊工具很容易 |
| CARES | [代码](https://github.com/mkimhi/CARES) | 选择器需训练 | — |
| DeepEyes / Thyme | [DeepEyes](https://github.com/Visual-Agent/DeepEyes) / [Thyme](https://github.com/yfzhang114/Thyme) | 已发布 RL 权重 | Qwen2.5-VL-7B |

**人类实验**：用 [jsPsych](https://github.com/jspsych/jsPsych)（免费）加 GitHub Pages 和 DataPipe 存数据。找同学参加约 20 人；走 Prolific 的话，60 人 × 15 分钟约 240 美元。需要 CMU IRB。

### 1.5 刺激设计

| 类型 | 生成方式 | 连续参数 | 真值 |
|---|---|---|---|
| 隐藏文字/形状/人脸（主线） | SD1.5 + QR Monster | 条件强度、隐藏内容类别、背景 prompt 的纹理复杂度 | 条件图 |
| 场景元素排列成形状 | IllusionBench 生成器 | 条件强度 | 形状标签 |
| 混合图像（频段对照） | Factorized Diffusion，或直接用 FFT 合成 | 截止频率、能量比 | 精确 |
| 格式塔/Kanizsa（推广） | 程序化生成 | 支撑比、缺口、元素间距 | 精确 |

每张图再加一个观看尺度轴（原图、不同程度的模糊、不同程度的缩小），人和模型使用同一个轴。

### 1.6 实验

1. **心理测量曲线（创新点 1）**：沿条件强度和观看尺度扫描，拟合 Weibull/logistic 曲线，得到 50% 阈值和斜率。被试包括人和 6–8 个 VLM（LLaVA-1.5/OV、Qwen2.5/3-VL、InternVL3，加 GPT/Claude API）。按内容类别和背景纹理拆分，画出盲区地图。
2. **逐层探针与 patching（创新点 2）**：在 LLaVA-1.5-7B（fp16 约 14GB）上，对编码器每层、投影层输出、LLM 每层的图像 token 训练线性探针，标签是隐藏内容类别，再和生成式回答的准确率对比。随后做激活 patching：把缩小图（成功）的激活 patch 到原图（失败）的运行里，分别在编码器、投影层、LLM 做，定位因果层。
3. **编码器对比（创新点 3）**：用 Fu et al. 的 4 个 VLM（同 LLM，编码器为 DINOv2、SigLIP、CLIP、IN1k ViT），计算各编码器的形状偏好、类 CSS 分数（用 visual_anagrams 重建刺激）、频带能量轨迹（复现 HAFI 的分析），与盲区阈值做相关分析。编码器只有 4 个，样本量小，可以再用纯编码器探针补充更多编码器。
4. **"缩小多少"与代价（创新点 4）**：
   - 基线：原图、SemVink 固定缩小、SMSP、DDP，有条件的话加 VACoT。
   - 本方法（免训练）：(a) 根据图像频谱的低频与高频能量比选择尺度；(b) 在尺度金字塔上选模型置信度最高或熵最低的尺度；(c) 给模型一个缩小工具，让它自己决定（Sketchpad 式）。
   - 评测：隐藏内容集（主线加格式塔加混合图像）和正常细节集（TextVQA、V*、HR-Bench、计数）都要测，画出尺度与准确率的权衡曲线，同时报告推理 token 开销。

### 1.7 风险与备选
- **VACoT 重叠**：方法部分只作加分项，主贡献放在 1–3。在提案里直接引用 VACoT，并说明差异：连续尺度、免训练、覆盖形状和格式塔、给出代价曲线。
- **新模型已经能看出**：第 1 周先用 HC-Bench 和 IlluChar 测 Qwen3-VL。即便阈值更低，心理测量曲线和归因依然成立。
- **人类实验延迟**：先用组员和同学做小样本，Prolific 作为备选。
- **探针结果模糊**：加上 patching 做因果验证。

### 1.8 时间线（7 周）

| 周 | 任务 |
|---|---|
| 1 | 复现 SemVink、SMSP 基线；搭建 QR Monster 参数化生成器和 lmms-eval 自定义任务 |
| 2 | 模型侧心理测量曲线；部署 jsPsych 人类实验 |
| 3 | 人类实验数据收集；LLaVA 逐层探针 |
| 4 | 激活 patching；编码器对比（Fu et al. 的模型、频带分析） |
| 5 | 混合图像和格式塔推广；"缩小多少"的免训练方法 |
| 6 | 细节任务代价曲线；与 VACoT 等对比 |
| 7 | 写报告，做 poster |

### 1.9 算力
单张 24–48GB 显卡即可：SD1.5 生成约 8GB，7B VLM 推理和探针约 14–20GB。API 模型只用于主实验的部分条件，人类实验预算 0–240 美元。

### 1.10 参考文献

1. Hemmat et al. Hidden in Plain Sight: Evaluating Abstract Shape Recognition in VLMs. NeurIPS 2024 D&B. arXiv:2411.06287
2. SemVink: Advancing VLMs' Semantic Understanding of Optical Illusions via Visual Global Thinking. EMNLP 2025. arXiv:2506.02803
3. SMSP: A Plug-and-Play Strategy of Multi-Scale Perception for MLLMs to Perceive Visual Illusions. arXiv:2603.23118
4. Hate in Plain Sight: On the Risks of Moderating AI-Generated Hateful Illusions. ICCV 2025. arXiv:2507.22617
5. Squint Text / SquintBench. arXiv:2610.13465
6. Sorry Robot, Happy Human (DecoyBench). arXiv:2609.31403
7. Illusory VQA. CVPRW 2025. arXiv:2412.08169
8. Do VLMs Perceive or Recall? Probing Visual Perception vs. Memory with Classic Visual Illusions. CVPR 2026. arXiv:2601.22150
9. Seeing Is Believing? A Benchmark for MLLMs on Visual Illusions and Anomalies. arXiv:2602.01816
10. More Accurate, Less Human: Gestalt Grouping in Vision Models. arXiv:2608.10195
11. IllusionBench+. arXiv:2501.00848
12. Guan et al. HallusionBench. CVPR 2024. arXiv:2310.14566
13. Hamilton et al. Seeing Faces in Things. ECCV 2024. arXiv:2409.16143
14. Pareidolia diagnostic for VLMs. arXiv:2603.03989
15. Geirhos et al. ImageNet-trained CNNs are biased towards texture. ICLR 2019. arXiv:1811.12231
16. Geirhos et al. Partial success in closing the gap between human and machine vision. NeurIPS 2021. arXiv:2106.07411
17. Gavrikov et al. Are Vision Language Models Texture or Shape Biased and Can We Steer Them? ICLR 2025. arXiv:2403.09193
18. Doshi et al. Visual Anagrams Reveal Hidden Differences in Holistic Shape Processing Across Vision Models. NeurIPS 2025. arXiv:2507.00493
19. Li et al. (Tai Sing Lee). From Local Cues to Global Percepts: Emergent Gestalt Organization in Self-Supervised Vision Models. arXiv:2506.00718
20. Hernández-Cámara et al. On the dynamic evolution of CLIP texture–shape bias. arXiv:2508.09814
21. HAFI-VLM: A Frequency Perspective for Diagnosing and Enhancing Visual Perception in VLMs. arXiv:2608.02124
22. Wolff et al. Low-pass filtering aligns models with human vision. arXiv:2602.13859
23. Contrast Sensitivity Function of MLLMs. arXiv:2508.10367
24. Rahmanzadehgervi et al. Vision Language Models are Blind. ACCV 2024. arXiv:2407.06581
25. Fu et al. Hidden in Plain Sight: VLMs Overlook Their Visual Representations. COLM 2025. arXiv:2506.08008
26. VLMs Need Words: VLMs Ignore Visual Detail in Favor of Semantic Anchors. COLM 2026. arXiv:2604.02486
27. Arbitration Failure in VLMs. arXiv:2604.09364
28. Neo et al. Towards Interpreting Visual Information Processing in VLMs. ICLR 2025. arXiv:2410.07149
29. Lost in Embeddings. EMNLP Findings 2025. arXiv:2509.11986
30. Degradation-Driven Prompting (DDP). CVPRW 2026. arXiv:2604.04838
31. Seeing the Evidence, Missing the Answer: Tool-Guided VLMs on Visual Illusions. CVPRW 2026. arXiv:2603.29428
32. VACoT. CVPR 2026 Findings. arXiv:2512.02361
33. CARES. ACL 2026. arXiv:2510.19496
34. AdaptVision. CVPR 2026. arXiv:2512.03794
35. Shen et al. ZoomEye. arXiv:2411.16044
36. Zhang et al. MLLMs Know Where to Look (ViCrop). ICLR 2025.
37. DeepEyes: Incentivizing "Thinking with Images" via RL.
38. Thyme: Think Beyond Images. ICLR 2026.
39. Starve to Perceive: Taming Lazy Perception in VLMs with Constrained Visual Bandwidth. arXiv:2605.18603

> 文献 [6][14][22][23][27][29][30][31] 只读过摘要；[36–38] 的作者和年份需要再核对。写提案前请精读 [2][3][4][5][25][32]。

## 2. VLM 你画我猜：只通过画画交流的两个智能体

**背景**
- 早期工作训练两个小网络通过画线条交流：[Learning to Draw](https://arxiv.org/pdf/2106.02067v2)
- 群体规模会影响画出的符号能否被陌生人看懂：[Drawing with Strangers](https://arxiv.org/pdf/2606.10582.pdf)
- VLM 生成 SVG 标注：[SketchVLM](https://arxiv.org/pdf/2604.22875v3)；草图抽象效率评估：[SEA](https://arxiv.org/html/2603.28363)

**创新点**
- 参与者换成现代 VLM：一个模型画（输出 SVG 或笔画），另一个猜，只限制笔画数量。
- 研究问题：多轮交流后会不会形成人看不懂的"私有视觉暗号"？换一个模型来猜还能看懂吗？人能看懂吗？

- 用现成多模态 LLM 逐笔画草图（无需训练，有开源代码）：[SketchAgent](https://arxiv.org/abs/2411.17673)（CVPR'25，[代码](https://github.com/yael-vinker/SketchAgent)）
- 以图像为输入、可控抽象程度的草图生成：[CLIPasso](https://github.com/ximinng/PyTorch-SVGRender/blob/main/docs/source/clipasso.rst)

**亮点**：视觉抽象和涌现交流的交叉方向，在大模型上很少有人做过。

### 2.1 问题定义

参照游戏：画手看到目标图像（或概念），在笔画预算 K 内画出草图；猜手看到草图和 N 张候选图，选出目标。核心问题有三个：

1. 抽象：笔画预算越少，VLM 画手保留了哪些视觉特征？和人的取舍一样吗？
2. 约定：两个 VLM 反复玩，草图会不会越来越简略、越来越"私有"，最后人看不懂？
3. 可懂度：这些约定对第三方模型、对人还成立吗？

### 2.2 游戏设计

| 设置 | 说明 |
|---|---|
| 画手 | VLM 输出笔画坐标或 SVG（基于 SketchAgent 的绘图语言），渲染成图像 |
| 猜手 | 另一个 VLM，在 N 个候选中选择，可以是同一模型，也可以是不同模型 |
| 候选难度 | 容易（类别不同）、中等（同类不同实例，如两只狗）、困难（同一物体换角度） |
| 笔画预算 | K = 2、4、8、16、32 |
| 轮次 | 同一对玩家重复玩同一组目标若干轮，画手能看到历史草图和猜测结果 |

### 2.3 方法：让约定形成

- 免训练版：画手的上下文里保留之前的草图和猜手的反馈（猜对、猜错、选了哪张），让它在上下文中学习更简略的画法。猜手也保留历史。这和人类实验里反复交流后"图形越来越简化"的研究对应。
- 训练版（选做）：用猜手是否猜对作为奖励，对小 VLM 画手做少量 RL 或拒绝采样微调。也可以把画手换成可微分的笔画参数，用 CLIPasso 式的优化，直接对猜手的分数求梯度。

### 2.4 实验与分析

1. 抽象曲线：准确率随笔画预算 K 的变化。对比 VLM 画手、CLIPasso 和人类草图（可用 QuickDraw 数据）。
2. 显著性对比：VLM 画手先画哪些部位？和人类画草图的顺序是否一致？比如画猫，先画耳朵还是先画身体。
3. 约定漂移：多轮之后，同一对玩家准确率上升，但换一个猜手（交叉配对）或换成人来猜，准确率下降多少。这个差值衡量"私有化"程度。
4. 群体效应：仿照 Drawing with Strangers，在多个模型组成的群体里轮换搭档，检查约定是否变得更通用、更容易被人看懂。
5. 可视化：同一目标在不同轮次的草图演化序列，适合作为报告主图。

### 2.5 风险与备选

- 小模型画得太差：画手用 API 模型，猜手用开源模型；或者先用 CLIPasso 作为可控画手。
- 约定没有形成：这本身也是发现，说明 VLM 缺乏上下文中的交流适应能力，可以写成分析结论。
- 人类实验规模：只需要猜图，每人 10 分钟即可，很容易找同学完成。

### 2.6 时间线（约 7 周）

| 周 | 任务 |
|---|---|
| 1 | 跑通 SketchAgent，搭建参照游戏框架和候选集（如 ImageNet 子集、QuickDraw 类别） |
| 2 | 抽象曲线和显著性实验 |
| 3–4 | 多轮交流和约定漂移实验 |
| 5 | 交叉配对、群体实验和人类评测 |
| 6–7 | 选做训练版，写报告，做 poster |

### 2.7 算力

主要成本是 API 调用（SketchAgent 画一张约 20 秒），可以用开源 VLM 降低成本。训练版需要单卡 24–48GB。


## 3. 先画再想：VLM 在图上自我标注辅助推理

**背景**
- VLM 在图上画 SVG 标注给人解释答案：[SketchVLM](https://arxiv.org/pdf/2604.22875v3)
- "Thinking with images" 主要靠裁剪和放大：[Thyme](https://proceedings.iclr.cc/paper_files/paper/2026/file/8080912b919ad0344c0d34e68983dfcb-Paper-Conference.pdf)

**创新点**
- 标注从"给人看"改为"给自己看"：模型先在图上画辅助线、圈出物体、编号，再读回标注后的图作答，无需训练。
- 在计数、迷宫、几何、图表任务上分析什么样的自我标注有帮助、什么样的会误导。

**亮点**：简单可行，结论适用于各种模型。

## 对比

| 方向 | 新颖度 | 展示效果 | 可行性 | 算力 |
|---|---|---|---|---|
| 1. 全局形状感知盲区 | 中高（现象和缩小修复已有人做，自适应缩小有 VACoT；切入点在人机心理测量曲线和逐层归因） | 很好 | 高 | 中（扩散模型 + VLM 推理） |
| 2. VLM 你画我猜 | 很高 | 很好 | 中 | 低到中（主要推理，可调 API） |
| 3. 先画再想 | 中高 | 好 | 高 | 低 |

**推荐 1 和 2**：创新点一句话能说清，结果图有视觉冲击力，失败也能分析出东西，符合课程"explore crazy ideas"的精神。方向 1 与授课老师 Jun-Yan Zhu 的生成模型方向尤其契合。

> 注：论文信息基于摘要和检索结果，写提案前需精读确认细节。
