# 文献调研：VLM 对全局 / 低频内容的感知盲区

五路检索：

- (1) benchmark 与失败研究
- (2) 人类视觉与人机心理物理
- (3) 机制与归因
- (4) 修复方法与缩放 / 主动感知
- (5) 错觉与隐藏图像的生成。

每路都做了关键词检索，并用 Semantic Scholar / OpenAlex / arXiv API 追溯了核心论文的引用。

**核实程度标注**
- [F] 读过全文或 HTML 正文
- [A] 读过摘要页或 API 记录
- [S] 只在检索结果或引用列表里看到标题
- [M] 来自记忆，本次未核实（多为经典论文，引用前需查 DOI）

**覆盖范围的限制**：第一轮 5 路都在中途用完了共享的网页搜索额度（每轮 200 次），之后又做了一轮 3 路补搜（未搜主题 + 新颖性复核、被引追溯、经典文献 Crossref 核实）。仍未完成的：IllusionBench 和 Fu et al. 的完整被引列表（Semantic Scholar 未收录，Google Scholar 访问几次后被拦截）；CamHarmTI、FreqBlind、Squint 太新，还没有被引记录；OpenReview 的 3 篇正文仍被反爬拦截（标题已通过检索确认）。所以下面的"没人做过"都应理解为"在约 450 次检索加引用追溯中没找到"，不等于确定不存在。10-25 又做了第三轮（撞车检查、全文精读、借鉴设计核查，见 6b、6c 节）。各轮次的汇总和遗留问题见第 7 节。

---

## 0. 结论：我们的创新点还剩什么

| 创新点 | 最接近的前作 | 判断 |
|---|---|---|
| 1. 人和 VLM 在同一组隐藏内容刺激、同一条连续强度 / 尺度轴上拟合心理测量曲线 | FreqBlind（3 个强度档，无人类数据）；SquintCtrl（5 档，无人类）；IllusionBench（13 档，人类只用于验证数据集，作者明确说不宜与 VLM 比较）；SMSP（人类只测了不限时和 1 秒两个条件）；DecoyBench（2 个分辨率）；Hu et al. 2026（连续轴、人和分类器都测了，但刺激是语义歧义）；Subramanian 2023（人和网络都有阈值，但用的是 CNN 和自然图像） | **仍是空白**，是最强的创新点 |
| 2. 在不微调的原始 VLM 上，从编码器、投影层到 LLM 逐层做探针和 patching，并跨编码器对比 | **Squint Text（冻结 Qwen3.5-9B，编码器第 6/12/18/24/27 层 + merger 做逻辑回归探针：有无隐藏文字 AUC 0.96–0.98，字形身份只有 0.61–0.72；只做了 token 均值替换的 knockout，没有 LLM 层探针，没有干净/损坏的 patching，只测了一个模型、只有文字）**；TET（分组件微调：只训编码器 HiddenText 86.7%，只训 LLM 0%）；CamHarmTI（微调后用探针定位到编码器早期层）；Hate in Plain Sight（只看 CLIP 最后一层，冻结探针 0.62）；SMSP（注意力分析） | **"瓶颈在哪一段"已有答案（编码器），编码器内部逐层探针 Squint 也做过一次**。另外，**编码器→投影层→LLM 全链路逐层探针这个方法本身已有人在其他任务上做过**：From Drop-off to Recovery（分割任务，发现投影层造成表示下降、LLM 再恢复）、FUGU（图表任务，探针 + patching）。仍然空白的是这几项的组合：隐藏 / 全局内容刺激 + 全链路探针 + 因果 patching + 跨 CLIP/SigLIP/DINOv2 对比 + 非文字刺激（形状、混合图、Navon）。必须引用以上 5 篇和这 2 篇 |
| 2b. token 数还是频率 | **实验结果互相矛盾**：TET Fig.5 发现直接缩小有帮助、token 数不变的模糊反而有害（作者解释为"语义偏置"，不是 token 数；具体数字只在图里）；Squint 发现 token 数不变的低通有帮助，但作者**自己承认**构造 64-token 输入时频率也变了，两者分不开；我们的 demo 支持频率。注意 TET 的 HiddenText 是拼贴图（不是扩散生成），刺激类型不同可能是矛盾来源 | 在受控刺激上做 2×2 析因设计，正好是 TET 和 Squint 都没做的 |
| 3. 编码器的整体形状能力能否预测 VLM 的盲区 | CSS（只测编码器）；Cambrian-1、Prismatic、MMVP（换编码器的对照框架）；Law of Vision Representation、RAVEL（编码器指标预测 MLLM 性能） | **在隐藏内容上没人直接测过**，可以给出可检验的预测：DINOv2 / SigLIP2 好于 CLIP-L |
| 4. 免训练、按图连续选尺度的缩小方法，并测细节任务代价 | VACoT（RL 学会调用缩小工具，**目标尺寸是连续的**，细节任务反而提升）；CARES（按图连续选分辨率，但为了省算力，最低 384px）；AVR（学习多视角门控）；SMSP（固定多视角） | **空间很窄**。Squint 发现按熵选尺度反而比固定 1/8 差（74.3 对 88.6），这是反面证据。建议降为分析项 |
| 附加：混合图像 / Navon 层级字母 / Kanizsa 用于测 VLM | Borji 2022（只测了 CNN 和 ViT，没有 VLM）；DecoyBench（文字版混合图像） | **没找到 VLM benchmark**，可以作为附加刺激类型 |
| 附加：把 ControlNet 强度换算成隐藏信号的物理频率 / 信噪比作为横轴 | SquintCtrl 做过频谱审计（隐藏信号 91% 的非直流能量低于 1/32 cycles/pixel） | 现有工作都直接用条件强度，没有和纹理、伪影的变化分开 |

**提案中不能声称的**：首次发现 VLM 看不出隐藏内容；首个自适应缩小；首次把瓶颈定位到编码器。

---

## 1. 现象：benchmark 与失败研究

### 1.1 隐藏内容 / 随尺度变化的图像（ControlNet 错觉、色点图、伪装）

| 论文 | ID / 会议 | 主要结果 | 人类基线 | 代码 / 数据 | 核实 |
|---|---|---|---|---|---|
| Hemmat et al. Hidden in Plain Sight: Evaluating Abstract Shape Recognition in VLMs（IllusionBench） | 2411.06287, NeurIPS'24 D&B | 场景元素排列成形状；RealisticVision + QR Monster，条件强度 0.75–1.60 共 13 档；多数 VLM 10–30% | 95.6–97.2%（人数前后不一致：60 / 106）；只用于验证数据集 | [代码](https://github.com/arshiahemmat/IllusionBench_codebase) / [数据](https://huggingface.co/datasets/arshiahemmat/IllusionBench)（CC-BY-NC） | F |
| Li et al. SemVink / HC-Bench | 2506.02803, EMNLP'25 | 112 张（56 文字、56 物体），强度 1.2–1.4；12 个 VLM 为 0–5.4%；缩到 32–128px 后 91–100%；高分辨率下约 1000 个 token 几乎重复 | 无（只说强度低于 1.2 时人看不出） | [代码](https://github.com/johnnyZeppelin/vlm-semvink) / [数据](https://huggingface.co/datasets/JohnnyZeppelin/HC-Bench)（MIT） | F |
| （SemVink 的早期版本）Hidden in Plain Sight: VLMs' Blind Spot for Optical Illusions | OpenReview jTEGFDTi5G | 未能打开 | ? | — | S |
| Tu et al. SMSP / IlluChar | 2603.23118 | 隐藏字符（噪声背景和 SD 背景）；Qwen3-VL-8B 13%→84%；提出"高频注意力偏置"；token 数 2.9 倍 | N=10：不限时 99%，1 秒 60%；所有被试都自发眯眼或后退 | [代码](https://github.com/Tujz2023/SMSP) / [数据](https://huggingface.co/datasets/Tujz/IlluChar)（无许可证） | F |
| Qu et al. Hate in Plain Sight | 2507.22617, ICCV'25 | 1,860 张（1,571 含隐藏信息）；9 个 VLM ≤0.10；模糊 + 直方图均衡让 GPT-4o 0.03→0.70；CLIP 的 t-SNE 按场景聚类而不是按隐藏信息；冻结探针 0.62，微调 0.82–0.94 | 3 位专家标注可见度三档（κ=0.78）；强度 0.8–1.0 时低可见度的图最多 | [代码](https://github.com/TrustAIRLab/HatefulIllusion) | F |
| Peng et al. Squint Text / SquintBench / SquintCtrl | 2610.13465 | 1,076 张真实审核图 + 合成集；原图最佳 24.4 ANLS，缩小后 68.6，OPSD 88.6；SquintCtrl 取 5 档强度并做频谱审计 | 无 | anonymous.4open.science | F |
| **Liu et al. ControlTrace / FreqBlind** | 2609.34807 | 6,000 张（轮廓、单词、非词）× 强度 1.0/1.5/2.0；Qwen2.5-VL 轮廓直接识别 1.1/5.5/12.3%；用 8.4M 的 U-Net 先恢复控制图再交给 VLM 识别，提升 26.9 个百分点；提出"频率盲" | **无（作者列为局限）** | anonymous.4open.science | F |
| Chen & Soydaner. Now You See the Hate (AVR) | 2607.19061 | 冻结 CLIP + 7 个视角 + 学习的门控；HatefulIllusion 93.2%；HC-Bench 上超过缩小 | 引用前人数据 | — | F |
| Li et al. CamHarmTI | 2512.03087, CVPR'26 Findings | 4,500 张伪装有害文字；GPT-4o 2.10%；微调 Qwen2.5-VL-7B 提升 55.9%，**探针显示提升集中在编码器早期层** | **100 人，>95.75%** | — | A |
| Cao et al. ArmorOCR / AdvSpot | 2608.20122 | 390 张对抗 OCR 图；判别 VLM 按图选教师视角，再做 GRPO | 无 | [代码](https://github.com/ant-research/ArmorOCR) | F |
| Xu et al. VACoT / AdvOCR | 2512.02361, CVPR'26 Findings | AdvOCR 100 题：GPT-5 17%，VACoT-3B 55% | 无 | — | F |
| Gao et al. Turing Eye Test（v2 改名 "Position: Reasoning After Perception Means Reasoning Without Vision"） | 2507.16863, ICML'26 position | HiddenText 150 张、3DCaptcha、ColorBlind、ChineseLigatures；15 个模型几乎都是 0（含 Claude 4 Sonnet、Qwen2.5-VL-72B） | 无 | turingeyetest.github.io | F |
| Rostamkhani et al. Illusory VQA | 2412.08169, CVPRW'25 | IllusionMNIST / FashionMNIST / Animals / Char（ControlNet）；低通滤波让 GPT-4o 在 MNIST 上 37%→68% | 96.7 / 74.6 / 93.0% | [代码](https://github.com/IllusoryVQA/IllusoryVQA)（MIT） | F |
| Grover et al. HueManity | 2506.03194, ICML'25 WS | 83,850 张石原式色点图；最好的 MLLM 33.6%（数字）/ 3%（字母数字） | **99.38 / 93.25%** | — | A |
| Zhang et al. ChromouVQA | 2512.05137 | 石原式色点图，9 类任务；低色度对比下人机差距大 | 有（摘要没给数字） | [代码](https://github.com/Chromou-VQA-Benchmark/Chromou-VQA) | A |
| Ling et al. ColorBlindnessEval | 2509.19070, ICLR'25 WS | 500 张石原图，9 个 VLM 都困难 | 有 | HF MM-Hallu | A |
| Hayashi et al. VLM Perception via Human Methods for CVD | EACL'26 | LVLM 能解释色盲测试，但模拟不了色盲者的感知 | 无 | — | A |
| Basoc et al. Spatial Colour Mixing Illusions | 2603.06141 | 8 种失真，强度递增；9 个 VLM 准确率崩塌，换更大的 LLM 无效 | **61 人**，明显更好；没有拟合曲线 | — | A |
| Anvekar et al. The Perceptual Observatory | 2512.15949, WACV'26 | 扰动和扩散风格化错觉下的人脸 / 文字定位 | 无 | — | A |
| Hua et al. Resolution Thresholds in VLM Detection of Harmful ASCII Art | 2606.29649 | 8 种构造方式 × 10 个分辨率 × 8 个 VLM；超过某个分辨率后检测率骤降 | 无 | — | A |
| Li et al. SmuggleBench (Making MLLMs Blind) | 2604.06950, ACL'26 | 1,700 个"人能读、模型读不出"的攻击，攻击成功率 >90%；失败分为"看不见"和"看见了没理解" | 无 | [代码](https://github.com/zhihengli-casia/smugglebench) | A |
| Ruan et al. MM-CamObj | 2409.16084, AAAI'25 | 伪装物体 benchmark | 无 | [代码](https://github.com/JCruan519/MM-CamObj) | A |
| MMCSBench | NeurIPS'25 D&B | 伪装场景 | ? | — | S |

### 1.2 元素排列、全局形状、格式塔、构型

| 论文 | ID / 会议 | 主要结果 | 人类基线 | 核实 |
|---|---|---|---|---|
| Doshi, Fel, Konkle, Alvarez. Visual Anagrams Reveal Hidden Differences in Holistic Shape Processing (CSS) | 2507.00493, NeurIPS'25 | 86 个编码器；DINOv2、SigLIP2、EVA-CLIP 最高；依赖中间层的长程注意力；BagNet 只有随机水平 | 无 | F |
| Zhou et al. TopoPerception | 2511.11831 | 拓扑性质（只能从全局判断）；所有 LVLM 都在随机水平，推理越强的模型越差 | 无 | F |
| Berman et al. VLMs have Tunnel Vision | 2507.13361, NeurIPS'25 | 轮廓追踪、比较、扫视任务；GPT-5 / Gemini 2.5 Pro / Claude 4 仅略高于随机 | "对人很简单" | A |
| Kanade et al. Do You See Me | 2506.02022 | 7 个心理学子任务（闭合、图形与背景、形状恒常性）；人 96.49%，最好的 MLLM <50% | **96.49%** | A |
| Huang et al. VisFactor | 2502.16435, NeurIPS'26 | 20 个认知因素测验，39 个 MLLM，最好 55.9% | ? | A |
| Liu et al. O-Bench | 2508.04059 | 遮挡感知，22 个 MLLM 远低于人；格式塔预测不稳 | 有 | A |
| Watahiki et al. Amodal Completion | 2507.05799, CogSci'25 | 总体接近人，随物体类型变化 | 有 | A |
| Eppel. Shape and Texture Recognition in LVLMs (LAS&T) | 2503.23062, CVPR'26 Findings | 70 万张以上；形状匹配和抽象纹理落后于人 | 有 | A |
| Rudman et al. Forgotten Polygons: MLLMs are Shape-Blind | 2502.15969, ACL'25 Findings | 正多边形 <50%；视觉 CoT 让数边从 7% 提到 93% | 无 | A |
| Jia et al. ASCIIEval | 2410.01733, ICLR'26 | 3,000+ 个 ASCII 艺术样本；细粒度文字识别和"整体视觉感知"此消彼长 | 无 | A |
| Wang et al. Text Speaks Louder than Vision (ASCII) | 2504.01589 | 字符语义与全局形状冲突时，模型强烈偏向文字 | 无 | A |
| ~~Zhang et al. Visible Yet Unreadable~~ | 2509.06996 | **已撤稿，不要引用** | — | A |
| Wang et al. KidVis | 2601.08292 | 儿童 95.32 对 GPT-5 67.33 | **95.32** | A |
| Agarwal et al. RCI: Global vs Local Reasoning score | 2509.23673, EMNLP'25 | 13 个 benchmark 中大多数用局部线索就能答对 | 无 | A |
| Tao et al. Probing MLLMs for Global and Local Semantics | 2402.17304, LREC-COLING'24 | 中间层比顶层更好地编码全局语义 | 无 | A |
| Athreya & Malladi. More Accurate, Less Human | 2608.10195, VIS'26 WS | 45 个模型的格式塔分组；闭源模型准确率高、与人一致性低 | 用已发表的人类数据 | F |
| Zhao et al. Seeing the Abstract: VisMet-Bench | CVPR'26 Findings | 754 对纯视觉隐喻图，11 个 MLLM；最好的 Gemini-2.5-Flash 56.4，人 87.7；形状 / 结构相似是核心线索 | **87.7 / 95.0%** | F |
| Qiu et al. Semantic Richness or Geometric Reasoning? | 2604.01848 | 语义内容越稀疏（草图、抽象画），旋转 / 缩放下的同一性判断越容易失败 | 无 | A |
| de Graaf. Perception of Ambiguous Tangram Shapes by VLMs（学士论文） | Leiden LIACS 2026 | BLIP-2、LLaVA-1.6、Qwen3-VL 对比 KiloGram 人类标注；形状越抽象，与人的一致性越低 | 用 KiloGram 人类数据 | F |
| Doshi et al. Bi-Orthogonal Factor Decomposition for ViTs | 2601.05328 | DINOv2 的整体形状加工来自中间层，这些层在保留位置结构的同时丰富内容 | 无 | A |
| Sha et al. Gestalt Vision / ELVIS | PMLR v284 (2025) | 接近、相似、闭合、对称、连续 | 有在线人类测试 | F |
| Li et al. (Tai Sing Lee) From Local Cues to Global Percepts (DiSRT) | 2506.00718 | MAE 的 ViT 出现错觉轮廓补全；分类微调会削弱全局敏感性 | 有 | F |
| Tartaglini & Lepori. I Walk the Line | 2604.09942 | ViT 中存在"连续性头"，消融后物体绑定能力受损 | 无 | F |
| Gavrikov et al. VLM shape bias | 2403.09193, ICLR'25 | VLM 比自己的编码器更偏形状；prompt 更容易把模型推向纹理而不是形状 | Geirhos 人类数据 | A |

### 1.3 混合图像 / 频率分层内容

| 论文 | ID | 主要结果 | 核实 |
|---|---|---|---|
| İncidelen et al. Sorry Robot, Happy Human (DecoyBench) | 2609.31403, EMNLP'26 WS | 300 张"轮廓字 + 阴影字"；512px 时模型只读出轮廓字，64px 时反转；人在 512px 时两层都能读 | F |
| Borji. CNNs and Transformers Perceive Hybrid Images Similar to Humans | 2203.11678 | 63,000 张水果混合图；CNN 和 ViT 与人定性一致。**没有 VLM 版本** | F |
| Zhou et al. Diagnosing Visual Ignorance in VLMs | 2606.06890 | 相关信息在解码器中层就能解出，但只有最后几层影响答案；许多预测在完全模糊后仍不变 | F |
| Fauzan et al. How Murky Before a VLM Knows It Cannot See? | 2610.22981 | 物理雾浓度轴；12–16 米时准确率减半，但模型在随机水平时仍很自信 | A |

**结论：没找到用混合图像测 VLM 的 benchmark**（arXiv API 检索 "hybrid image" 与 VLM/MLLM/CLIP 的组合，没有相关结果）。Navon 层级字母、Kanizsa 用于 VLM 也都没找到。

### 1.4 经典错觉、歧义 / 双稳图像、空想性错视

| 论文 | ID / 会议 | 主要结果 | 人类基线 | 核实 |
|---|---|---|---|---|
| Guan et al. HallusionBench | 2310.14566, CVPR'24 | 346 张 / 1,129 题；GPT-4V 31.4% 题对准确率 | 无 | A |
| Shahgir et al. IllusionVQA | 2403.15952, COLM'24 | GPT-4V 63%，人 91% | **91.03%** | A |
| Zhang et al. GVIL: Grounding Visual Illusions in Language | 2311.00047, EMNLP'23 | 与人对齐程度低，大模型稍好 | 有 | F |
| Ullman. The Illusion-Illusion | 2412.18613 | VLM 在长得像错觉、实际不是错觉的图上也报告错觉 | 无 | A |
| Zhang et al. IllusionBench+ | 2501.00848, ICME'25 | 1,051 张；GPT-4o 判断题 80.6% | 有 | A |
| Hou et al. VIA-Bench (Seeing Is Believing?) | 2602.01816 | 6 类，含格式塔；CoT 几乎无帮助 | 定性 | A |
| Sun et al. VI-Probe (Perceive or Recall?) | 2601.22150, CVPR'26 | 分级扰动；GPT-5 出现"记忆覆盖"；DataCV 2026 挑战赛的基础 | 无 | A |
| Shinozaki et al. FILM | 2506.05765, CogSci'25 | 真错觉和假错觉给出相同答案，说明靠先验而不是看 | 无 | A |
| Zhao et al. Illusion-Reasoning | 2607.27747, EMNLP'26 Findings | 真实场景错觉；推理能力不如宣称的那样强 | ? | A |
| Yang et al. MSIBench（情境错觉） | 2608.22232 | 27 种模型配置都易受影响 | 无 | A |
| Mao et al. RCID（颜色错觉） | 2412.06184 | 19,000 张真实场景颜色错觉；VLM 有类人偏差 | — | A |
| Gomez-Villa et al. The Art of Deception: Color Illusions & Diffusion | 2412.10122, CVPR'25 | 扩散模型的潜空间有类人的亮度 / 颜色偏移，用心理物理验证 | 有 | A |
| Agate et al. Bistable image captioning | 2606.08031, ICML'26 WS | 两种解读在 72% 的情况下同时激活；瓶颈在视觉塔之后 | 无 | A |
| Takatsuki et al. (How) Do MLLMs Report Bistable Images Like Humans? | 2609.13254, EMNLP'26 | LLaVA 在 duck-rabbit 和 Visual Anagrams 上；机制在图像 token 中 | 用文献数据 | A |
| Hu, DuTell, Girshick, Corbett. Generating Semantically Ambiguous Images | 2603.24730 | CLIP 插值得到连续的 duck→rabbit 轴，测人和分类器的类别边界 | **有心理物理实验** | A |
| **Ma et al. What Do VLMs See? Benchmarking VLMs on Ambiguous Images (AmbiBench)** | OpenReview R2dCGaqzYW，ICLR'26 投稿（匿名审稿版，本地 PDF `5981_What_Do_VLMs_See_Benchmar.pdf`，35 页） | 2,250 张图、9 类（伪装、双稳、**混合图**、颜色、多视角、几何、运动、多场景、mixed = 双稳 + 多场景）、2,723 题、12 个 VLM，用 LLM 评判答案。**混合图**：VLM 只有 8–19%；**近看（高频）解读远好于远看（低频）解读**（Gemini 2.5 Pro 80.8% vs 17.4%），和我们 demo 的混合图结果一致。双稳图：人 100%，最好的模型 40%。mixed：大多数模型 0%，GPT-5 7.1%。把 SemVink 归为"多场景（单个隐藏内容）"。**感知切换头**：给提示让模型换一种解读，比较换前换后的注意力头激活（余弦相似度），约 1% 的头、集中在中间层；屏蔽它们后准确率降到 0%；沿方向正向干预让 InternVL3-2B 的双稳图准确率从 29.1% 升到 41.8% | 每类只抽 10–30 张，每题至少 3 名众包工人，有伦理审批；混合图上人约 60%（表格抽取时排版错位，约 60–63%）。**图片尺寸固定，没有观看距离或尺度的变化，没有连续难度轴，没有心理测量曲线**；切换头分析只做了双稳和多场景，没有做混合图，也没有分析编码器 | **F（本地 PDF）** |
| Hamilton et al. Seeing Faces in Things | 2409.16143, ECCV'24 | 约 5,000 张空想性错视图；人与检测器差距大 | 有 | A |
| Chen et al. Pareidolia as a Diagnostic Probe | 2603.03989 | LLaVA 在 73% 的非人类空想性错视图上误报"人" | 无 | A |
| Newen et al. Ambiguous Optical Illusion Dataset | 2505.21589 | 动物对歧义图 | 无 | A |
| DataCV 2026 Challenge Task 1 | [repo](https://github.com/marvinli00/cvpr2026-VI-Probe-Competition) | 经典错觉原图 / 扰动版判断，630 张测试图 | — | A |

### 1.5 安全与对抗用途

| 论文 | ID / 会议 | 主要结果 | 人类基线 | 核实 |
|---|---|---|---|---|
| Ding et al. IllusionCAPTCHA | 2502.05461, WWW'25 | 错觉验证码；骗过 LLM 100% | **86.95%** 首次通过 | A |
| Zhang et al. MVCAP（运动视觉验证码） | 2609.27461, ACM MM'26 | 目标只能通过运动看出；最好的 GUI 智能体 16.8% | **99.6%** | A |
| Luo et al. Open CaptchaWorld | 2505.24878, NeurIPS'25 D&B | 20 类 225 题；最好的智能体 40% | **93.3%** | A |
| Wang et al. COGNITION: MLLM CAPTCHA solvers | 2512.02318, USENIX Sec'26 | 7 个 MLLM，18 种验证码 | 无 | A |
| Steering the Narrative: diffusion CAPTCHA | IEEE TIFS'26 | 引用了 SemVink | ? | S |
| Jiang et al. ArtPrompt | 2402.11753, ACL'24 | 用 ASCII 艺术越狱 | 无 | A |
| Cheng et al. Unveiling Typographic Deceptions | 2402.19150, ECCV'24 | 字体攻击 | 无 | A |
| Waseda et al. RIO-Bench | 2512.11899, ECCV'26 | 字体鲁棒性和读字能力之间的权衡 | 无 | A |
| Hard to Read, Easy to Jailbreak | 2605.07250, ACL'26 Findings | 降质（可能包括低分辨率）可以绕过安全对齐，说明缩小本身也有风险 | — | S |

### 1.6 其他相关的感知失败 benchmark

| 论文 | ID | 主要结果 | 核实 |
|---|---|---|---|
| Rahmanzadehgervi et al. VLMs are Blind (BlindTest) | 2407.06581, ACCV'24 | 7 个简单几何任务，平均 58%；编码器探针能解出 | A |
| Vo et al. VLMs are Biased | 2505.23941 | 对熟悉对象的修改版计数只有 17% | A |
| Tangtartharakul & Storrs. VLMs show widespread visual deficits on neuropsychological tests | 2504.10786 | 51 项测试，与人类常模对比，存在"临床显著"的低 / 中层缺陷 | F |
| Chen et al. BabyVision | 2601.06521, ICML'26 | Gemini3-Pro 49.7，成人 94.1，低于 6 岁儿童 | F |
| Lin et al. HVSBench | 2412.09603, CVPR'26 Findings | 85,000 个样本，人明显优于所有 MLLM | A |
| Li et al. MVP-Bench | 2410.04345 | GPT-4o 高层 56%、低层 74% | A |
| Li et al. The Last Visible Pixel (FineSightBench) | 2606.07861 | 目标约 12px 时感知饱和 | A |
| Lin et al. PerceptionBench | 2607.24957 | 16 个 MLLM 都不到 60% | A |
| Bao et al. Mandela-Bench | 2609.32763 | 模型回忆标准图像，删掉的人物仍有 72.7% 被说出 | A |
| Zhang et al. Slant-from-Texture | 2606.06714, ECCV'26 | VLM 只输出几个锚定的倾斜角 | A |
| Liang et al. ColorBench | 2504.10514, NeurIPS'25 D&B | LLM 的影响大于编码器 | A |
| Fu et al. NumerosityVLM | 2608.15425 | 数量信息在编码器早期就能解出 | A |
| Campbell et al. Binding problem lens | 2411.00238 | 计数和定位失败可以看作绑定问题 | A |

---

## 2. 机制：形状与纹理、整体与局部、频率、token

### 2.1 形状偏好、构型加工、格式塔（CNN / ViT / CLIP）

| 论文 | ID / 会议 | 主要结论 | 与本项目的关系 | 核实 |
|---|---|---|---|---|
| Geirhos et al. ImageNet-trained CNNs are biased towards texture | 1811.12231, ICLR'19 | CNN 偏纹理；提出 cue-conflict 刺激 | 本方向的经典起点 | M |
| Hermann, Chen, Kornblith. Origins and prevalence of texture bias | 1911.09071, NeurIPS'20 | 纹理偏好主要来自数据和增强，而不是架构 | RQ3：训练配方比骨干网络更重要 | A |
| Burgert et al. ImageNet-trained CNNs are not biased towards texture | 2509.20234, NeurIPS'25 | 受控的线索抑制实验显示 CNN 主要依赖**局部形状**；cue-conflict 方法有混淆 | 应把问题表述为"局部形状 vs 全局构型"，而不是"纹理 vs 形状" | A |
| Kim et al. REFINED-BIAS: reliability of cue conflict | 2603.10834 | 风格化 cue-conflict 得到的偏好估计不稳定 | 如果用形状偏好预测 VLM 表现，要谨慎 | F |
| Baker, Lu, Erlikhman, Kellman. DCNNs do not classify based on global object shape | PLOS CB 2018 | 打乱轮廓部件几乎不影响 CNN 的判断，锯齿状的局部边缘却会破坏判断 | 编码器忽略全局构型 | A |
| Baker & Elder. DL models fail to capture configural shape perception | iScience 2022 | 把轮廓上下错位会伤害人，对 DCNN 几乎没有影响 | 可以用作打乱构型的对照刺激 | A |
| Malhotra, Dujmović, Bowers. Feature blindness | PLOS CB 2022 | CNN 很容易学会人察觉不到的单像素特征 | 解释了为什么高频局部线索占上风 | A |
| Biscione & Bowers. Mixed evidence for Gestalt grouping in DNNs | 2203.07302, CBB'23 | 格式塔敏感性主要出现在最后几层，而且不稳定 | 逐层分析的模板 | A |
| Jacob et al. Qualitative similarities and differences… | Nat Commun 2021, doi:10.1038/s41467-021-22078-3 | **全文已核实（实验 12）**：随机初始化的 VGG-16 有明显全局优势；ImageNet 训练后早期层略有全局优势，后期层翻转成局部优势；AlexNet、GoogLeNet、ResNet-50/152 都没有全局优势 | 我们研究现象的缩小版；"训练会削弱全局优势"与 DiSRT 的发现一致 | A（已核实） |
| Kim, Reif, Wattenberg, Bengio, Mozer. NNs exhibit Gestalt closure | 1903.01069, CBB'21 | 用自然图像训练的 CNN 出现闭合 | 反例：全局补全能力并非完全没有 | A |
| Tuli et al. Are CNNs or Transformers more like human vision? | 2105.07197, CogSci'21 | ViT 更偏形状，但与人仍有很大差距 | RQ3 架构效应 | A |
| Naseer et al. Intriguing properties of ViTs | 2105.10497, NeurIPS'21 | 遮掉 80% 的 patch 仍保留约 60% 准确率，打乱 patch 顺序也基本不受影响 | ViT 像"一袋 patch"，不太依赖全局顺序 | A |
| Doshi et al. CSS | 2507.00493 | 见 1.2 | **RQ3 的编码器指标** | F |
| Lu et al. Adopting a human developmental visual diet yields robust, shape-based AI vision | 2507.03168 | 模仿婴儿视力和对比敏感度发育的课程（先模糊后清晰），得到目前最强的形状依赖，背景中的抽象形状识别达到最好水平 | RQ3；也可作为"低频感知训练"的基线 | A |
| Hernández-Cámara et al. CLIP texture-shape evolution | 2508.09814 | CLIP 训练过程中从偏纹理转向偏形状 | 不同 checkpoint 的结果可能不同 | F |
| Arnold & Gröbner. Locating and editing figure-ground in ViTs | 2603.06407 | BEiT 在后层突然决定图形和背景；放大早期一个头（L0H9）就能翻转结果 | 头级编辑的方法模板 | F |
| Adeli et al. Human-like object grouping in self-supervised ViTs | 2603.13994 | DINO 与人最一致；patch 相似度指标能预测人的行为 | 可以改成隐藏形状的探针 | F |
| Tangemann et al. ViTs learn Gestalt-like figure-ground cues | 2607.08932 | 25 个 ViT，**逐层线性探针**；对称性只在均匀区域可解出，有纹理的区域解不出 | **最接近我们编码器侧探针设计的先例**；"纹理破坏全局结构"与 ControlNet 刺激一致 | F |
| Lonnqvist et al. Contour Integration Underlies Human-Like Vision | 2504.05253, ICML'25 | 轮廓碎片化；以轮廓保留比例为连续轴，比较 50 个人和 1000 多个模型 | 连续轴人机曲线的方法先例 | A |
| Ranasinghe et al. Perceptual Grouping in Contrastive VLMs | 2210.09996, ICCV'23 | 对比学习 VLM 中的分组能力 | 背景 | S |
| Kubilius, Bracci, Op de Beeck. DNNs as models of human shape sensitivity | PLoS CB 2016 | — | 背景 | M |
| Kato & He. Systematic image perturbations reveal persistent gaps | iScience 2026 | 200 多个 DNN 与人比较；只有全局形状能判断时，所有模型都远不如人 | 强有力的动机 | F |

### 2.2 频率视角

| 论文 | ID / 会议 | 主要结论 | 与本项目的关系 | 核实 |
|---|---|---|---|---|
| Rahaman et al. On the spectral bias of NNs | 1806.08734, ICML'19 | 网络先拟合函数空间中的低频 | 理论背景（注意：这和图像频率不是一回事） | A |
| Yin et al. A Fourier perspective on model robustness | 1906.08988, NeurIPS'19 | 傅里叶热图；增强会在高频和低频的鲁棒性之间此消彼长 | 每个编码器的傅里叶敏感性可作为 RQ3 的廉价预测指标 | A |
| Wang et al. High-frequency component helps explain generalization | 1905.13545, CVPR'20 | CNN 利用人察觉不到的高频成分 | 核心的频率论述 | A |
| Abello et al. Dissecting the high-frequency bias | CVPRW'21 | — | 背景 | A |
| Park & Kim. How do ViTs work? | 2202.06709, ICLR'22 | 自注意力像低通滤波，卷积像高通 | **与现象矛盾**：ViT 本应偏低频，说明信息可能丢在别处 | A |
| Bai et al. HAT: revisiting high-frequency components | 2204.00993, ECCV'22 | ViT 对高频利用不足 | 同上 | A |
| Wang et al. Frequency shortcut perspective | 2307.09829, ICCV'23 | 各类别各自的频率捷径 | 可以用来找编码器依赖哪些频段 | A |
| **Subramanian, Sizikova, Majaj, Pelli. Spatial-frequency channels, shape bias, and adversarial robustness** | 2309.13190, NeurIPS'23 Oral | 临界频带掩蔽：人的通道约 1 倍频程宽，网络约宽 2 倍；通道宽度与形状偏好相关 | **人和模型阈值对比的直接方法先例**（但用的是 CNN 和自然图像）；[代码](https://github.com/ajaysub110/critical-band-masking) | A |
| Robust DL models rely on low-frequency info | PLOS CB 2023 | — | RQ3 | S |
| Wolff, Klein, Rusak, Wichmann, Brendel. Low-pass filtering improves behavioral alignment | 2602.13859 | 推理时模糊让 CLIP 的人机差距减半；最优滤波宽度接近人的对比敏感函数 | 支持把模糊当作因果操纵 | F |
| Cui et al. HAFI-VLM | 2608.02124 | 编码器逐层频率特性固定，微调后几乎不变（"频谱僵化"） | RQ2：编码器侧的频率特性不随问题而变 | F |
| Wani et al. Same Answer, Different Representations | 2602.06652 | 视觉 token 的频谱敏感性指标 | 可用于内部分析的指标 | F |
| Zhou et al. Diagnosing Visual Ignorance | 2606.06890 | 见 1.3 | RQ2 方法：模糊扫描 + 层间交换 | F |
| Cai et al. Do CV foundation models learn low-level HVS characteristics? | 2502.20256, CVPR'25 | — | 背景 | S |
| VFA: Vision Frequency Analysis of Foundation Models and Human | 2409.05817 | — | 背景 | S |
| Multi-Frequency Contrastive Decoding | EMNLP'25 | 与去掉高频 / 低频的输入做对比解码 | 方法 | F |
| Language-guided Frequency Modulation (LFM) | CVPR'26 | 由文本给频谱打分；全局问题会把权重推向低频 | 方法 | F |

### 2.3 Patch、token、寄存器、注意力汇聚点

| 论文 | ID / 会议 | 主要结论 | 与本项目的关系 | 核实 |
|---|---|---|---|---|
| Darcet et al. ViTs need registers | 2309.16588, ICLR'24 | 背景区域的 patch 里出现高范数的伪影 token，承担全局计算 | **假设**：全局低频信息可能存在少数高范数 token 里，被投影层或 LLM 忽略。探针时要单独看这些 token | A |
| Jiang, Dravid, Efros, Gandelsman. ViTs don't need trained registers | 2506.08010, NeurIPS'25 | 推理时加寄存器就能移除伪影，对 VLM 也有改善 | 一种廉价的因果干预 | A |
| Sun et al. Massive activations in LLMs | 2402.17762, COLM'24 | CLIP ViT-L 和 DINOv2 中也有极大激活 | 同上 | A |
| Kang et al. See What You Are Told: visual attention sink | 2503.03321, ICLR'25 | 无关的图像 token 吸走了注意力 | LLM 内部丢失信息的候选机制 | A |
| Chen et al. FastV | 2403.06764, ECCV'24 | 第 2 层以后视觉 token 几乎得不到注意力 | patching 应该关注 LLM 的早期层 | A |
| Li et al. Unseen Bias: norm discrepancy in Pre-Norm MLLMs | 2512.08374 | 视觉 token 范数过高，导致融合效果差 | 投影层与 LLM 接口处的信息损失 | F |
| Ghosh et al. Do VLMs need to process image tokens? | 2604.09425, CVPRW'26 | 图像 token 的表示在 LLM 早期就稳定下来，之后几乎不再变化 | **编码器缺失的全局信息，不太可能在 LLM 中被补回来** | F |
| Raghu et al. Do ViTs see like CNNs? | 2108.08810, NeurIPS'21 | 低层同时有局部头和全局头，取决于预训练规模 | 逐层注意力距离分析 | A |
| Beyer et al. FlexiViT | 2212.08013, CVPR'23 | 附录 K：patch 越大形状偏好越强，主要因为纹理准确率下降而不是形状准确率上升 | 可以把 patch 大小 / 有效分辨率作为一个变量 | F |
| Mannes et al. How ViTs Represent Position: APE vs RoPE | 2610.13992 | 绝对位置编码存成显式的行列特征，打乱后 top-1 掉 24–31 点；RoPE 在注意力里构建位置 | 还没人研究 RoPE 和 APE 对全局形状的影响，这是一个空白 | A |
| Shi et al. Geometry without Position? | 2601.22231 | 14 个基础 ViT 中，位置编码因果地决定空间结构 | [代码](https://github.com/shijianjian/vit-geometry-probes) | A |
| Chew et al. Is CLIP Cross-Eyed? | 2604.05971, COLM'26 | CLIP 有中心偏置，偏离中心的内容会因池化而消失 | **混淆变量**：隐藏内容要居中，或者把位置作为变量 | A |
| Qin et al. Patch-based negative augmentation | 2110.07858, NeurIPS'22 | 打乱 patch 顺序后 ViT 仍能预测正确 | **对照实验**：打乱隐藏内容图的 patch，VLM 是否给出同样答案 | A |
| Bolya et al. Perception Encoder | 2504.13181, NeurIPS'25 | 最好的特征在中间层而不是输出层 | LLaVA 默认取倒数第二层，可能丢掉了全局特征 | A |
| Liu et al. Seeing Before Answering | 2608.16263, ECCVW'26 | 14 个模型 × 任务组合中，有 13 个的默认取层不是最优 | 支持探针要覆盖编码器的所有层 | F |

---

## 3. 归因：信息丢在哪一层

### 3.1 一般任务上的探针和 patching

| 论文 | ID / 会议 | 主要结论 | 与本项目的关系 | 核实 |
|---|---|---|---|---|
| Fu, Bonnen, Guillory, Darrell. Hidden in plain sight: VLMs overlook their visual representations | 2506.08008, COLM'25 Outstanding | VLM 在深度和对应任务上接近随机，但它自己的编码器能做对；瓶颈在 LLM | RQ2 的问题框架；只换编码器的对照模型；[代码](https://github.com/stephanie-fu/hidden-plain-sight) | F |
| Rahmanzadehgervi et al. VLMs are Blind | 2407.06581 | 编码器探针能解出简单几何任务 | 同上 | A |
| **Wu et al. From Drop-off to Recovery: mechanistic analysis of segmentation in MLLMs** | 2603.17228, LNCS 2026 | **编码器、投影层、LLM 全链路逐层探针** + 注意力阻断：投影层造成表示下降，LLM 的注意力再把它恢复；因果注意力限制了早期 token 位置的恢复 | **和我们计划的流程完全一样**，只是任务是分割。提案里要引用，并说明我们的区别在刺激（隐藏 / 全局内容）和因果 patching | A |
| Zhang et al. Grid2Matrix: Digital Agnosia in VLMs | 2604.09687 | 网格变大时准确率在早期就急剧崩塌；编码器探针保留的信息远多于输出；错误与格子是否对齐 patch 边界有关 | RQ2 / RQ3 的部分先例；**patch 边界对齐是一个要控制的混淆变量** | S |
| Theodoridis et al. Probing Visual Concepts in Lightweight VLMs for Automated Driving | 2603.06054 | 反事实图像集 + 5 个 VLM 的逐层线性探针：有无可线性解出，朝向只隐式存在或不存在；有些概念编码了但没被用上 | "最小对 + 逐层探针"的先例 | A |
| Li et al. Seeing or Knowing? (WhatIfVis) | 2607.26326 | 粗粒度属性可以从最后一层的图像 token 重建，所以失败发生在感知之后 | RQ2 | A |
| Wang et al. In-Context Learning Can Help VLMs Overcome Training Priors | 2610.12942 | 与先验冲突的例子上，ICL 带来 +9.7–30.3%；但能力本身缺失时没有帮助 | 可作为对照：区分"先验覆盖"和"感知缺失" | A |
| **Nooralahzadeh et al. Arbitration Failure, Not Perceptual Blindness** | 2604.09364 | 10 个 VLM 中，属性在早期层就能解出（AUC>0.86）；**只 patch 最后一个 token 没有效果，patch 全部图像 token 能翻转 60–84% 的输出** | **最可直接复用的 RQ2 协议** | F |
| **Chandhok et al. Response Wide Shut?** | 2507.10442, ACL'25 | 分别在编码器、投影层、LLM 三个阶段做探针；信息常在编码器和投影层保留，到输出时才丢失 | **与我们的流程完全相同**（只是用的是普通任务） | A |
| Shahgir et al. VLMs Need Words | 2604.02486, COLM'26 | 没有可命名的语义锚点时，细节被忽略 | 隐藏字母是可命名的，所以失败更可能出在感知或编码器侧 | F |
| Neo et al. Towards interpreting visual info processing in VLMs | 2410.07149, ICLR'25 | 物体信息集中在物体所在的 token；logit lens | 我们的内容是分布式、全局的，不集中在某些 token | F |
| Kaduri, Bagon, Dekel. What's in the image? | 2411.17491, CVPR'25 | 问题 token 携带全局图像信息；图像到文本的信息流主要发生在中间约 25% 的层 | 告诉我们该 patch 哪些层；[代码](https://github.com/OmriKaduri/vlm-interp) | A |
| Zhang et al. Cross-modal information flow in MLLMs | 2411.18620, CVPR'25 | 注意力阻断：浅层是整图到问题，中层是物体信息 | 可复用的阻断协议 | A |
| **Salazar et al. Pathways of visual information flow** | 2607.03358 | 存在直接和经由文本两条路径；消融一条后模型会改走另一条 | **设计上要注意**：消融结果反映的是模型能做什么，而不是平时怎么做 | F |
| Li et al. Lost in Embeddings | 2509.11986, EMNLP Findings'25 | 投影层改变了 40–60% 的近邻关系 | 投影层阶段的度量 | F |
| Yoshida et al. Nodes Are Early, Edges Are Late | 2603.02865 | 信息在哪一层变得线性可解，取决于信息的类型 | 先例 | F |
| Rajaram et al. Line of Sight | 2506.04706 | LLaVA-Next 的残差流中可线性解出类别，并且可以用来操控输出 | 探针 + 操控方法 | F |
| Ben-Levi et al. Mirage Probes | 2606.13870 | "不给图也能回答"在各个位置都可线性解出 | 用来控制语言先验 | F |
| Deng et al. Causal probing for internal visual representations | 2605.05593, EMNLP'26 | 实体信息是局部的，抽象概念是分布式的 | 全局形状大概是分布式的，预期效应会比较分散 | F |
| He et al. Structural graph probing of VLMs | 2603.27070, CVPR'26 | 逐层神经元共激活图 | 另一种探针 | F |
| Savietto et al. Geometry of representational failures | 2602.07025 | 概念向量的重叠能预测错误模式 | — | F |
| Basu et al. MultimodalCausalTrace | 2406.04236, NeurIPS'24 | LLaVA 从早期 MLP 和注意力层检索信息 | 因果追踪工具 | A |
| Golovanevsky et al. What do VLMs NOTICE? | 2406.16320, NAACL'25 | 用语义最小对代替高斯噪声做 patching | **用"有隐藏内容 / 无隐藏内容、纹理相同"的最小对来做 patching** | A |
| Palit et al. Causal tracing tool for BLIP | 2308.14179, ICCVW'23 | — | 工具 | A |
| Jiang et al. ProjectAway | 2410.02762, ICLR'25 | 对图像 token 做 logit lens 能区分真实物体和幻觉物体 | 隐藏文字的图像 token 中，"字母 X" 会不会出现 | A |
| Schwettmann et al. Multimodal neurons in text-only transformers | 2308.01544, ICCVW'23 | — | 投影层到 LLM 的转换 | A |
| Goh et al. Multimodal neurons | Distill 2021 | 读文字的神经元；字体攻击 | 读文字的神经元可能与隐藏文字竞争 | A |
| Gandelsman et al. Interpreting CLIP via text decomposition (TextSpan) | 2310.05916, ICLR'24 | 把 CLIP 输出分解到各个头；给头标注功能（形状、颜色、位置） | **找出 CLIP 的"形状头"，测它们对隐藏内容的反应** | A |
| Gandelsman et al. Second-order effects of neurons in CLIP | 2406.04341, ICLR'25 | — | 同上 | A |

### 3.2 在隐藏内容 / 错觉图上的归因（与创新点 2 直接相关）

| 论文 | 做了什么 | 没做什么 |
|---|---|---|
| Gao et al. TET (2507.16863) [F] | 对 Qwen2.5-VL-7B 分组件微调（HiddenText：只训编码器 86.7%，全量 90.0%，只训 LLM 0%，只训投影层 0%）；Grad-CAM（7B 和 72B，ViT 和 LLM 多层均匀采样，**纯定性**）：ViT 注意力常落在字符区域之外，LLM 系统性地不关注关键区域；**Fig.5：缩小因子和模糊因子 0–20，直接缩小有帮助，缩小后再放大（模糊）反而变差**，作者解释为"语义偏置"（空间细节在文本对齐的表示中被压缩），**没有给出具体分辨率和准确率**。HiddenText 的生成方式（附录 A.1）：把字符拆成元素、用主题相关的图像块替换、多尺度合成，**不是 ControlNet / 扩散生成**，没有强度轴 | 没有探针、没有定量的逐层指标、没有 patching、没有人类数据；微调收益不能迁移到其他视觉风格 |
| Li et al. CamHarmTI (2512.03087) [A] | 微调后用探针发现提升集中在编码器早期层 | 分析的是微调后的模型，不是原始模型；没有 patching |
| Qu et al. Hate in Plain Sight (2507.22617) [F] | CLIP 最后一层：t-SNE、余弦相似度、相关性图、冻结线性探针（0.62） | 只看了单层；没有 LLM 侧分析；没有 patching |
| Tu et al. SMSP (2603.23118) [F] | 注意力分析，提出"高频注意力偏置" | 不是逐层的，也没有因果验证 |
| Li et al. SemVink (2506.02803) [F] | token 冗余分析 | 行为层面 |
| Peng et al. Squint (2610.13465) [F] | **冻结 Qwen3.5-9B 的编码器逐层探针**（第 6/12/18/24/27 层 + 2×2 merger，merger 对 AUC 的影响 ≤0.018）：有无隐藏文字 AUC 0.956–0.981，字形身份弱（中文最高 0.718 在第 18 层，拉丁 0.612），用真实区域池化后升到 0.799，因此认为**空间选择是瓶颈**；视觉 token 均值替换的 knockout；**token 数固定时低通仍有帮助（约 400 token 时 26.4→39.3，64 token 加强低通时 67.0）**，σ 扫描不单调 | 没有 LLM 层探针；没有干净/损坏的因果 patching；只测了一个模型；只有文字刺激；token 数和频率没有完全分开 |
| Tartaglini et al. Diagnosing Bottlenecks in Data Visualization Understanding (FUGU) (2510.21740) [A] | 3 个 VLM 上做 activation patching + 线性探针；编码器能解出正确坐标，但输出错误，错误出在"视觉到语言的交接处" | 用的是图表，不是隐藏内容；**是我们编码器→投影层→LLM patching 最接近的方法模板** |
| Encoded but Disconnected (2610.00024) [A] | 在 LLaVA-1.5 / Qwen2.5-VL / InternVL3 的 POPE 错误样本上做 patching：68–91% 的错误中，中间层含有正确答案，但逐层 patching 翻转了 0% | 用的是普通任务；**方法上的警示**：逐层 patching 可能完全无效，要配合全序列 patching（Arbitration Failure） |
| Agate et al. Bistable captioning (2606.08031) [A] | 在 CLIP 层上用 SAE，结论是瓶颈在视觉塔之后 | 用的是双稳图像，不是隐藏内容 |

**结论（补搜后修正）**：编码器内部的逐层探针 Squint 已经在一个模型、文字刺激上做过。但从编码器、投影层一直到 LLM 各层的全链路探针加因果 patching，并跨编码器对比、覆盖非文字刺激，目前**没有找到**。

**方法上的提醒（来自补搜）**：
- Encoded but Disconnected (2610.00024)：中间层含有答案，但逐层 patching 翻转了 0%。
- Arbitration Failure (2604.09364)：只 patch 最后一个 token 无效，patch 全部图像 token 有效。
- Salazar et al. (2607.03358)：消融后模型会改走另一条路径。
- 所以 patching 要用全部图像 token，配合"有/无隐藏内容"的最小对，并预期逐层效应可能很弱。

### 3.3 工具

| 工具 | 链接 | 用途 |
|---|---|---|
| Prismatic VLMs (Karamcheti et al., 2402.07865, ICML'24) | [代码](https://github.com/TRI-ML/prismatic-vlms) | 只换编码器的受控 VLM 系列，**RQ3 最干净的测试平台** |
| nnsight / NDIF (2407.14561, ICLR'25) | [代码](https://github.com/ndif-team/nnsight) | 推荐用于 HF 版的 LLaVA 和 Qwen-VL 做 patching |
| ViT-Prisma (2504.19475) | [代码](https://github.com/soniajoseph/ViT-Prisma) | CLIP / DINOv2 / SigLIP 的 hook 和 SAE |
| LVLM-Interpret (2404.03118, CVPRW'24) | [代码](https://github.com/IntelLabs/lvlm-interpret) | 可视化 |
| llava-interp (Neo et al.) | [代码](https://github.com/clemneo/llava-interp) | logit lens、注意力阻断 |
| TransformerLens | [代码](https://github.com/TransformerLensOrg/TransformerLens) | 通用工具 |

### 3.4 编码器选择

| 论文 | ID / 会议 | 主要结论 | 与本项目的关系 | 核实 |
|---|---|---|---|---|
| Tong et al. Eyes Wide Shut / MMVP | 2401.06209, CVPR'24 Oral | CLIP 盲对：CLIP 认为相似、DINOv2 认为不同的图像对；混合 CLIP 和 DINOv2 特征有帮助 | **编码器盲区的经典论证**；可以直接比较 CLIP 和 DINOv2 在"有 / 无隐藏内容"图像上的嵌入距离 | A |
| Tong et al. Cambrian-1 | 2406.16860, NeurIPS'24 | 固定 LLM，换了 20 多个编码器；SigLIP 总体最好，DINOv2 在视觉中心任务上缩小差距 | 换编码器的协议 | A |
| Karamcheti et al. Prismatic VLMs | 2402.07865, ICML'24 | 受控扫描骨干、分辨率、训练配方 | 现成的只差编码器的 VLM | A |
| Kar et al. BRAVE | 2404.07204, ECCV'24 | 不同编码器有不同盲区 | — | A |
| NVIDIA. Eagle | 2408.15998, ICLR'25 | 混合编码器 | 基线 | A |
| Yang et al. Law of Vision Representation (AC score) | 2408.16357 | 跨模态对齐 × 对应性能预测 MLLM 性能 | 可与 CSS、频率特性比较的编码器指标 | A |
| Yang, Tang et al. RAVEL | 2610.05413 | 免训练的检索指标，能预测编码器在 MLLM 中的表现 | RQ3 的基线预测指标 | F |
| Fan et al. Web-SSL | 2504.01017, ICCV'25 | 大规模 DINOv2 式自监督学习在 VQA 上能追平 CLIP | 数据比语言目标更重要 | A |

**已有证据给出的可检验预测**：CSS 显示 DINOv2 / SigLIP2 的整体形状能力最强；TET 显示问题出在编码器；Hate in Plain Sight 测的开源 VLM 都用 CLIP。所以，用 DINOv2 或 SigLIP2 编码器的 VLM 应该更能看出隐藏内容。**还没有人直接测过**。

---

## 4. 修复方法

### 4.1 针对错觉 / 隐藏内容的修复

| 方法 | ID / 会议 | 做法 | 免训练 | 是否自适应尺度 | 代价是否测量 | 核实 |
|---|---|---|---|---|---|---|
| SemVink | 2506.02803 | 固定缩到 32–128px | 是 | 否（局限中把动态多尺度列为未来工作） | 否 | F |
| SMSP | 2603.23118 | FFT 硬低通 + 缩小后补边，生成 3 个固定视图，与原图一起输入 | 是 | 否 | **是**：SimpleVQA 47.5→46.5，MMStar 71→68，RealWorldQA 70→71；token 2.9 倍，延迟 1.32 倍；去掉原图后通用任务崩溃 | F |
| Illusory VQA | 2412.08169 | 高斯低通 + 微调 | 滤波部分是 | 否（未来工作：可学习滤波器） | 否 | F |
| Low-pass alignment (Wolff) | 2602.13859 | 推理时模糊 | 是 | 否 | — | F |
| DDP (Han et al.) | 2604.04838, CVPRW'26 | Gemini-3 智能体流程，每个阶段固定降质（轻模糊、约 150px、≤80px） | 是 | 否 | 报告了提升，但 V* 数字前后不一致 | F |
| Tool-guided VLM (Wang & Wang) | 2603.29428, CVPRW'26 | 画线、裁剪、并排比较、通道分离 | 是 | 没有缩放工具 | — | F |
| Illusion-Aware Preprocessing (Zha) | 2605.08841, CVPRW'26 | 按错觉类型选预处理，5 票集成 | 是 | 否 | — | F |
| SQI (Guo) | 2604.26250, CVPRW'26 | 纯推理约束 | 是 | — | — | F |
| **Squint OPSD (Peng)** | 2610.13465 | 自蒸馏，教师看固定 1/8 视图 | 否 | 否。**按熵选教师尺度反而更差**（最小熵 74.3、最大熵 80.5、平均 83.1，固定 1/8 为 88.6） | **是**：AI2D/DocVQA/OCRBench 86.7/95.9/879 → 85.3/93.0/833；推理时加 1/8 视图会让 AI2D 降到 52.4 | F |
| ArmorOCR | 2608.20122 | 由判别 VLM 按图选教师视图，再做 GRPO | 否 | 学习的，离散 | 通用 OCR"相当" | F |
| **ControlTrace** | 2609.34807 | U-Net 恢复控制图 | 否 | — | +7.4ms；**认为变换类方法对参数和视角的选择很敏感** | F |
| **AVR (Now You See the Hate)** | 2607.19061 | 7 个固定视角 + 学习的软门控 | 门控需要训练 | 学习的门控，视角库里没有缩小 | 只测了良性错觉的特异性（90.6%） | F |
| CamHarmTI | 2512.03087 | 微调 | 否 | — | — | A |
| Hate in Plain Sight | 2507.22617 | 试了模糊、缩小、平铺、灰度、直方图均衡、伽马、梯度、边缘 | 变换部分是 | 否 | 否 | F |
| TET | 2507.16863 | 只微调视觉编码器 | 否 | — | — | F |
| **VACoT** | 2512.02361, CVPR'26 Findings | RL 智能体，可调用裁剪、放大、**缩小**、旋转、翻转、去噪、边缘工具；在 Qwen2.5-VL-3B 上三阶段训练（约 4M SFT + GRPO 66.4K，约 4,600 GPU 小时） | 否 | **学习的，而且是连续的**：`resize(image, width, height, interpolation)` 自由指定目标尺寸（例如 1024² → 80×80）；HC-Bench 上 67.8% 的回答调用了 resize | **是，而且细节任务反而提升**：TextVQA 79.1→85.3，OCRBench 82.4→87.7，V* 73.8→82.7，HR-Bench 61.3→72.7 | F |
| Spatial Colour Mixing | 2603.06141 | "仿人"预处理 | 是 | — | — | A |

### 4.2 多尺度 / 多分辨率编码器与 MLLM 设计

| 论文 | ID | 做法 | 核实 |
|---|---|---|---|
| Shi et al. S² (When do we not need larger vision models) | 2403.13043, ECCV'24 | 小 ViT 在多个尺度上运行，特征拼接 | S |
| Xu et al. LLaVA-UHD / v2 | 2403.11703 / 2412.13871 | 切片 + 低分辨率全局视图 / 特征金字塔 | S |
| Li et al. Mini-Gemini | 2403.18814 | 低分辨率 token 作为查询，挖掘高分辨率特征 | S |
| Chen et al. InternVL 1.5 | 2404.16821 | 动态切片 + 448px 缩略图（没找到去掉缩略图的消融实验） | S |
| Wang et al. Qwen2-VL | 2409.12191 | 原生动态分辨率 | S |
| Cai et al. Matryoshka Multimodal Models | 2405.17430, ICLR'25 | 推理时选择粗到细的嵌套 token 集 | S |
| Li et al. FlexAttention | 2407.20228 | 低分辨率 + 按注意力选高分辨率 token | S |
| Luo et al. LLaVA-HR | 2403.03003 | 双分辨率通路 | S |
| Dragonfly | 2406.00977 | 多分辨率放大编码 | S |
| One Patch Doesn't Fit All | ICLR'26 | 自适应 patch 大小 | S |
| Yang et al. MRD | 2512.02906, CVPR'26 | 跨尺度融合，防止切片把大物体切碎 | F |
| Wei et al. Zooming without Zooming / ZoomBench | 2602.11858 | 把裁剪级监督蒸馏进全图单次推理 | F |
| Huang et al. Progressive-View OPD | 2609.32333 | 蒸馏时从裁剪逐步过渡到全图 | F |

**去掉全局缩略图的消融（补搜）**：
- InternVL 1.5、LLaVA-UHD：没有这个消融。InternVL 2/2.5/3 没找到，但没搜全。
- **Beyond LLaVA-HD (2406.08487) Table 4 "only Local"**：交替训练时 GQA 62.96→53.21；端到端训练时 POPE 82.9→43.4、GQA 61.9→38.7。
- **Image Tiling for High-Resolution Reasoning (2512.11167)**：3×3 切片去掉全局视图后，GQA −15.3、TextVQA −13.4、MM-Vet −13.9、POPE 77.0→33.0。

**结论**：全局视图对组合和布局信息很重要，但这些消融都没有专门测全局形状感知。缩略图的引入理由都是提供布局上下文。

### 4.3 自适应分辨率 / 尺度选择

| 论文 | ID | 做法 | 会不会选更粗的尺度 | 测过错觉吗 | 核实 |
|---|---|---|---|---|---|
| **Kimhi et al. CARES** | 2510.19496, ACL'26 | 350M 的选择器预测最小够用的分辨率（384–1024px），推理时可连续插值 | **会，按图连续选**，但下限 384px，目的是省算力 | 否 | F |
| Yang et al. VisionThink | 2507.13348 | 先用半边长输入，RL 策略决定是否要全分辨率 | 粗到细，只升不降 | 否 | F |
| Lin et al. AdaptVision | 2512.03794, CVPR'26 | 低分辨率 + 学习的裁剪工具 | 先粗后放大 | 否 | F |
| Shi et al. Q-Zoom | 2604.06912 | 门控网络在粗视图够用时跳过高分辨率 | 默认粗视图 | 否 | F |
| Kimhi et al. WaveCLIP | 2509.21153 | 小波层级由粗到细，按置信度提前退出 | **按图、按置信度** | 否 | F |
| LLMind | 2603.14882, CVPR'26 | 莫比乌斯中央凹变形，推理时逐图优化 | 保留粗略外周 | 否 | S |
| Tran et al. ViRGo (Look Before You Zoom) | 2606.21968 | 先估计物体尺度，再在全局 / 局部放大 / 注意力检索之间路由 | 不会低于默认分辨率 | 否 | F |
| Pan et al. FMVR | 2603.11220 | 频率代理 | — | 否 | F |
| Li et al. Res-Bench | 2510.16926 | 12 个分辨率级别的稳定性 benchmark | — | 否 | F |
| Shelhamer et al. Dynamic Scale Inference by Entropy Minimization | 1908.03182 (2019) | 推理时最小化熵来选尺度（VLM 之前的先例） | 按图连续 | 否 | S |

### 4.4 主动感知 / "thinking with images"

**补搜已核实工具清单（读了代码 / README / 正文）**：
- DeepEyes：只有 `image_zoom_in_tool(bbox_2d)` 和 `image_rotate_tool(angle)`。
- Pixel Reasoner：CropImage、SelectFrames。
- Mini-o3：单一的定位/裁剪动作，可以回到原图，但没有缩小。
- Chain-of-Focus：只有放大。
- Visual Sketchpad：检测、分割、深度、滑窗、按框放大、叠加、绘图，没有缩小或模糊。
- Thyme：生成任意 Python 代码，训练数据里只有放大（2 倍）、裁剪、旋转、对比度，原则上可以缩小但没训练过。
- ZoomEye：树搜索中隐式回到更大的视野（论文称"节点回溯"），没有显式缩小动作。
- **VACoT（精读全文后更正）**：resize 是 `resize(image, width, height, interpolation)`，**目标尺寸自由指定、连续**，例子有 80×80、100×80、120×70 后接 kernel 19 的高斯去噪。HC-Bench 上各工具使用率：resize 67.8%、edge 22.8%、denoise 14.7%、crop 12.3%（resize 的放大和缩小没有分开统计）。没有人类数据、没有机制分析、没有准确率-尺度曲线。

所以，除了 VACoT（RL 学习缩小）和 DDP（固定阶段降采样），**没有其他带显式缩小动作的 MLLM 智能体**。以下全部只会放大：ZoomEye (2411.16044)、ViCrop (2502.17422, ICLR'25)、V*/SEAL (2312.14135)、DeepEyes (2505.14362)、Chain-of-Focus (2505.15436)、Mini-o3 (2509.07969)、Pixel Reasoner (2505.15966)、Thyme (2508.11630，生成任意代码，可能间接缩小)、Visual Sketchpad、Foveated Reasoning (2604.21079, ECCV'26)、GazeVLM (2605.07817)、Visual Parallel Search (2609.37002)、AdaLoop (2610.21323)。ZoomEye 的约 130 篇被引文献中也没看到缩小操作（只看了标题）。

相关的诊断和理论工作：
- Starve to Perceive (2605.18603)：限制每次观察的 token 预算，让模型无法依赖粗略全局视图。方向与我们相反。
- Shi et al. Why VLMs Miss Small Objects, and When Zooming In Is Safe (2610.09313)：证明"只要没有视图比整图更粗"，切片就不会降低召回率。也就是说，对小物体来说缩小是不安全的方向。
- Wang et al. The Illusion of Visual Tool-Use (2608.06270, EMNLP'26 Findings)：发现模型会调用工具却不看工具返回的结果。
- VisualToolBench (2510.12712, ICLR'26)、ActiView (2410.04659)：工具感知 benchmark。

### 4.5 频率感知方法

HAFI-VLM (2608.02124)、LFM (CVPR'26)、MFCD (EMNLP'25)、FMVR (2603.11220)、WaveCLIP (2509.21153)、Spectral Dictionary vLLMs (2506.18943, S)、Revisiting Visual Corruptions in LVLMs: Shape-Texture (CVPR'26, S)、Wavelet-based MI of ViTs (CVPRW'25, S)。都没有在隐藏内容上测试过。

### 4.6 缩小 / 模糊对细节任务的代价（已测数字）

| 来源 | 设置 | 结果 |
|---|---|---|
| VisionThink [F] | Qwen2.5-VL-7B，边长减半（token 降到 1/4） | ChartQA 79.8→62.9，OCRBench 81.5→68.8，DocVQA 95.1→94.3，MMVet 61.6→54.5，MathVista 68.2→62.2，平均保留 92.1% |
| CARES [F] | 固定分辨率 | 96 (1024) → 93.4 (768) → 89.0 (384)；某道 DocVQA 题在 384px 时 ANLS 为 0 |
| Squint OPSD [F] | 推理时加 1/8 视图 | AI2D 86.7→52.4，OCRBench 879→834 |
| SMSP [F] | 保留原图 | MMStar −3；只用降质视图时崩溃（25.5 / 5.0 / 44.0） |
| VACoT [F] | 学习何时使用工具 | 细节任务**反而提升** |

**结论**：还没有人系统扫描"缩小倍数 × 细节任务准确率"并画出权衡曲线。

---

## 5. 刺激生成

### 5.1 扩散错觉 / 隐藏图像生成

| 方法 | ID / 会议 | 生成什么 / 控制旋钮 | 代码 / 许可证 | 可用于本项目？ | 核实 |
|---|---|---|---|---|---|
| **QR Code Monster ControlNet** | [HF](https://huggingface.co/monster-labs/control_v1p_sd15_qrcode_monster) | 灰度控制图隐藏在场景里；**`controlnet_conditioning_scale`**；v2 用 #808080 灰色背景 | openrail++ | **主力生成器** | S |
| IllusionDiffusion | [Space](https://huggingface.co/spaces/AP123/IllusionDiffusion) | 上面这个模型的在线版，默认 0.8，范围 0–5 | — | 参考 app.py | F |
| Zhang, Rao, Agrawala. ControlNet | 2302.05543, ICCV'23 | 定义了条件强度 | — | 基础 | S |
| Geng, Park, Owens. Visual Anagrams | 2311.17919, CVPR'24 | 多视角错觉；视角种类是离散的 | [MIT](https://github.com/dangeng/visual_anagrams)；需要 DeepFloyd | 部分可用（patch_permute 保留局部纹理、改变全局） | F |
| Geng, Park, Owens. Factorized Diffusion | 2404.11615, ECCV'24 | 混合图像；**低通 σ 是连续的频率旋钮** | 同上 | **可用** | F |
| **Gao, Yang, Liu. PTDiffusion** | 2503.06186, CVPR'25 | 通过相位谱转移隐藏参考图；用转移步数控制可辨识度 | [MIT](https://github.com/XiangGao1102/PTDiffusion)，SD1.5 | **可作为第二种生成器**，检验结论是否跨生成器成立 | F |
| Zeng et al. NeuralRemaster / Phase-Preserving Diffusion | 2512.05106 | 保留输入的傅里叶相位、随机化幅度；用频率截止的 "FSS noise" 连续控制结构保留程度 | 有项目页代码 | **也许可用作分级强度的生成器**（相位承载全局结构） | A |
| Burgert et al. Diffusion Illusions | 2312.03817, SIGGRAPH'24 | 物理排列错觉，基于分数蒸馏 | — | 太慢 | A |
| Xu et al. Anagram-MTL | 2412.02693, WACV'25 | — | [代码](https://github.com/Pixtella/Anagram-MTL) | 弱 | A |
| Gao & Jia. S2CO-Anagram | 2606.16241 | 快速 anagram | 待发布 | 弱 | A |
| Chen, Geng, Owens. Images that Sound | 2405.12221, NeurIPS'24 | 同时是图像和声音的频谱图 | — | 不相关 | S |
| Chang et al. LookingGlass | 2504.08902, CVPR'25 | 变形画 | — | 不可用 | S |
| Illusion3D / JanusMesh / Mirror Illusion Art | 2412.09625 / 2606.20563 / 2607.02015 | 3D / 镜像错觉 | — | 不可用 | S |
| Stroke of Surprise | 2602.12280, SIGGRAPH'26 | 渐进式矢量草图错觉 | — | 也许（笔画数是有序旋钮） | S |
| Baluja et al. Making Images from Images | 2411.15925 | 用原图碎片拼出目标图 | — | 弱 | S |
| PhotoQuilt / Generative Photomosaic | 2606.30968 / 2604.06989 | 照片马赛克；**瓦片大小是"局部 vs 全局"的连续旋钮** | [PhotoQuilt](https://github.com/KooroshRH/PhotoQuilt) | 也许 | S |
| Shirakawa & Uchida. Ambigram diffusion / AmbiGen | 2306.12049 / 2312.02967 | 双向字 | — | 不可用 | S |
| Hu et al. Semantically ambiguous images | 2603.24730 | CLIP 插值权重 + 引导强度 | — | **方法先例** | A |
| FreSca | 2504.02154 | 按频带缩放引导项 | [代码](https://github.com/WikiChao/FreSca) | 也许：叠加在 ControlNet 上分离低频和高频 | S |
| Text2QR / DiffQRCoder / ArtCoder | 2403.06452 / 2409.06355 / 2011.07815 | 艺术二维码 | — | 弱 | S |
| 扩散伪装生成：LAKE-RED (2404.00292)、Camouflage Anything (CVPR'25) 等 | — | 物体伪装进背景 | — | 弱（是局部隐藏，不是低频全局隐藏） | S |

### 5.2 经典计算错觉

| 方法 | 出处 | 旋钮 | 可用？ | 核实 |
|---|---|---|---|---|
| Oliva, Torralba, Schyns. Hybrid Images | SIGGRAPH'06 | 两个截止频率 | **可用**，在 CPU 上直接解析生成 | M |
| Chu et al. Camouflage Images | SIGGRAPH'10 | 检测难度 | 也许（没有代码） | S |
| **Mitra et al. Emerging Images** | SIGGRAPH Asia'09 | 只有整体才能看出，局部 patch 没有意义 | **概念上完全符合** | S |
| Tong et al. Hidden Images | **NPAR'11**（不是 SIGGRAPH Asia） | — | 弱 | S |
| Recognition-Difficulty-Aware Hidden Images | CGF'15 | **难度旋钮** | 也许 | S |
| Xu, Zhang, Wong. Structure-based ASCII Art | SIGGRAPH'10 | 字符大小 | 也许（类似 Navon） | S |
| Reining et al. MooneyMaker | 2601.14077 | 双色 Mooney 图，多种方法 | **可用**；PyPI `mooney-maker` | A |
| Harmon & Julesz 1973（方块化的林肯肖像） | Science | 方块大小 | 经典演示 | M |

### 5.3 参数化刺激工具箱

| 工具 | 出处 | 内容 / 旋钮 | 链接 | 核实 |
|---|---|---|---|---|
| Pyllusion | Perception'21 | 经典几何错觉；`illusion_strength` | [代码](https://github.com/RealityBending/Pyllusion) | S |
| stimupy | JOSS'23 | 光栅、Gabor、亮度错觉、带限噪声；以视角度和频率为参数 | [代码](https://github.com/computational-psychology/stimupy) | S |
| MindSet: Vision | 2404.05290 | 30 个心理学发现，可配置生成 | [代码](https://github.com/mindset-vision/mindset-vision) | A |
| ELVIS / Gestalt Vision | PMLR v284 | 格式塔程序化生成 | [MIT](https://github.com/ml-research/ELVIS) | F |
| Linsley et al. Pathfinder | 1805.08315, NeurIPS'18 | 路径长度、干扰项 | LRA | S |
| Field, Hayes, Hess 1993 | Vis Res | Gabor 路径的曲率 | — | M |
| Doshi et al. Feedforward contour integration | PLOS CB'25 | 曲率 | [代码](https://github.com/feziodoshi/dnn_contour_integration) | S |
| Zhang et al. Closure in DCNNs | 2411.00627 | 闭合 | [代码](https://github.com/zhangyy708/closure-in-CNNs) | S |
| Navon 刺激 | — | 局部元素大小和密度 | 自己写即可 | — |

### 5.4 已有工作中使用过的 ControlNet 强度

| 工作 | 强度 | 人类数据 |
|---|---|---|
| IllusionBench | 0.75–1.60，13 档 | 只用于验证 |
| HC-Bench | 1.2–1.4（低于 1.2 人看不出，高于 1.4 出现伪影） | 无 |
| Hate in Plain Sight | 0.9 / 1.1；0.8–1.0 时低可见度的图最多 | 3 位专家，可见度三档 |
| SquintCtrl | 0.5 / 0.7 / 0.9 / 1.2 等 5 档；可恢复边界在 0.5–0.9 | 无 |
| FreqBlind | 1.0 / 1.5 / 2.0（另有 1.2–1.4） | 无 |

**已知混淆**：条件强度变大时，高频纹理和伪影也会跟着变。现有工作都没有把两者分开（SquintCtrl 的频谱审计最接近）。建议我们把隐藏信号的低通信噪比作为物理横轴来报告。

---

## 6. 人类视觉与心理物理

### 6.1 整体优先、粗到细、主旨感知

| 文献 | 要点 | 用途 | 核实 |
|---|---|---|---|
| Navon 1977, *Cogn Psychol* 9:353 | 全局字母处理得更快，并会干扰局部字母 | 核心动机 | M |
| Kinchla & Wolfe 1979, *P&P* 25:225 | 视角很大时，全局优先会反转 | 支持把观看尺度当作关键变量 | M |
| Lamb & Robertson 1990, *P&P* 47:489 | 全局 / 局部效应依赖视角大小 | 同上 | M |
| Kimchi 1992, *Psychol Bull* 112:24 | 综述 | — | M |
| Hughes, Nozawa, Kitterle 1996, *JOCN* 8:197 | 全局优先与低空间频率有关 | 动机 | M |
| Schyns & Oliva 1994, *Psychol Sci* 5:195 | 混合场景在约 30ms 时按低频识别，约 150ms 时按高频识别 | 人类粗到细的基线，混合图范式的起源 | M |
| Oliva & Schyns 1997, *Cogn Psychol* 34:72 | 用哪个尺度取决于任务 | 人和 VLM 的任务要一致 | S |
| Schyns & Oliva 1999, *Cognition* 69:243 (Dr. Angry and Mr. Smile) | 混合人脸 | — | M |
| Morrison & Schyns 2001, *PB&R* 8:454 | 空间尺度的灵活使用 | — | M |
| Oliva, Torralba, Schyns 2006 Hybrid images | 看到哪种解读随观看距离切换 | 刺激构造 | M |
| Sowden & Schyns 2006, *TiCS* 10:538 | 频率通道的灵活选择 | — | M |
| Bar 2003, *JOCN*；Bar et al. 2006, *PNAS* 103:449 | 低频信息快速投射到眶额皮层，进行自上而下的促进 | 大脑先用粗结构，而 VLM 没有这样做 | S |
| Hegdé 2008, *Prog Neurobiol* 84:405 | 粗到细加工的综述 | — | M |
| Peyrin et al. 2010；Musel et al. 2014；Kauffmann et al. 2014 | 场景的粗到细分类 | — | M |
| Campbell & Robson 1968, *J Physiol* | 对比敏感函数 | cycles-per-degree 轴的理论基础 | M |
| Harmon & Julesz 1973, *Science* 180:1194 | 方块化遮住人脸，模糊后反而能看出 | "内容由低频承载"的经典演示 | M |
| **Solomon & Pelli 1994, *Nature* 369(6479):395, doi:10.1038/369395a0；Majaj et al. 2002, *Vis Res* 42(9):1165, doi:10.1016/S0042-6989(02)00045-7** | 字母识别依赖单一的、约 1–2 倍频程宽的通道，中心在约 3 cycles/letter 附近（Majaj 摘要给出 1.6±0.7 倍频程；中心频率随笔画频率变化，因此会随字号和字体移动） | **能预测人识别隐藏文字的阈值（以 cycles/letter 为单位）**；注意中心频率不是固定值 | A（已核实） |
| **Loftus & Harley 2005, *PB&R* 12:43** | 把观看距离形式化为低通滤波 | **把我们的"缩小"轴换算成 cycles/image** | M |
| Goffaux & Rossion 2006, *JEP:HPP* 32:1023 | 整体人脸加工由低频承载 | — | M |
| Laeng et al. 2010, *Emotion* 10 | 混合人脸中低频的"隐藏"表情仍会影响判断 | 人类版的隐藏低频内容 | M |
| Oliva 2005；Oliva & Torralba 2001, *IJCV*；Greene & Oliva 2009a/b | 场景主旨、空间包络 | — | M |
| Fei-Fei et al. 2007, *JoV* 7(1):10 | 一瞥（27–500ms）就能看出很多 | 支持设置短时呈现条件 | M |
| **Torralba 2009, *Vis Neurosci* 26:123** | 人在约 32×32 像素时就能识别场景 | 与 SemVink 的 32–128px 对应 | M |
| Ullman et al. 2016, *PNAS* 113:2744 | 人在"最小图像"处识别能力骤降，DNN 没有这个现象 | 人类心理测量曲线陡变、模型没有对应变化的先例 | M |

### 6.2 格式塔与轮廓整合

Wagemans et al. 2012 a/b, *Psychol Bull* 138:1172 / 1218（综述）[S]；Wertheimer 1923；Kanizsa 1976 / 1979；Field, Hayes, Hess 1993（关联场，有心理测量函数）；Hess, Hayes, Field 2003；Kovács & Julesz 1993（闭合降低检测阈值）；Elder & Zucker 1993；Elder & Goldberg 2002；Pomerantz et al. 1977（构型优势效应）；Mooney 1957；Biederman 1987。以上都是 [M]。

### 6.3 心理物理方法

| 文献 | 用途 | 核实 |
|---|---|---|
| Wichmann & Hill 2001a/b, *P&P* 63:1293 / 1314 | 心理测量函数拟合、lapse 率、bootstrap 置信区间 | M |
| **Schütt et al. 2016, *Vis Res* 122:105 (psignifit 4)** | **我们的拟合工具**（有 Python 版，用 beta-binomial 处理过度离散） | M |
| Kingdom & Prins 2016（教材）；Prins & Kingdom 2018 (Palamedes) | — | M |
| Watson & Pelli 1983 (QUEST)；Levitt 1971；Kontsevich & Tyler 1999 (Psi) | 自适应方法 | M |
| Green & Swets 1966；Macmillan & Creelman 2005 | 信号检测论，计算 d′ 和判断标准 | M |
| LLMs as Signal Detectors | 2603.14893 | S |
| de Leeuw 2015 / 2023 (jsPsych) | 在线实验 | M |
| Peirce et al. 2019 (PsychoPy) | — | M |
| Palan & Schitter 2018；Peer et al. 2017 / 2022 (Prolific) | 被试平台的数据质量 | M |
| Germine et al. 2012 | 网上实验和实验室结果可比 | M |
| Bridges et al. 2020；Anwyl-Irvine et al. 2021 | 在线呈现时间的精度 | M |
| **Li, Joo, Yeatman, Reinecke 2020, *Sci Rep* 10:904 (virtual chinrest)** | **在线校准视角度**，让尺度轴以 cycles/degree 为单位 | M |
| Thorpe et al. 1996, *Nature* 381:520 | 快速分类 | S |
| Potter 1976；Potter et al. 2014 | RSVP | M |
| Serre, Oliva, Poggio 2007, *PNAS* | 后向掩蔽下的人机对比 | M |
| Enns & Di Lollo 2000 | 视觉掩蔽 | M |

### 6.4 人与 DNN / VLM 的心理物理对比

| 文献 | 要点 | 核实 |
|---|---|---|
| Geirhos et al. 2017 (1706.06969) | 信号减弱时人和 DNN 的准确率 vs 强度曲线 | S |
| Geirhos et al. 2018 (1808.08750, NeurIPS) | 人和 DNN 的泛化 | S |
| Geirhos, Meding, Wichmann 2020 (2006.16736) | 误差一致性 | M |
| Geirhos et al. 2021 (2106.07411) model-vs-human | 工具箱 | S |
| Geirhos et al. 2020 Shortcut learning | — | M |
| Rajalingham et al. 2018, *J Neurosci* | 灵长类与 DNN 的逐图一致性 | S |
| **Funke et al. 2021, *JoV* 21(3):16 Five points to check** | **方法检查清单** | M |
| **Firestone 2020, *PNAS* 117:26562 Performance vs competence** | **公平对比：前端和反应选项要匹配** | M |
| Bowers et al. 2023, *BBS* | 对 DNN 作为人类视觉模型的批评 | S |
| Wichmann & Geirhos 2023, *Annu Rev Vis Sci* | 综述 | S |
| Schrimpf et al. Brain-Score | — | M |
| Muttenthaler et al. 2023 (2211.01201)；Sucholutsky et al. 2023 (2310.13018) | 表征对齐 | S / M |
| Volokitin et al. 2017；Lonnqvist et al. 2020 | 拥挤效应 | M |
| **Subramanian et al. 2023 (2309.13190)** | 人和网络的频率通道阈值 | S |
| Jang & Tong 2024, *Nat Commun*；Jang et al. 2021, *PLoS Biol* | 训练时加入模糊 / 噪声让 DNN 更像人 | S |
| Dodge & Karam 2017 (1705.02498) | 人对模糊鲁棒得多 | S |
| Blurry objects at the threshold of visibility | *JoV* 2023 | S |
| Continuous corruption robustness relative to humans | 2402.19401, WACV'25 | S |
| **Klein, Brendel, Wichmann 2026, *JoV* 26(2):9** | 掩蔽呈现 8.3–267ms；误差一致性不超过 0.4 | F |
| **Kato & He 2026, *iScience*** | 只有全局形状能判断时，所有模型都远不如人 | F |
| Subramanian et al. 2025, *JoV* 25(1):4 | 速度和准确率的权衡 | S |
| Ollikka et al. 2024 (2402.03973, TMLR) | 不寻常姿态 | S |
| Schulze Buschoff et al. 2025, *Nat Mach Intell* 7:96 (2311.16093) | 多模态 LLM 的视觉认知 | S |
| Schulze Buschoff et al. 2025 (2502.15678, ICML) | 微调改善域内对齐，但不能泛化 | F |
| Zhang, de Winter et al. 2026, *CBB* | 视觉搜索：1,250 名人类被试，扫描集合大小，ρ=0.82；MLLM 有极端的有 / 无偏差 | F |
| Hernández-Cámara et al. 2025 (2508.10367) | MLLM 的对比敏感函数，结果对 prompt 很敏感 | F |
| Chen et al. 2025 (2507.00490) JND for LMMs | — | F |
| 2505.18969（标题与"Machine Psychophysics"不符，实际是 "Increasing Computation Resolves Conflicts in VLMs"） | Stroop / Flanker 任务 | F |

### 6.5 人在 AI 生成错觉 / 隐藏图像上的表现

- SMSP、DecoyBench、IllusionBench、Hate in Plain Sight、SemVink：见第 1 节。
- **Boger & Firestone 2025. Visual anagrams reveal high-level effects with 'identical' stimuli. *Current Biology* 35, doi:10.1016/j.cub.2025.08.036** [F]：用扩散生成的 visual anagrams（同一张图旋转后变成大物体或小物体），人在熟悉大小的 Stroop 任务和偏好显示大小上都出现效应，视觉搜索上则没有（BF10=0.176），说明原来的搜索效应可能由低中层特征驱动。说明人能轻松识别扩散生成的多视角错觉，但这不是可见度的心理测量研究，也没有和 AI 比较。OSF: osf.io/trsqj。
- **人对 ControlNet 隐藏图的心理物理**：没找到专门的研究。Hate in Plain Sight 的标注者第一次看时漏掉了 58.9% 的仇恨文字错觉，需要模糊或缩小才能看出。**人的"可见度-强度"曲线目前没人做过。**
- **人对混合图像随距离 / 模糊变化（2015–2026）**：没找到新的人类心理物理研究。
- Panda-illusion threshold vs visual acuity (Sci Rep 2020) [S]：人类隐藏图阈值的一个先例。
- Borji 2022：没有新的人类数据，也没有曲线。[F]

**结论（第 4 路）**：没有找到同时拟合人和 VLM 心理测量函数、在同一组隐藏内容刺激、沿连续轴比较的工作。

### 6.6 从文献整理出的人类实验最小方案

- **两条轴**
  - 强度：ControlNet 条件强度 6–7 档，约 0.6–1.6。人的可见度转变点在 0.8–1.2 附近，依据 Hate in Plain Sight 和 SemVink。
  - 尺度：高斯模糊或降采样，6–7 档，按对数间隔，单位是 cycles/image；文字刺激改用 cycles/letter（Majaj 2002）。
  - 用 virtual chinrest 固定屏幕上的视角度。
- **任务**：m 选 1 的强迫选择（4AFC 或 8AFC），人和 VLM 用完全相同的选项（Funke 2021，Firestone 2020）。如果用"有 / 无"判断，就要报告 d′ 和判断标准。
- **刺激呈现**：用恒定刺激法，不用阶梯法，这样 VLM 能用同一组图，也能计算误差一致性。设两种条件：
  - 200ms 加 1/f 噪声掩蔽，参考 Geirhos 2018 和 Klein 2026。这样被试没法眯眼或后退。
  - 自由观看或 1 秒，以便与 SMSP 比较。
- **规模**：2 条轴 × 7 档 × 每档 20–30 次，约 300–400 次，30 分钟左右。各档要覆盖约 10–90% 的正确率。12–20 名被试，在 Prolific 上用 jsPsych 7，加注意力检查。
- **拟合**：psignifit 4，用 Weibull 或 logistic，猜测率固定为 1/m，lapse 率自由，beta-binomial。每个 VLM 也当作一名"被试"，用同样方式拟合。
- **比较指标**：阈值及其可信区间、斜率、人与 VLM 的阈值比、匹配档位上的误差一致性。

---

## 6b. 2026-10-25 补充：最近 6 周 arXiv 扫描与可行性核实

**撞车检查（2026-09-15 至 10-25，约 22 组按日期排序的 arXiv API 检索）**：没有新论文在隐藏 / 全局内容刺激上做人与 VLM 的联合心理测量曲线，没有用 Navon 或混合图测 VLM，也没有在 SD/ControlNet 隐藏图上做逐层探针。新发现的中等相关论文（都是 [A]）：

| 论文 | ID / 日期 | 主要结论 | 与本项目的关系 |
|---|---|---|---|
| Encoded but Unused: Bounding the Sources of VLM Errors | 2610.29241, 10-21 | 在 LLaVA-1.6-7B 和 Qwen2.5-VL-7B 中逐层追踪视觉证据；估计 84%（LLaVA）和 70%（Qwen）的错误是"编码了但没用上" | RQ2 的"编码 vs 使用"框架，但用的是自然图像。与 2610.00024 不是同一篇 |
| Cross-Modal Attention Acts as a Frequency Filter | 2609.20139, 09-17 | 问题条件下的跨模态注意力相当于对 patch 做频谱滤波；**问题措辞会改变滤波特性** | **混淆变量**：prompt 措辞必须固定，或作为一个因素来控制 |
| Seeing Depth but Choosing Cues in VLMs | 2610.17976, 10-13 | 深度线索冲突时，答案跟随误导性的 2D 线索，而正确的深度顺序仍能从视觉 token 中解出；对物体级表示做写回可以修复 | 线索冲突 + 探针 + 干预的模板 |
| 4MT-VLM: How Coarse Is a VLM's Cognitive Map? | 2609.39238, 09-30 | 程序化刺激，4AFC，与人类和临床常模对比（人在 135° 时 85%，VLM 低于随机），16 个模型 | 程序化刺激上做人机 4AFC 对比的先例（但测的是空间记忆，没有曲线） |
| DISTRACT | 2610.28419, 10-20 | 受控的严重程度轴 × 文本先验，在 VL 跟踪器上做逐层探针和 activation patching | "严重程度轴 + 探针 + patching"的方法先例 |
| The Alignment Illusion in MLLMs | 2609.30210 | CKA / SVCCA 层相似度检测不到被噪声替换的视觉 token | **如果用 CKA，要注意这个陷阱** |
| 其他低相关 | 2610.06324 Readout Blindness；2609.18860 Decodable but Misrouted；2610.25470；2610.09928（生成模型的 Thatcher 效应）；2609.31823 SynDORBench；2610.30824 LoopLook；2610.28000 | — | — |

**工程可行性（已核实）**

| 项目 | 结论 | 来源 |
|---|---|---|
| Qwen2-VL-2B token 数 | patch 14 × 合并 2 = **每个 token 28px**；448×448 → 256 token，224 → 64，112 → 16；最小 56×56 = 4 token；各边按 28 的倍数取整 | 模型卡、`preprocessor_config.json`、transformers `smart_resize` [F] |
| Prismatic 只换编码器的 VLM | `TRI-ML/prismatic-vlms` 可直接下载（MIT，不需申请）：in1k / dinov2 / clip / siglip -224px+7b，LLM 同为 Vicuna-1.5-7B；**bf16 约 14GB，仓库不支持 4-bit（issue #12 未解决）**；3B 只有 CLIP 一种编码器 | HF API、GitHub [F] |
| Fu et al. 代码 | 正是用上面 4 个 Prismatic 模型 + 独立编码器（DINOv2-reg、ViT-L/16、SigLIP、CLIP）；环境固定为 torch 2.4.1 / transformers 4.38.1 | GitHub [F] |
| 8GB 上的小模型 | **没有** 1–3B 规模、只换编码器的现成模型（TinyLLaVA 都是 SigLIP；LLaVA-MORE 的编码器变体只有 8–9B）。可用的单编码器小模型：LLaVA-OneVision-0.5B、InternVL3-1B/2B、Eagle2-1B/2B（cc-by-nc）、Cambrian-phi3-3B | HF API [F] |
| psignifit | PyPI `psignifit` 4.3（2025-01），Python ≥3.10，GPL-3.0，仓库仍在维护；支持 `experiment_type='4AFC'` 和 `sigmoid='weibull'` | PyPI、GitHub [F] |
| SD1.5 + QR Monster 速度 | 纯 SD1.5 在 3070 上 13.78 it/s（ComfyUI 实测）；加 ControlNet **估计** 7–10 it/s，即 20 步约 2–3 秒 / 张。4,300 张约 2.5–5 小时（估计，Windows + diffusers 可能更慢） | sd-speed-list [F]；ControlNet 开销 [S] |

---

## 6c. 2026-10-25 补充：借鉴设计的先例核查

| 设计 | 关键先例 | 结论 | 核实 |
|---|---|---|---|
| **"眼睛 vs 嘴巴"迁移探针**（干净刺激训练，隐藏图测试） | **MindSet: Vision (2404.05290)**：在冻结网络每一层上训练线性解码器，用非错觉刺激训练、在 Müller-Lyer / Ponzo / Ebbinghaus 等上测试，"大多数解码器无法泛化"，误差常常很大（有的低于 −100%）；DeiT3/ViT 只在某些中间层像人，最后一层崩溃。作者警告：只报最好的一层"同样没有信息量"，把刺激当被试做 t 检验会虚高；其"Embedded Shapes"子集（在普通形状上训练、在伪装形状上测试）是最接近我们的类比。Pang et al. 2021 (2102.01955)：在真实方块上训练、在 Kanizsa 上测试，只有带反馈的模型迁移成功。Baker 2018：CNN 的分类器依赖局部诱导物，不依赖错觉边缘 | **迁移失败是默认结果**。必须加正对照（缩小后的隐藏图）和同分布探针上限。"同一条分级轴上同时拟合探针阈值和文字回答阈值"仍未找到先例。相关：Fu et al. 是同一组题目上的探针 vs 文字（非分级）；Ferdous 2607.22034 在 3 个严重程度上比较内部置信度和口头置信度（AUROC 0.92–0.99 vs 0.5） | F / A |
| **网红错觉图的记忆对照** | **VI-Probe (2601.22150)**：15 个 VLM、27 种经典错觉、10 级扰动 + 去掉诱导物的对照；错觉乘数 R = 错觉上的下降 / 对照上的下降；GPT-5 R=1.97（错觉 91.7→4.5%，对照 96.6→52.2%），Claude 4.x R≈1.01；提示 GPT-5 忽略先验知识后，扰动准确率从 2% 升到 66%。VLMs are Biased (2505.23941)：熟悉对象的反事实修改，计数只有 17%。**Park et al. (2511.03774, ICLR'26)**：用 Flux ControlNet 重新生成基准图来检测污染，有代码；预训练阶段的泄漏信号很弱（−1.8 点），需要足够多的题目。OpenLVLM-MIA (2510.16295)：成员推断攻击在均衡数据上接近随机 | 经典错觉上的记忆覆盖是真实存在的；ControlNet 网红图**还没人测过**。做法：原图 / 同控制图换种子 / 换控制图 / 强度扫描四个条件，算 R；不要用成员推断 | F / A |
| **跨模型感知因子** | Burnell 2306.10062（29 个 LLM，3 个因子）；Ilić 2310.11616（591 个 LLM，有一般因子）；Haznitrama 2609.36515、Zhu 2608.29420（一般因子与发布时间相关，R²=0.5）；M3IRT 2603.02663（24 个 VLM）；Perlitz 2407.13696（**至少需要 10 个随机抽样的模型**，少于 5 个不可用）；人类的错觉一般因子有争议（Herzog 实验室 vs Makowski 2023） | **6–8 个 VLM 做不了因子分析**（最少的先例约 24 个）。改为带 bootstrap 置信区间的 Spearman 相关，控制通用能力分；用 20–40 个开源编码器扩大样本量 | A / S |
| **Navon 用在 VLM 上** | 两轮共约 15 次检索，**没找到用 Navon / 层级字母测 VLM、CLIP 或 ViT 的工作**。CNN 先例：**Jacob et al. 2021 实验 12**，49 个层级刺激（7 种全局形状 × 7 种局部形状），指数 (d_global − d_local)/(d_global + d_local)：随机初始化的 VGG-16 有明显全局优势，ImageNet 训练后早期层略有全局优势、后期层翻转成局部优势；AlexNet、GoogLeNet、ResNet-50/152 都没有全局优势（数值只在图中）。人类刺激参数：Rezvani 2307.04435（一致性和大小强烈影响全局优势，稀疏度影响弱）；CNN 的无监督学习：Nishitsunoi CogSci'24 [S] | "首次在 VLM 上做 Navon 测试，并有人类对照曲线"可以说，置信度中高。必须引用 Jacob 2021，并沿用他们的指数 | F |

---

## 7. 调研状态与遗留问题（截至 2026-10-25）

### 7.1 已完成的检索轮次

| 轮次 | 日期 | 内容 | 结果 |
|---|---|---|---|
| 第一轮（5 路并行） | 10-21 | 现象与 benchmark、机制、归因、修复方法、刺激生成、人类心理物理 | 约 250 篇，即第 1–6 节；每路都在中途用完搜索额度 |
| 第二轮（3 路补搜） | 10-21 | 未搜主题 + 新颖性复核；被引追溯；经典文献 Crossref 核实 | Squint 的探针、Drop-off to Recovery、FUGU 收窄了创新点 2；39 条经典引用书目无误 |
| 第三轮（3 路） | 10-25 | 最近 6 周 arXiv 撞车检查 + 工程可行性（6b 节）；6 篇竞争论文全文精读；借鉴设计的先例核查（6c 节） | 没有撞车；更正了 TET、VACoT、Squint 三处说法（见 3.2、4.1、4.4）；E3 的 VLM 部分需要 ≥16GB 显存 |

合计约 450 次网页检索，另加 Semantic Scholar、OpenAlex、arXiv、Crossref、HF API 调用。

### 7.2 仍未解决、需要人工处理的问题

| 问题 | 原因 | 建议 | 优先级 |
|---|---|---|---|
| 提交前再查一次撞车 | 这个方向最近一个月出了 Squint、FreqBlind 两篇 | 10-27 再跑一次 arXiv 按日期倒序检索 | 高 |
| IllusionBench、Fu et al. 的完整被引列表 | Semantic Scholar 没收录；Google Scholar 访问几次后就拦截 | 组员在浏览器里看 Google Scholar 的 "Cited by" | 中 |
| CamHarmTI、FreqBlind、Squint 的被引 | 太新，还没有被引记录 | 和上面的撞车检查一起做 | 中 |
| 另外两篇 OpenReview 论文：jTEGFDTi5G（几乎可以确定是 SemVink 的早期版本）、Zn18gRDxhF（色盲测试图） | 同 AmbiBench | 可以不看 | 低 |
| TET Fig.5、Jacob 2021 的具体数值 | 只在图里 | 引用时只说趋势，或者从图上估读并注明"估读" | 低 |
| Squint 强度档里的 0.6 | 正文只提到 0.5 / 0.7 / 0.9 / 1.2，0.6 是从坐标轴推断的 | 引用时写"5 档，0.5–1.2" | 低 |
| VACoT 放大和缩小的使用率 | 论文没有分开统计 | 只引用 resize 合计 67.8% | 低 |
| Makowski 2023（人类错觉一般因子）、Baker 2018 原文 | 页面要登录 / 证书错误 | 引用前手动核对，或者不引用 | 低 |
| ICMR'26 色觉论文 | 付费墙 | 可以不看 | 低 |

### 7.4 已确认的空白

下面都是"在本次检索范围内没找到"，不等于确定不存在。

| 空白 | 检索量 | 置信度 |
|---|---|---|
| 在同一组隐藏内容 / 全局形状刺激上，联合拟合人和 VLM 的心理测量曲线 | 三轮 + 最近 6 周扫描 | 中高 |
| 在同一条分级轴上，同时拟合探针阈值和文字回答阈值 | 第三轮专门检索 | 中高 |
| 在原始 VLM 上、用隐藏内容刺激，做编码器→投影层→LLM 全链路探针加因果 patching | 三轮（Squint 只做到 merger，方法本身已有人在分割、图表任务上做过） | 中高 |
| 用 Navon 层级字母测 VLM / CLIP / ViT | 两轮约 15 次检索；CNN 上的先例是 Jacob 2021 | 中高 |
| 人对 ControlNet 隐藏图的"可见度-强度"曲线 | 两轮 | 中高 |
| 在连续截止频率 / 观看尺度轴上研究 VLM 读混合图的哪一层 | 多次检索。**AmbiBench 已证实 VLM 偏读高频层**（近看 80.8% vs 远看 17.4%），但只在固定尺寸上测；DecoyBench 是文字版，只测了 2 个分辨率。所以"VLM 偏读高频层"不新，"翻转点在哪个尺度、和人的翻转点比较"仍是空白 | 中 |
| ControlNet 网红错觉图的记忆效应 | 第三轮 | 中 |
| VLM 上的 Thatcher 错觉 / 人脸倒置 | 4–5 次（只找到 CNN 的研究） | 中 |
| RoPE vs 绝对位置编码对全局形状的影响 | 4–5 次 | 中 |

### 7.5 经典文献核实

第 6 节和第 2.1 节的 39 条经典引用已全部用 Crossref 核对，作者、卷期、页码、DOI 都没有错。补全的信息：
- Kinchla & Wolfe 1979 为 25(3)；Lamb & Robertson 1990 为 47(5)
- Campbell & Robson 1968 为 197(3)，doi:10.1113/jphysiol.1968.sp008574
- Goffaux & Rossion 2006 为 1023–1039
- Germine 2012 为 19(5)，doi:10.3758/s13423-012-0296-9
- Kim et al. 2021 为 4(3)，doi:10.1007/s42113-021-00100-7
- Kato & He 2026 为 iScience 29(10):117370
- Li et al. 2020 virtual chinrest 为 doi:10.1038/s41598-019-57204-1
- Funke et al. 2021 为 doi:10.1167/jov.21.3.16
- Mooney 1957 全题为 "Age in the development of closure ability in children"
- Hybrid images 的 SIGGRAPH 会议版另有 DOI 10.1145/1179352.1141919

有两条结论的说法已经改准：Majaj 的字母识别通道宽 1–2 倍频程（不是 1 倍频程）；Jacob 2021 是训练后在后几层翻转成局部优势。表中仍标 [M] 的条目，书目信息已核实，但除 Solomon & Pelli、Majaj、Jacob 外，具体结论数字仍来自记忆。

### 7.6 撤稿、改名与容易混淆的条目

- **撤稿**：2509.06996 Visible Yet Unreadable 已撤稿，不要引用；2509.15695 有撤稿请求。
- **数字前后不一致**：DDP 的 V* 结果，正文写 65.8，表格写 89.3。
- **改名**：2507.16863 TET 在 v2 改名为 "Position: Reasoning After Perception Means Reasoning Without Vision"，v1 叫 "Pixels, Patterns, but No Poetry"；2403.09193 Gavrikov et al. 的 arXiv 标题是 "Are VLMs Texture or Shape Biased…"，ICLR'25 正式标题是 "Can We Talk Models Into Seeing the World Differently?"。
- **标题与内容不符**：2505.18969 的 arXiv 页面实际是 "Increasing Computation Resolves Conflicts in VLMs"，不是 "Machine Psychophysics"。
- **同名论文**：叫 "IllusionBench" 的有两篇，Hemmat (2411.06287, NeurIPS'24) 是 ControlNet 隐藏形状，Zhang (2501.00848, ICME'25) 是经典错觉；Hemmat 仓库徽章上的 2401.15947 是错的。"Hidden in Plain Sight" 也有两篇，Hemmat (IllusionBench) 和 Fu et al. (2506.08008)。数据集名 IlluChar 在 SMSP 和 Illusory VQA 里都出现过。叫 "AmbiBench" 的也有两个：我们要找的是 Ma et al. 的歧义图 benchmark（OpenReview R2dCGaqzYW）；arXiv 2602.11750 是 Sun et al. 的手机 GUI 智能体 benchmark（指令模糊），和本项目无关。
- **会议更正**：Tong et al. Hidden Images 是 NPAR'11，不是 SIGGRAPH Asia。
