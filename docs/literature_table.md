# 文献调研（表格）

## 研究现状总结

**1. VLM无法认出隐藏图像的现象已被多项工作证实。** 对于内容只由全局、低频结构承载的图像，例如 ControlNet 错觉图中隐藏的文字和形状、由场景元素排列成的图形、混合图像的远看层，人类识别准确率在 95% 以上，而 VLM 普遍接近随机水平：HC-Bench 上 12 个模型为 0–5%，Turing Eye Test 的 HiddenText 任务上 15 个模型几乎全为 0。已有工作利用这一缺陷把仇恨信息嵌入错觉图，绕过了 VLM 内容审核，因此它同时也是一个安全问题。

**2. 修复手段有效，但缺乏机理解释。** 对输入做降采样、低通滤波或多尺度视图拼接，可将准确率提升到 80%–100%（SemVink、SMSP）；VACoT 进一步用强化学习训练模型自主调用连续缩放工具。但降采样会损害细粒度任务（如 AI2D 从 86.7 降到 52.4），而基于熵的自适应尺度选择反而不如固定尺度（Squint）。现有工作证明了"有效"，却没有回答它为什么有效。

**3. 关于失败机制，现有结论相互矛盾。**
- **瓶颈位置**：分模块微调和编码器探针都将问题定位到视觉编码器（TET、CamHarmTI、Squint）；但在其他细粒度任务上，信息在编码器中是可解码的，丢失发生在 LLM 的读出阶段（Fu et al.、Arbitration Failure）。
- **起作用的因素**：TET 发现保持 token 数不变的模糊反而降低准确率，Squint 则发现同样条件下的低通滤波能提升准确率；Squint 作者也承认其设计未能将 token 数与频率内容解耦。
- **解释深度**："高频注意力偏置"（SMSP）、"偏读混合图的高频层"（AmbiBench）等解释仍停留在行为描述层面，缺少对模型内部表示的分析。

**4. 编码器层面与 VLM 层面的研究尚未打通。** 编码器研究表明，DINOv2、SigLIP2、EVA-CLIP 的整体形状（configural shape）加工能力最强（CSS，覆盖 86 个模型）。但编码器的这一能力能否预测相应 VLM 在隐藏内容上的表现，目前尚无检验。

**5. 人机对比的精度不足。** 现有人类数据或只覆盖 1–2 个观看条件（SMSP 的不限时与 1 秒呈现，DecoyBench 的两个分辨率），或仅用于验证数据集（IllusionBench），或每类仅测 10–30 张图（AmbiBench）。另一方面，模型侧的强度扫描最多只有 3–5 档，且均无配套人类数据（FreqBlind、Squint）。在 VLM 上拟合心理测量函数的工作虽已出现，但仅限于对比敏感度这类低层任务。因此，"VLM 的识别阈值比人高多少"这一问题目前无法回答。

**6. 本项目针对的空白：**
- 在同一组刺激、同一条连续强度轴和观看尺度轴上，联合拟合人与 VLM 的心理测量曲线，以"盲区倍数"（模型阈值 / 人类阈值）量化差距；
- 在未经微调的 VLM 中，从视觉编码器经投影层到 LLM 逐层拟合探针阈值，并用 activation patching 做因果验证；
- 以受控的 2×2 析因设计（token 数 × 频率内容）检验 TET 与 Squint 之间的矛盾；
- 跨编码器检验整体形状加工能力能否预测 VLM 的盲区大小；
- 首次在 VLM 上进行 Navon 层级字母测试，检验其全局优先效应（CNN 上的先例为 Jacob et al. 2021）。

---

以下表格按主题收录与项目最相关的约 50 篇论文。

## 1. 现象：VLM 看不出隐藏内容

| 论文 | 发表位置 | 研究问题 | 方法 | 主要结论 | 对我们的用处 |
|---|---|---|---|---|---|
| Hemmat et al. Hidden in Plain Sight: Evaluating Abstract Shape Recognition in VLMs（IllusionBench） | NeurIPS 2024 D&B | VLM 能否认出由场景元素排列成的抽象形状 | SD1.5 + QR Monster 生成，条件强度 0.75–1.60 共 13 档 | 人 95–97%，多数 VLM 10–30%；上下文学习无效；CLIP 全量微调约 73% | 生成器和强度范围可直接复用；人类数据只用于验证、作者说不宜和 VLM 比，正好是我们的切入点 |
| Li, Cai, Wang. SemVink（HC-Bench） | EMNLP 2025 | VLM 为什么看不出隐藏文字和物体，能否修复 | 112 张 ControlNet 图（强度 1.2–1.4），12 个 VLM；单图扫描缩小尺度；token 冗余分析 | 原图 0–5%，缩到 32–128px 后 91–100%；高分辨率下约 1000 个 token 几乎重复 | 第 1 周复现的基线；缩小修复是我们"观看尺度"轴的出发点；没有人类数据、没有测正常任务 |
| Tu et al. SMSP（IlluChar） | arXiv 2026 | 能否用免训练的多尺度预处理修复隐藏字符识别 | FFT 低通 + 缩小，生成 3 个固定视图与原图一起输入；CLIP-ViT 注意力分析；10 人人类实验 | Qwen3-VL-8B 13%→84%；提出"高频注意力偏置"；人不限时 99%，1 秒 60% | 多视图基线；人类只有 2 个条件，支持我们设限时条件、画完整曲线 |
| Qu et al. Hate in Plain Sight | ICCV 2025 | 仇恨信息藏进 ControlNet 错觉图能否躲过 VLM 审核 | 1,860 张错觉图，9 个 VLM、6 个审核模型；CLIP 最后一层 t-SNE 和冻结探针 | VLM ≤0.10；模糊 + 直方图均衡让 GPT-4o 0.03→0.70；冻结 CLIP 探针 0.62 | 安全动机；强度 0.8–1.0 时低可见度图最多，帮我们定强度范围；只分析了单层 |
| Peng et al. When MLLMs Miss What Humans Read（Squint Text） | arXiv 2026-10 | 真实审核场景中的"眯眼文字"为什么读不出 | SquintBench 1,076 张真实图 + SquintCtrl 合成集（5 档强度）；冻结 Qwen3.5-9B 编码器 5 个 block 的探针；自蒸馏 OPSD | 原图 26.5 ANLS，OPSD 88.6；"有没有字"可解出（AUC 0.96–0.98），"是哪个字"难（0.61–0.72）；token 数固定时低通仍有帮助；按熵选尺度反而更差 | 最接近的竞争者，必须引用；他们的探针在隐藏图上训练、只到编码器、只测 1 个模型，我们做迁移探针、延伸到 LLM、跨编码器 |
| Liu et al. ControlTrace（FreqBlind） | arXiv 2026-09 | VLM 对不同条件强度的隐藏内容表现如何，能否恢复 | 6,000 张图（轮廓、单词、非词）× 强度 1.0/1.5/2.0；训练 8.4M U-Net 恢复控制图 | Qwen2.5-VL 直接识别轮廓 1.1/5.5/12.3%；恢复后提升 26.9 点；提出"频率盲" | 强度扫描的近似先例；没有人类数据、没有内部分析 |
| Gao et al. Turing Eye Test / Position: Reasoning After Perception Means Reasoning Without Vision | arXiv 2025（v2 2026） | 文字推理能否弥补感知缺陷 | HiddenText 等 4 类任务（拼贴图，非扩散生成），15 个模型；分组件微调；缩小 vs 模糊对比；定性 Grad-CAM | 几乎全是 0；只训编码器 86.7%，只训 LLM 0%；直接缩小有帮助，token 数不变的模糊反而有害 | 证明瓶颈在编码器；它的缩小 vs 模糊结果与 Squint 矛盾，是我们 2×2 实验要回答的问题 |
| Li et al. When Harmful Content Gets Camouflaged（CamHarmTI） | CVPR 2026 Findings | 伪装有害文字能否骗过 VLM | 4,500 张伪装图，100 人人类实验；微调 + 探针 | 人 >95.75%，GPT-4o 2.10%；微调提升 55.9%，集中在编码器早期层 | 人机差距的数字依据；分析的是微调后模型，我们分析原始模型 |
| Rostamkhani et al. Illusory VQA | CVPRW 2025 | VLM 在 ControlNet 错觉数据集上的表现 | IllusionMNIST 等 4 个数据集，低通滤波 + 微调 | 低通让 GPT-4o 在 MNIST 上 37%→68% | 低通修复的又一证据；有人类基线但只有单一条件 |

## 2. 混合图、歧义图、全局形状

| 论文 | 发表位置 | 研究问题 | 方法 | 主要结论 | 对我们的用处 |
|---|---|---|---|---|---|
| What Do VLMs See? Benchmarking VLMs on Ambiguous Images（AmbiBench） | ICLR 2026 投稿（OpenReview R2dCGaqzYW） | VLM 能否像人一样处理歧义图 | 2,250 张图、9 类（含混合图、双稳图）、12 个 VLM；比较两种解读下的注意力头激活，找"感知切换头" | 混合图上模型 8–19%，人约 60%；**VLM 偏读混合图的高频层**（Gemini 近看 80.8% vs 远看 17.4%）；屏蔽切换头后准确率降到 0% | 最接近的人机对比工作；"偏读高频层"不能再当新发现；它尺寸固定、没有连续难度轴，我们找翻转点所在的尺度 |
| İncidelen et al. Sorry Robot, Happy Human（DecoyBench） | EMNLP 2026 Workshop | VLM 读叠加的两层文字时读哪层 | 300 张"轮廓字 + 阴影字"（文字版混合图），6 个闭源模型，人类验证 | 512px 时只读轮廓层，64px 时反转；人在 512px 时两层都能读 | 人和模型只测了 2 个分辨率，我们在连续尺度轴上测 |
| Borji. CNNs and Transformers Perceive Hybrid Images Similar to Humans | arXiv 2022 | 视觉模型看混合图是否像人 | 63,000 张水果混合图，测 CNN 和 ViT | 和人定性一致 | 没有 VLM 版本，我们补上 |
| Navon. Forest before Trees | Cognitive Psychology 1977 | 人先处理整体还是局部 | 大字母由小字母组成，测反应时 | 全局字母识别更快，并干扰局部字母 | Navon 刺激族（F3）的来源，题目里 forest 的出处 |
| Jacob et al. Qualitative Similarities and Differences in Visual Object Representations between Brains and Deep Networks | Nature Communications 2021 | DNN 是否具有人类视觉的多种效应 | 在 CNN 各层测 Thatcher、全局优势等效应；全局优势指数 | 随机初始化的 VGG-16 有全局优势，训练后后几层翻转成局部优势 | Navon 在 CNN 上的唯一先例，必须引用；沿用它的指数 |
| Athreya & Malladi. More Accurate, Less Human | IEEE VIS 2026 Workshop | 视觉模型的格式塔分组是否像人 | 45 个模型、4 个分组任务，对照已发表的人类数据 | 闭源模型准确率高，但和人一致性低 | "准确率不等于像人"的论据，支持心理物理式评测 |
| Zhou et al. TopoPerception | arXiv 2025 | VLM 能否感知只能从全局判断的拓扑性质 | 拓扑任务 benchmark | 所有 LVLM 都在随机水平，推理越强的模型越差 | 全局感知缺陷的旁证 |

## 3. 修复方法

| 论文 | 发表位置 | 研究问题 | 方法 | 主要结论 | 对我们的用处 |
|---|---|---|---|---|---|
| Xu et al. VACoT | CVPR 2026 Findings | 能否让模型学会何时调用图像增强工具 | 在 Qwen2.5-VL-3B 上 SFT + GRPO，工具包括裁剪、`resize(width, height)`（连续）、去噪、边缘 | HC-Bench 2.7→61.2；67.8% 的回答调用了 resize；细节任务不降反升 | 不能声称"首个自适应缩小"；它没有心理物理和机制分析，我们只做分析不提新方法 |
| Kimhi et al. CARES | ACL 2026 | 能否按图选最小够用的分辨率 | 350M 选择器预测 384–1024px | 算力最多省 80% | 按图选尺度的先例，但为了省算力、最低 384px、没测错觉 |
| Han et al. Less Detail, Better Answers（DDP） | CVPRW 2026 | 降质能否帮助 VLM 看错觉 | Gemini-3 智能体流程，各阶段固定降采样和模糊 | 错觉和格式塔类题目有提升 | 固定降质基线；数字前后不一致，引用要谨慎 |

## 4. 归因：信息丢在哪一层

| 论文 | 发表位置 | 研究问题 | 方法 | 主要结论 | 对我们的用处 |
|---|---|---|---|---|---|
| Rahmanzadehgervi et al. Vision Language Models are Blind | ACCV 2024 | VLM 能否完成简单几何任务 | 7 个任务（线是否相交、数圆等）；编码器线性探针 | 平均 58%；编码器探针能解出，是 LLM 没读出来 | "LLM 瓶颈派"的证据之一 |
| Fu, Bonnen, Guillory, Darrell. Hidden in Plain Sight: VLMs Overlook Their Visual Representations | COLM 2025 | VLM 是否用上了编码器里的视觉信息 | 4 个 Prismatic VLM（同 LLM、不同编码器），对比编码器直接读出和 VLM 回答 | VLM 远低于自己的编码器，有时接近随机；瓶颈在 LLM | RQ2 的问题框架；这组只换编码器的模型是 E3 的测试平台（7B，需 ≥16GB） |
| Nooralahzadeh et al. Arbitration Failure, Not Perceptual Blindness | arXiv 2026 | VLM 视觉-语言冲突时为什么答错 | 10 个 VLM，逐层探针 + activation patching | 属性早期就可解出（AUC>0.86）；只 patch 最后一个 token 无效，patch 全部图像 token 可翻转 60–84% 的输出 | E2c patching 照它的做法设计 |
| Wu, Kim, Akata. From Drop-off to Recovery | arXiv 2026 | MLLM 做分割时信息在哪一段损失 | 编码器→投影层→LLM 全链路逐层探针 + 注意力阻断 | 投影层造成下降，LLM 再恢复 | 方法和我们相同，只是任务不同；不能说"首次全链路探针" |
| Tartaglini et al. Diagnosing Bottlenecks in Data Visualization Understanding（FUGU） | arXiv 2025 | VLM 看图表的瓶颈在哪 | 3 个 VLM，线性探针 + activation patching | 编码器能解出正确坐标，错误出在视觉到语言的交接处 | patching 的方法模板 |
| Encoded but Disconnected | arXiv 2026 | 中间层有答案为什么输出错 | 3 个 VLM 在 POPE 错误样本上做逐层 patching | 68–91% 的错误中中间层有答案，但逐层 patching 翻转 0% | 方法警示：patching 可能零效果，要预先说明并照样报告 |
| Biscione et al. MindSet: Vision | arXiv 2024 | DNN 能否复现经典心理学实验 | 30 个实验的生成器；在非错觉刺激上训练解码器，测试在错觉上的迁移 | 大多数解码器迁移失败；只报最好的一层没有意义 | "眼睛探针"的主要风险来源；促使我们加正对照、报告所有层 |
| Shahgir et al. VLMs Need Words | COLM 2026 | VLM 为什么忽略细节 | 比较可命名和不可命名实体；logit lens | 能命名的东西模型用语言绕过视觉；任务微调可修复 | 可命名性是要控制的变量 |

## 5. 编码器与形状、频率

| 论文 | 发表位置 | 研究问题 | 方法 | 主要结论 | 对我们的用处 |
|---|---|---|---|---|---|
| Doshi, Fel, Konkle, Alvarez. Visual Anagrams Reveal Hidden Differences in Holistic Shape Processing | NeurIPS 2025 | 不同编码器的整体形状加工能力差多少 | Configural Shape Score，86 个模型；限制注意力半径；逐层 RSA | DINOv2、SigLIP2、EVA-CLIP 最强；依赖中间层的长程注意力 | E3 的预测来源：DINOv2/SigLIP 的 VLM 应好于 CLIP |
| Tong et al. Eyes Wide Shut?（MMVP） | CVPR 2024 | CLIP 的视觉盲区是否传给 VLM | 找 CLIP 认为相似、DINOv2 认为不同的图像对 | CLIP 盲对上 VLM 普遍失败；混合 DINOv2 特征有帮助 | 编码器盲区传递的经典论证 |
| Karamcheti et al. Prismatic VLMs | ICML 2024 | VLM 设计空间各因素的影响 | 受控扫描编码器、分辨率、训练配方 | 发布只换编码器的 7B 模型 | E3 用的模型（官方不支持 4-bit） |
| Geirhos et al. ImageNet-trained CNNs are Biased towards Texture | ICLR 2019 | CNN 靠形状还是纹理识别 | cue-conflict 刺激（形状和纹理冲突） | CNN 偏纹理，人偏形状 | 本方向的经典起点 |
| Gavrikov et al. Can We Talk Models Into Seeing the World Differently? | ICLR 2025 | VLM 的形状偏好如何、能否用 prompt 改变 | cue-conflict 测 VLM 及其编码器 | VLM 比编码器更偏形状，但仍低于人；prompt 能部分改变 | prompt 会影响结果，所以要固定措辞 |
| Cui et al. HAFI-VLM | arXiv 2026 | VLM 编码器的频率特性能否适应任务 | 逐层频带能量分析；问题调制的频率注入 | 编码器逐层频率特性固定，微调后几乎不变 | RQ2 中"编码器侧原因"的机制假说 |
| Wolff et al. Low-Pass Filtering Improves Behavioral Alignment of Vision Models | arXiv 2026 | 低通能否让模型更像人 | 推理时对 CLIP 输入做模糊，测人机一致性 | 人机差距减半；最优模糊宽度接近人的对比敏感函数 | 支持把模糊当作因果操纵 |
| Cross-Modal Attention Acts as a Frequency Filter | arXiv 2026-09 | 问题措辞如何影响 VLM 的鲁棒性 | 分析跨模态注意力的频谱特性 | 问题措辞会改变注意力的频率滤波 | 混淆变量：prompt 措辞要固定并测敏感度 |

## 6. 人类视觉与心理物理方法

| 论文 | 发表位置 | 研究问题 | 方法 | 主要结论 | 对我们的用处 |
|---|---|---|---|---|---|
| Schyns & Oliva. From Blobs to Boundary Edges | Psychological Science 1994 | 人识别场景时先用粗尺度还是细尺度 | 混合场景图，控制呈现时间 | 约 30ms 按低频识别，约 150ms 按高频识别 | 人类粗到细加工的基线；支持设短时呈现条件 |
| Oliva, Torralba, Schyns. Hybrid Images | ACM TOG（SIGGRAPH）2006 | 如何做出随距离改变解读的图 | 低通图 A + 高通图 B | 看到哪种解读随观看距离切换 | 混合图刺激族（F4）的构造方法 |
| Majaj et al. The Role of Spatial Frequency Channels in Letter Identification | Vision Research 2002 | 人识别字母用哪个频率通道 | 临界频带掩蔽 | 单一通道，宽约 1–2 倍频程，中心约 3 cycles/letter，随笔画频率变化 | 和 VLM 的最优观看尺度对照 |
| Subramanian et al. Spatial-Frequency Channels, Shape Bias, and Adversarial Robustness | NeurIPS 2023 | 人和网络的频率通道有何不同 | 临界频带掩蔽，同时测人和网络阈值 | 网络的通道比人宽约 2 倍，并与形状偏好相关 | 人和网络都测阈值的方法先例（但用 CNN 和自然图像） |
| Hernández-Cámara et al. Contrast Sensitivity in MLLMs | arXiv 2025 | MLLM 的对比敏感函数像不像人 | 把 MLLM 当被试，按对比度拟合心理测量函数 | 有的形状像人、有的尺度像人，没有都像的；对 prompt 很敏感 | 在 VLM 上拟合心理测量函数的先例；prompt 敏感是风险 |
| Hu, DuTell, Girshick, Corbett. Generating Semantically Ambiguous Images to Probe Human and Machine Perception | arXiv 2026 | 人和分类器在连续歧义轴上的边界有何不同 | CLIP 插值生成 duck→rabbit 连续图，测人和分类器 | 引导强度对人的影响大于对分类器 | 连续轴上人机对比的最接近方法先例（非 VLM、非隐藏内容） |
| Basoc et al. Spatial Colour Mixing Illusions as a Perception Stress Test for VLMs | arXiv 2026 | VLM 在分级失真下表现如何 | 8 类失真、强度递增，9 个 VLM，61 名人类被试 | 模型崩塌，人保持；预处理部分恢复 | 分级强度人机对比的先例（刺激不是隐藏内容） |
| Sun et al. Do VLMs Perceive or Recall?（VI-Probe） | CVPR 2026 | VLM 回答经典错觉是靠看还是靠记 | 27 种错觉、10 级扰动 + 去掉诱导物的对照；错觉乘数 R | GPT-5 出现记忆覆盖（R=1.97）；提示忽略先验后从 2% 升到 66% | 记忆对照实验的设计模板 |
| Wichmann & Hill 2001；Schütt et al.（psignifit 4） | Perception & Psychophysics 2001；Vision Research 2016 | 如何可靠拟合心理测量函数 | 带 lapse 率的拟合、bootstrap 置信区间；贝叶斯估计处理过度离散 | 标准方法 | 我们的拟合工具（Python 版，支持 4AFC 和 Weibull） |
| Funke et al. Five Points to Check When Comparing Visual Perception in Humans and Machines | Journal of Vision 2021 | 人机视觉比较有哪些常见陷阱 | 方法论综述 | 给出 5 条检查清单 | 设计人机对比时逐条对照 |
| Geirhos et al. Generalisation in Humans and Deep Neural Networks | NeurIPS 2018 | 信号变弱时人和 DNN 谁更稳健 | 200ms + 掩蔽呈现，多种失真强度 | 人更稳健 | 200ms 掩蔽条件的协议来源 |
| Kato & He. Systematic Image Perturbations Reveal Persistent Gaps between Human and Machine Vision | iScience 2026 | 人和 200 多个 DNN 的差距在哪 | 系统性图像扰动，人机对比 | 只有全局形状能判断时，所有模型都远不如人 | 强有力的动机引用 |

## 7. 刺激生成

| 论文 | 发表位置 | 研究问题 | 方法 | 主要结论 | 对我们的用处 |
|---|---|---|---|---|---|
| Zhang, Rao, Agrawala. ControlNet；monster-labs QR Code Monster | ICCV 2023；HF 模型 | 如何给扩散模型加结构条件 | 条件分支；`controlnet_conditioning_scale` 控制条件强度 | 灰度控制图可以"藏"进场景 | F2 主力生成器，强度就是我们的难度旋钮 |
| Geng, Park, Owens. Factorized Diffusion | ECCV 2024 | 如何用扩散模型生成混合图 | 对噪声估计做低通 / 高通分解，σ 连续可调 | 可零样本生成混合图 | F4 的备选生成器 |
| Gao, Yang, Liu. PTDiffusion | CVPR 2025 | 如何生成隐藏图错觉 | 转移扩散特征的相位谱，用转移步数控制可辨识度 | 免训练生成隐藏图 | 第二种生成器，检验结论是否跨生成器成立 |
