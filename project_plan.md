# 16-824 期末项目方案：人看整体，模型看纹理

**题目（暂定）**：Seeing the Forest, Missing the Shape: Human–VLM Psychophysics and Layer-wise Attribution of Global-Shape Blindness

备选题目：*Do VLMs Know When to Step Back?* / *How Much More Signal Does a VLM Need Than You?*

**一句话**：自己生成一套难度可以连续调节、内容只由全局结构承载的刺激。在同一组图、同一条强度轴和观看尺度轴上，同时拟合人和多个 VLM 的心理测量曲线，量化"VLM 比人多需要多少信号"。再把同样的曲线画到模型的每一层，定位阈值是在哪一层升高的。

**提案截止**：2026-10-28 23:59 ET，不能用 late day。最多 2 页（含参考文献），推荐 CVPR 模板。内容要包括问题与动机、相关文献、方法、未来意义，建议附示意图和时间线。开头写全体成员的全名和 Andrew ID。

---

## 1. 问题与动机

有一类图像，内容只由全局、低频结构承载：藏在纹理里的文字或形状、由场景元素排列成的图形、Navon 层级字母里的大字母。人退后一步或眯一下眼就能看出来。VLM 却往往只描述表面纹理，在 HC-Bench 上准确率只有 0–5% [2]，在 Turing Eye Test 的 HiddenText 上 15 个模型几乎全是 0 [7]。

已有工作回答了两个问题：VLM 会失败 [1–8]，把图缩小能修好 [2,3,5]。还有三个问题没有回答：

1. **人和模型到底差多少？** 现有 benchmark 每张图只有一个难度，只能报一个准确率。强度扫描最多的是 FreqBlind（3 档）[6] 和 SquintCtrl（5 档）[5]，两者都没有人类数据。有人类数据的工作，要么只有 1–2 个条件 [3,9]，要么人类数据只用来验证数据集 [1]。
2. **阈值是在模型哪一层升高的？** 分组件微调 [7] 和编码器探针 [5,8] 指向视觉编码器。但已有探针只做了编码器、只用了文字刺激、只测了一个模型，也没有因果验证。另外两篇论文的实验结果互相矛盾：TET [7] 发现 token 数不变的模糊反而有害，Squint [5] 发现 token 数不变的低通有帮助。Squint 的作者也承认，他们的设计里 token 数和频率是混在一起的，分不开。
3. **缩小的代价是什么？** 缩小会损害细节任务（例如 AI2D 从 86.7 掉到 52.4 [5]），可是 VACoT 用 RL 学会何时缩小之后，细节任务反而提升了 [26]。目前没有人画出"尺度 × 任务类型"的完整权衡曲线。

## 2. 研究问题

- **RQ1（主线）**：在同一组刺激上，人和 VLM 的心理测量曲线（阈值、斜率）差多少？"盲区倍数"（模型阈值 / 人类阈值）怎样随模型、内容类别、背景纹理变化？
- **RQ2（主线）**：如果在每一层上训练探针、也画出心理测量曲线，阈值从哪一层开始升高？是编码器、投影层还是 LLM？
  - **RQ2a**：起作用的是视觉 token 数量，还是频率内容？
- **RQ3（延伸）**：编码器的整体形状能力能否预测 VLM 的盲区大小？
- **RQ4（分析）**：最优观看尺度因图而异吗？逐图选尺度最多能拿到多少收益，代价是什么？

## 3. 与已有工作的差距

| 已有工作 | 他们做了什么 | 我们多做了什么 |
|---|---|---|
| IllusionBench [1] | 场景元素排列成形状；13 档强度，人 95–97% | 他们的人类数据只用于验证、作者明说不宜与 VLM 比较；我们按强度拟合曲线，并做人机对比 |
| SemVink / HC-Bench [2] | 112 张图，缩到 32–128px 后 91–100% | 他们是固定强度、单图扫描尺度，没有人类数据；我们在两条连续轴上画曲线 |
| SMSP / IlluChar [3] | 固定的 3 个多尺度视图；10 人，不限时 99%、1 秒 60%（只有一个数）；CLIP-ViT 上的注意力分析（字符区域注意力占比 59.6%→88.3%）；数据集没有报告 ControlNet 强度 | 人类只有 2 个条件，没有强度或观看距离的变化；注意力分析只看单层、单个编码器；我们做完整曲线、设限时条件、逐层且跨编码器 |
| Squint Text [5] | 5 档强度（0.5–1.2，只测 1 个模型，没有拟合曲线，最低档准确率仍约 0.6）；冻结 Qwen3.5-9B 编码器 5 个 block 的探针，**在隐藏图本身上训练**（有无 AUC 0.96–0.98，字形身份 0.61–0.72）；人类数据只有 2 名读者在 HC-Bench 上 35.7% | 他们只测编码器（最多到 merger）、只用文字、只测 1 个模型、只做 knockout、没有"干净→隐藏"的迁移测试；我们逐层拟合阈值一直到 LLM，用干净刺激训练探针再测迁移，加因果 patching、跨编码器对比、非文字刺激 |
| FreqBlind [6] | 3 档强度，提出"频率盲" | 没有人类数据；我们做密集扫描，横轴用物理信噪比 |
| TET [7]、CamHarmTI [8] | 分组件微调或微调后探针，定位到编码器；TET 还有缩小 vs 模糊的对比图（因子 0–20，只有图没有数字）和定性的 Grad-CAM；TET 的 HiddenText 是拼贴图，不是扩散生成 | 他们分析的是微调后的模型，Grad-CAM 是定性的；我们分析原始模型，并精确到具体哪一层；我们的 2×2 是 TET Fig.5 的受控版本 |
| DecoyBench [9] | 文字版混合图像，人和模型都只测了 2 个分辨率 | 我们在连续的尺度轴上找出翻转点 |
| AmbiBench [10] | 9 类歧义图、12 个 VLM；混合图上模型 8–19%，人约 60%；**已发现 VLM 偏读混合图的高频层**（Gemini 近看 80.8% vs 远看 17.4%）；用"感知切换头"（LLM 注意力头）解释双稳图的解读切换，屏蔽后降到 0% | 图片尺寸固定，没有观看尺度变化、没有连续难度轴、没有心理测量曲线；人类每类只有 10–30 张；切换头不涉及混合图和编码器。我们不能说"首次发现 VLM 偏读高频层"，要说的是在连续尺度轴上找翻转点，并和人的翻转点比较 |
| Hu et al. [14]、Spatial Colour Mixing [13] | 连续轴上的人和分类器对比 / 分级失真上的人机对比 | 他们的刺激不是隐藏内容 / 全局形状；我们沿用他们的方法 |
| Drop-off to Recovery [23]、FUGU [24] | 编码器→投影层→LLM 全链路探针 / patching | 他们做的是分割、图表任务；我们做全局形状，而且是逐层画心理测量曲线 |
| VACoT [26]、CARES [27] | 用 RL 学会何时缩小，而且**目标尺寸是连续的**（resize(width, height)），HC-Bench 上 67.8% 的回答调用了 resize / 学一个选择器来选分辨率 | 都没有心理物理、人类数据、机制分析，也没有准确率-尺度曲线；我们不提新方法，只量化"逐图最优尺度"的上限和代价曲线 |

**提案中不能声称的**：首次发现 VLM 看不出隐藏内容；首个自适应缩小；首次把瓶颈定位到编码器；首次做编码器到 LLM 的全链路探针。

**我们可以声称的**：首次在同一组隐藏内容 / 全局形状刺激上，联合拟合人和 VLM 的心理测量曲线；首次逐层画出心理测量阈值，在原始 VLM 上从编码器一直追到 LLM；首次在 VLM 上做 Navon 层级字母测试，并配有人类对照曲线（两轮约 15 次检索都没找到先例，置信度中高；CNN 上的先例是 Jacob et al. 2021 [52]，必须引用）。

## 4. 实验重点与优先级

| 优先级 | 内容 | 理由 |
|---|---|---|
| **必做** | E1 人机心理测量曲线（≥6 个模型 + ≥12 名人类被试） | 新颖性最强，结果本身就是主图 |
| **必做** | E2a token 数 × 频率 2×2 实验 | 便宜，能直接回应文献矛盾，demo 已有信号 |
| **必做** | E2b 逐层探针心理测量（1–2 个开源模型） | 和 E1 合起来，就是报告的第二张主图 |
| 应做 | E2c 因果 patching | 提供因果证据；就算结果为零，也可以作为发现 |
| 应做 | Navon 层级字母（E1 的一个刺激族） | 没找到先例，结果有趣，生成成本几乎为零 |
| 应做 | E3 编码器对比 | 给出一个可以被证伪的预测 |
| 可选 | E4 尺度权衡曲线 + 逐图最优尺度上限 | 只做分析，不承诺提出新方法 |

**报告的两张主图**：
1. 人和多个 VLM 的心理测量曲线放在同一坐标轴上，每条曲线标出"盲区倍数"。
2. 一张"层 × 强度"热图：纵轴是从编码器到 LLM 的各层，横轴是刺激强度，颜色是探针准确率。图上叠加各层的阈值曲线、模型行为阈值和人类阈值三条参考线。

## 5. 数据：用什么数据集，要不要自己生成

**结论：必须自己生成，同时用已有数据集做复现和锚定。** 原因有四个：已有数据集每张图只有一个强度，或只有很粗的几档；它们没有配套的人类数据；内容几乎都是文字；做 patching 需要"同一种子、同一 prompt、只改隐藏内容"的最小对，这只能自己生成。

### 5.1 自己生成的刺激

| 刺激族 | 生成方式 | 连续参数 | 类别 | 用途 | 规模（估计） |
|---|---|---|---|---|---|
| **F1 程序化隐藏字母 / 形状** | demo 中的 `stimuli.py`：低频亮度调制叠加高频二值纹理 | 强度、纹理幅度和类型 | 10 个字母 + 10 个简单形状 | 精确可控，没有扩散模型带来的混淆；探针训练用（数量不限） | 训练集 2 万张，测试集 2,000 张 |
| **F2 ControlNet 隐藏内容（主线）** | SD1.5 + QR Code Monster [45]；同一种子、同一 prompt，只改条件强度 | `controlnet_conditioning_scale` 0.3–2.0，共 12 档 | 字母、简单形状、物体剪影各 10 类 | 测前沿模型；人类实验；跨生成器验证 | 3 类 × 10 类 × 4 种背景 × 12 档 × 3 个种子 ≈ 4,300 张，3070 上约 3–5 小时（估计） |
| **F3 Navon 层级字母** | 程序化：由小字母排成大字母，大小字母可以一致也可以冲突 | 局部元素大小和密度 | 10 × 10 字母对 | **测 VLM 是"全局优先"还是"局部优先"**；没有找到先例 | 约 1,000 张 |
| **F4 混合图像** | FFT 合成 [32]：低频放字母 A，高频放字母 B | 截止频率 σ | 10 × 10 字母对 | 找出人和模型各自的"翻转尺度" | 约 500 张 |
| F5 格式塔（可选） | Kanizsa 错觉轮廓、碎片轮廓 | 支撑比、轮廓保留比例 | — | 推广检验 | 约 500 张 |
| **对照：每族都有无内容图** | 强度设为 0 | — | — | 估计答案偏置，计算 d′ | 每族约 10% |

**刺激设计中要控制的混淆**：
- **横轴用物理量**：把隐藏信号的低频信噪比作为横轴，计算方式是低通后的图像与低通后的控制图之间的相关。原因是 ControlNet 的强度一变，高频纹理和伪影也会跟着变 [5,6]。同时报告"高频能量 vs 强度"，单独看这个混淆有多大。
- **位置**：隐藏内容默认放在中心，另做一个偏离中心的子集。CLIP 有中心偏置，偏离中心的内容会被池化抹掉 [44]。
- **Patch 对齐**：字母笔画与 patch 边界的相对位置随机化。已知是否对齐 patch 边界会影响结果（Grid2Matrix，见文献调研）。
- **可命名性**：字母和常见物体容易命名，新奇形状不容易。这一项可选，用来对照 VLMs Need Words 的结论。
- **记忆对照**：网上流传很广的 ControlNet 错觉图（如 IllusionDiffusion 的螺旋小镇）可能在训练数据里。已有证据表明 VLM 会凭记忆回答著名的经典错觉 [50]，但还没人测过 ControlNet 网红图。主实验的刺激全部新生成；另取约 20 张网红图做稳健性检查，每张设四个条件：原图、同 prompt 同控制图换 3 个种子、同 prompt 换一个新控制图（例如螺旋换成棋盘格）、强度扫描。如果模型在换了控制图后仍说出旧图案（"螺旋"），就说明在靠记忆。做法参考 [50,51]。不用成员推断攻击来判断某张图是否在训练集里，这类方法在均衡数据上接近随机。
- **Prompt 措辞**：问题的措辞会改变跨模态注意力的频率滤波特性（2609.20139）。所有模型、所有条件用同一个固定 prompt；另取一个子集换 2–3 种措辞，报告阈值对措辞的敏感度。

### 5.2 已有数据集（复现与锚定）

| 数据集 | 用途 |
|---|---|
| [HC-Bench](https://huggingface.co/datasets/JohnnyZeppelin/HC-Bench) [2]（MIT） | 第 1 周在我们的模型上复现 SemVink 的缩小结果，确认现象确实存在 |
| [IlluChar](https://huggingface.co/datasets/Tujz/IlluChar) [3] | 复现 SMSP；SMSP 的多视图方法作为基线 |
| [IllusionBench](https://huggingface.co/datasets/arshiahemmat/IllusionBench) [1]（CC-BY-NC） | 文件名里带有强度，可以当作一个外部的粗粒度扫描，检验我们的曲线在别人的数据上是否成立 |
| TextVQA、OCRBench、V*、HR-Bench、计数任务（各取约 300 题，通过 lmms-eval） | E4 的细节任务代价曲线 |

不生成仇恨内容，HatefulIllusion [4] 只引用。

## 6. 评估方法

**模型怎么作答**
- 开源模型：4 选 1 强迫选择，每题的选项随机抽取。直接读取 4 个选项 token 的 logits，和 demo 的做法一样，不用解析生成的文字。
- 闭源 API 模型：同样的 4 个选项，要求只回答一个字母，然后做精确匹配。
- 人和模型看到的选项完全相同 [36]。

**控制答案偏置**：先用无内容图估计每个模型的先验，再做 logit 校准；如果是有 / 无检测任务，就报告 d′ 和判断标准。demo 里强度为 0 时模型总是回答 O，所以这一步必须做。

**心理测量拟合**
- 用 psignifit 4 [34] 拟合 Weibull 函数：猜测率固定为 1/4，lapse 率自由，用 beta-binomial 处理过度离散。
- 输出：阈值（猜测率和上限之间的中点）及 95% 可信区间、斜率。
- 每个模型也当作一个"被试"，用同样的方式拟合。

**核心指标**

| 指标 | 定义 | 回答的问题 |
|---|---|---|
| **盲区倍数** | 模型阈值 / 人类阈值（横轴是物理信噪比） | RQ1 的标题数字："VLM 比人多需要多少倍信号" |
| 缩小增益 | 原尺度阈值 / 最优尺度阈值 | 模型"眯眼"后能补回多少 |
| 最优观看尺度 | 阈值最低时的尺度，换算成每个字母多少个周期（cycles/letter） | 和人约 3 cycles/letter 的字母识别通道 [33] 比较 |
| 误差一致性 [35] | 匹配试次上，人和模型逐题的一致程度（扣除准确率带来的期望一致） | 模型是不是"像人一样出错" |
| 逐层探针阈值 | 每一层的探针准确率 vs 强度，再拟合得到阈值 | RQ2：阈值从哪一层开始升高 |
| 有无 vs 身份 | 分别训练"有没有隐藏内容"（2 类）和"是哪个"（10 类）两种探针 | 沿用 Squint [5] 的区分：是"看不到"还是"认不出" |
| patching 恢复比例 | (patch 后的 logit 差 − 损坏运行的) / (干净运行的 − 损坏运行的) | RQ2 的因果证据 |
| 权衡曲线 | 准确率 vs 尺度，隐藏集和细节集分开画；逐图最优尺度作为上限 | RQ4 |

**人类实验**（流程参照文献调研第 6.6 节）
- **Block 1，强度轴**：F2 字母，原尺度，7 档强度 × 24 试次。
- **Block 2，尺度轴**：2 个固定强度 × 7 档观看尺度 × 12 试次。
- **Block 3，Navon + 混合图**：约 60 试次。
- **呈现条件**（被试内）：200ms 加噪声掩蔽（看不清、来不及眯眼），以及自由观看（≤5 秒）。SMSP 发现所有被试都会自发眯眼或后退 [3]，所以这两个条件的差别本身就有意义。
- **其他**：恒定刺激法，用 virtual chinrest [42] 固定视角，加注意力检查。约 350 试次，30 分钟左右。
- **被试**：N = 12–16，同学或 Prolific。**需要先确认 CMU IRB 的要求。**

## 7. 实验设计

### E1 人机心理测量曲线（RQ1）
- **模型**：
  - 开源至少 6 个：Qwen2-VL-2B、Qwen2.5-VL-3B、InternVL3 小尺寸版、LLaVA-OneVision-0.5B/7B、LLaVA-1.5-7B，有条件的话加 Qwen3-VL 小尺寸版。
  - 闭源 2–3 个：GPT、Claude、Gemini 的当前版本，每个模型约 600 张的子集。
- **刺激**：F1–F4 全部，每张图在 5 个观看尺度上各测一次。2B 模型每个约 2 万次前向，按 demo 的速度（约 0.08 秒一次）估计 30 分钟左右。
- **产出**：
  - 主图 1（人和模型的曲线）；
  - 按内容类别 / 背景纹理拆分的盲区地图；
  - 两种人类呈现条件的对比，用来检验"VLM 的表现是否接近不能眯眼的人"。

### E2 阈值从哪一层开始升高（RQ2）

**E2a：token 数 × 频率 2×2 实验**（Qwen2-VL-2B，本地）

Qwen2-VL 每 28px 对应一个视觉 token，所以 448px 约 256 个 token，112px 约 16 个 token。

| | 全频段 | 只保留低频 |
|---|---|---|
| **多 token（448px）** | A：原图 | B：先缩小再放大回 448px（demo 的做法） |
| **少 token（112px）** | D：缩到 112px 后，再叠加与原图功率谱匹配的高频纹理 | C：直接缩到 112px（SemVink 的做法） |

两种假说的预测不同：
- 如果起作用的是频率，B、C 成功，A、D 失败。demo 已经支持 B 成功，Squint [5] 的低通结果也支持。
- 如果起作用的是 token 数，C、D 成功，A、B 失败。TET [7] Fig.5 的"缩小有帮助、模糊反而有害"更符合这一种。

TET 和 Squint 都没有这样把两个因素拆开：TET 的缩小同时改变了 token 数和频率；Squint 作者自己承认两者混在一起。TET 用的是拼贴图，不是扩散生成，刺激类型不同可能就是两者矛盾的来源，所以 2×2 要在 F1 和 F2 上各做一次。

**E2b：逐层探针心理测量**（Qwen2-VL-2B 本地；LLaVA-1.5-7B 用 4-bit 或云端）
- **探针位置**：编码器每一个 block、投影层（merger）的输出、LLM 每一层在图像 token 位置上的表示，取均值池化。
- **两种训练方式**：
  - **"眼睛 vs 嘴巴"迁移探针（主方案）**：只在**干净刺激**上训练（白底黑字的字母 / 形状，没有纹理），再拿隐藏图测试。探针从没见过隐藏图，所以测到的是"这一层有没有把隐藏内容表示成和干净字母一样的东西"。Squint [5] 的探针是直接在隐藏图上训练的，没有做这种迁移测试。
  - **同分布探针（对照）**：在 F1 上按种子和背景划分训练 / 测试集，和 Squint 的做法一致。如果迁移探针失败、同分布探针成功，说明信息在，但表示方式和干净字母不同。
- 在 F1 和 F2 的测试集上，按强度分别算准确率，逐层拟合出阈值，得到主图 2。每一层都会得到一个"眼睛阈值"，可以和模型的文字回答阈值（"嘴巴阈值"）、人类阈值直接比较。
- **迁移探针的风险和对照**：MindSet [49] 在经典错觉上发现，用非错觉刺激训练的解码器**大多迁移失败**。所以迁移探针失败本身不能说明编码器看不见，必须配合：
  - **正对照**：把同一个迁移探针用在缩到 32–128px 的隐藏图上（VLM 在这个尺度能读出来 [2]）。如果在那里迁移成功、在原尺度失败，就排除了"干净图和隐藏图分布不同"这个解释。
  - **同分布探针作为"眼睛上限"**：在所有强度的隐藏图上交叉验证训练，按字母身份留出测试集。
  - **按 MindSet 的建议报告**：所有层都报告，不只挑最好的一层；对刺激做 bootstrap，不把刺激当作被试做 t 检验。
- **对照**：打乱标签；打乱 patch 顺序的图 [43]，看全局结构破坏后探针是否失效；无内容图。

**E2c：因果 patching**
- 用同 token 数的"干净 / 损坏"对：干净运行是缩小再放大的版本（模型能答对），损坏运行是原图（模型答错）；也可以用不同强度的最小对。
- 按 Arbitration Failure [21] 的做法，patch **全部图像 token**，不是只 patch 最后一个 token，然后在编码器、投影层、LLM 各层逐层做。
- 已有工作发现逐层 patching 可能完全不起作用 [25]，所以要预先说明：如果是零结果，也照样报告。

### E3 编码器对比（RQ3）
- **纯编码器**（本地就能跑）：CLIP ViT-L、SigLIP / SigLIP2、DINOv2、MAE、EVA-CLIP。在 F1 / F2 上训练线性探针，得到每个编码器的阈值。
- **VLM 层面**：用 Prismatic / Fu et al. [20,37] 那组只换编码器、其他都相同的 VLM（in1k / dinov2 / clip / siglip -224px+7b，LLM 同为 Vicuna-1.5-7B），测它们的行为阈值。**这组模型 bf16 约 14GB，官方代码不支持 4-bit**，本地 8GB 跑不了，需要 ≥16GB 的云端 GPU，或者自己在加载后做量化。目前没有 1–3B 规模、只换编码器的现成模型，所以如果拿不到云端 GPU，E3 就只做纯编码器部分。
- **预测**：用 DINOv2 或 SigLIP2 编码器的 VLM，阈值低于用 CLIP 的。依据是 CSS [17] 显示这两个编码器的整体形状能力最强，而且 TET [7] 已经把瓶颈定位到编码器。
- 只有 4 个只换编码器的 VLM，所以相关分析的样本量小，只能报告趋势。

### E4 尺度权衡（RQ4，可选）
- 在隐藏集和细节集上，各画一条"准确率 vs 观看尺度"的曲线。
- 计算"逐图最优尺度"的上限（oracle），量化逐图选尺度还有多少提升空间。
- 和固定缩小（SemVink）、多视图（SMSP）对比。可以再试一个最简单的免训练选择器，例如按频谱选。但要预先说明：Squint 发现按熵选尺度反而比固定 1/8 差（74.3 vs 88.6）[5]，我们会检验这一点在其他刺激上是否也成立。

## 8. 怎么做得更有趣

1. **一个能写进标题的数字**："VLM 要比人多 N 倍的信号才能看出来"，每个模型一个 N，可以排行。
2. **"Forest before trees"测试**：Navon 1977 [30] 发现人对大字母的识别更快，而且大字母会干扰小字母。VLM 会反过来吗？大小字母冲突时，它报告的是大字母还是小字母？标题里的 forest 就是从这里来的。CNN 时代的先例是 Jacob et al. 2021 [52]：随机初始化的 VGG-16 有全局优势，ImageNet 训练后在后几层翻转成局部优势。我们沿用他们的全局优势指数 (d_global − d_local)/(d_global + d_local)，同时算在编码器各层和 LLM 各层上，结果可以直接和他们对照。
3. **跨模型的"全局感知"相关**：把各模型在 F1–F4 上的阈值放在一起算 Spearman 相关矩阵，看不同刺激族的盲区是否一致。只有 6–8 个 VLM，不能做因子分析（已有工作最少用了约 24 个模型；n=8 时 r=0.7 的 95% 置信区间约为 [0.0, 0.94]）。所以只报告带 bootstrap 置信区间的相关，并控制一个通用能力分（如 MMBench），否则"感知因子"多半只是"模型整体强弱"。要扩大样本量，就在 20–40 个开源编码器上跑纯编码器探针阈值。
4. **VLM 像不能眯眼的人吗？** 比较 VLM 的曲线和人在 200ms 掩蔽条件下的曲线，看能不能找到一个"等效的人类观看条件"。
5. **最优观看距离**：人识别字母的最佳频率大约在每个字母 3 个周期（cycles/letter）附近 [33]。VLM 有没有固定的最佳频率？是否也和字号有关？
6. **解开文献里的矛盾**：E2a 用一张 2×2 表直接回答"是 token 数还是频率"[5,7]。
7. **"层 × 强度"热图**：一张图就能看出阈值是在哪一层升高的。
8. **Poster 互动**：做一个网页滑块，同时显示"人能看出、VLM 看不出"的强度和尺度，现场让同学挑战"Beat the VLM"。如果 IRB 允许，还能顺便收集更多人类数据。

## 9. 初步结果（2026-10-21 已完成）

### 9.1 Qwen2-VL-2B 测试

在本地 RTX 3070 上做了 640 次推理，用时 54 秒。刺激是 F1 的早期版本：大字母做成低频亮度调制，叠在高对比度的二值噪声纹理下。每个观看尺度都是先下采样、再放大回 224px，所以视觉 token 数不变，只有频率内容变化。任务是 10 选 1，直接读 10 个字母 token 的输出概率。

**图 1：刺激示例**，和模型实际收到的输入一致。行（从上到下）：隐藏字母 R，强度 0.04、0.12、0.20；混合图（低频 O、高频 X）；对照组的清晰小字母 M。列：观看尺度 224、64、32、16px。

![刺激示例](demo/out/examples.png)

**图 2：Qwen2-VL-2B 的结果。** 左：隐藏字母的准确率随强度和观看尺度变化。中：看得越粗，隐藏字母越好认，小字母越难认。右：混合图上模型读出的是哪一层。

![Qwen2-VL-2B 心理测量曲线](demo/out/psychometric.png)

| 隐藏字母强度 | 224px | 64px | 32px | 16px |
|---|---|---|---|---|
| 0.08 | 0.05 | 0.15 | 0.15 | 0.20 |
| 0.12 | 0.05 | 0.20 | 0.30 | 0.55 |
| 0.20 | 0.15 | 0.55 | 0.75 | 0.90 |
| **对照：清晰小字母** | 1.00 | 1.00 | 0.30 | 0.10 |

- **准确率随强度、随尺度单调上升**，可以拟合心理测量曲线，说明 E1 在模型这一侧可行。
- **没有通用的最佳尺度**：隐藏字母在 16px 最好，小字母到 16px 就降到随机水平，这是 E4 的直接动机。
- **混合图**：在 224–32px，模型 95% 以上报告的是高频层；到 16px，85% 翻转成低频层。原尺寸下偏读高频层，和 AmbiBench [10] 的发现一致（Gemini 2.5 Pro 近看 80.8%、远看 17.4%）；我们多出来的是翻转点所在的尺度。
- **E2a 的初步信号**：视觉 token 数不变、只做模糊，准确率从 15% 涨到 90%。这和 Squint [5] 一致，和 TET [7] Fig.5 中"模糊反而有害"的结果相反，但目前只有一个模型、一种刺激。

### 9.2 Claude 盲测（只有一个被试，每格 3 张，只能看趋势）

流程：用新的随机种子生成 16 张带编号的图，答案存进 key 文件。先看原图网格并记录答案，再看 16px 网格，最后才打开 key 评分。

**图 3：盲测用的原图网格（左）和 16px 网格（右）。**

<p>
<img src="demo/out/blind2/grid_native.png" width="48%">
<img src="demo/out/blind2/grid_coarse.png" width="48%">
</p>

**图 4：小模型和大模型对比**。实线是原图，虚线是 16px。Qwen 每个点 20 次，Claude 每个点 3 次。

![Qwen vs Claude](demo/out/qwen_vs_claude.png)

| 强度 | Claude 原图 | Claude 16px | Qwen2-VL-2B 原图 |
|---|---|---|---|
| 0.20 | 3/3 | 3/3 | 0.15 |
| 0.12 | 3/3 | 3/3 | 0.05 |
| 0.08 | 2/3 | 2/3 | 0.05 |
| 0.04 | 0/3 | 0/3 | 随机水平 |
| 无字母 | 2/2 正确回答"没有" | 2/2 | — |

- 大模型的阈值约为 0.08，2B 模型在原图上大于 0.2。说明盲区大小因模型而异，可以作为 E1、E3 的变量。
- 这套程序化刺激对大模型偏简单，所以前沿模型必须用 F2 的 ControlNet 刺激。参考：GPT-5.2 在 SMSP 的 ControlNet 子集上只有 3.3% [3]。

### 9.3 局限

- 只测了一个开源模型，有答案偏置，还没有人类数据。
- 第一次盲测时并行读图，导致图像顺序和编号错位，那组数据已作废。正式实验里，图像和编号必须显式绑定。

## 10. 项目意义

- **安全**：仇恨信息和对抗性文字可以藏进错觉图，绕过 VLM 审核 [4,5]。知道盲区的阈值和成因，才能设计防御。
- **与人对齐的评测**："准确率高"不等于"像人"[48]。本项目提供一套可复用的参数化心理物理评测流程：刺激生成器、人类实验网页、拟合脚本。
- **指导架构设计**：阈值在编码器里升高，就该换编码器或加多尺度通路 [40]；在 LLM 里升高，就该改进对齐或训练数据。
- **认知科学**：Navon 测试和最优观看距离，把 VLM 放进人类视觉研究了几十年的框架 [30–33]，能直接对照。

## 11. 资源、算力与分工

**资源**

| 类别 | 资源 |
|---|---|
| 本项目 demo | `demo/stimuli.py`、`demo/run_vlm.py`、`demo/make_blind_grid.py`、`demo/plot_comparison.py`，结果在 `demo/out/` |
| 生成 | [QR Code Monster](https://huggingface.co/monster-labs/control_v1p_sd15_qrcode_monster)、[IllusionDiffusion app.py](https://huggingface.co/spaces/AP123/IllusionDiffusion)、[SMSP 生成脚本](https://github.com/Tujz2023/SMSP)、[stimupy](https://github.com/computational-psychology/stimupy) |
| 评测 | [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval)、psignifit 4（Python 版） |
| 归因 | [nnsight](https://github.com/ndif-team/nnsight)、[ViT-Prisma](https://github.com/soniajoseph/ViT-Prisma)、[llava-interp](https://github.com/clemneo/llava-interp)、[Prismatic VLMs](https://github.com/TRI-ML/prismatic-vlms)、[Fu et al.](https://github.com/stephanie-fu/hidden-plain-sight) |
| 人类实验 | [jsPsych](https://github.com/jspsych/jsPsych) + GitHub Pages + DataPipe（免费）；Prolific 可选，16 人 × 30 分钟约 130 美元（含平台费，估计） |

**算力**
- 本地：RTX 3070 Laptop 8GB，conda 环境 `newcvpytorch`（torch 2.8+cu126）。可以跑 ≤3B 的 VLM 推理和探针、SD1.5 生成、各个纯编码器。
- 7B 模型：用 4-bit 量化，或者用 ≥24GB 的 GPU。课程是否提供云额度需要确认。
- API：只用于 E1 的子集。

**四人分工建议**

| 成员 | 负责 |
|---|---|
| A | 刺激生成（F1–F5、物理信噪比），人类实验网页和数据收集 |
| B | E1：模型评测框架、心理测量拟合、主图 1 |
| C | E2：2×2 实验、逐层探针、patching、主图 2 |
| D | E3 编码器对比、E4 权衡曲线、复现 HC-Bench 和 IlluChar 基线 |

## 12. 风险与备选

| 风险 | 应对 |
|---|---|
| Squint [5] 的探针、AmbiBench [10] 的人机对比与我们重叠 | 提案里直接引用这两篇，并说明区别：全链路、因果、跨编码器、连续曲线、非文字刺激。AmbiBench 正文已读（10-25），差异见第 3 节表格 |
| 新出现与我们高度重叠的论文 | 主线换成"复现 + 扩展到 Navon 和格式塔"，仍有新内容 |
| ControlNet 强度和纹理混在一起 | 横轴用物理信噪比；F1 程序化刺激没有这个混淆 |
| patching 零结果 [25] | 预先说明零结果也报告；以探针心理测量为主要证据 |
| 大模型在 F1 上没有盲区 | 前沿模型只用 F2；F1 用于小模型和归因 |
| 人类实验受 IRB 限制 | 尽早咨询；最坏情况只用组员做 pilot，并在报告中注明 |
| 7B 模型显存不够 | 4-bit 量化；E3 先用纯编码器版本 |

## 13. 时间线

**提案前（10-25 至 10-28）**
- [ ] 10-25：确定组员和题目；咨询 IRB
- [ ] 10-26：（可选，增强提案）生成一个小规模 F2 扫描（2 类 × 12 档 × 2 种子），在 Qwen2-VL-2B 上跑一次，得到第一张 ControlNet 曲线
- [ ] 10-26：精读 [2][3][5][6][7][20][26]（[2][3][5][6][7][26] 的关键细节已由全文精读核实，见文献调研 3.2、4.1）
- [x] 10-25：读 AmbiBench [10] 正文
- [ ] 10-27：按 CVPR 模板写 2 页提案，放图 2 或图 4，画方法示意图
- [ ] 10-28：组内审阅后提交到 Gradescope

**提案后（7 周）**

| 周 | 任务 |
|---|---|
| 1 | 复现 HC-Bench、IlluChar 基线；完成 F1–F4 生成器和物理信噪比；评测框架 |
| 2 | E1 模型侧曲线（开源模型）；E2a 2×2 实验；人类实验网页 pilot |
| 3 | 人类数据收集；E2b 逐层探针 |
| 4 | E1 闭源模型；E2c patching；拟合与误差一致性 |
| 5 | E3 编码器对比；Navon 和混合图分析 |
| 6 | E4 权衡曲线（可选）；补实验 |
| 7 | 写报告，做 poster 和互动 demo |

## 14. 参考文献

完整列表和核实程度见 [literature_review.md](literature_review.md)。

1. Hemmat et al. Hidden in Plain Sight: Evaluating Abstract Shape Recognition in VLMs (IllusionBench). NeurIPS 2024 D&B. arXiv:2411.06287
2. Li, Cai, Wang. SemVink: Advancing VLMs' Semantic Understanding of Optical Illusions via Visual Global Thinking. EMNLP 2025. arXiv:2506.02803
3. Tu et al. SMSP: A Plug-and-Play Strategy of Multi-Scale Perception for MLLMs to Perceive Visual Illusions. arXiv:2603.23118
4. Qu et al. Hate in Plain Sight: On the Risks of Moderating AI-Generated Hateful Illusions. ICCV 2025. arXiv:2507.22617
5. Peng et al. When MLLMs Miss What Humans Read: Diagnosing and Learning to Read Squint Text. arXiv:2610.13465
6. Liu et al. ControlTrace: Recovering Control Fields for Hidden-Content Recognition (FreqBlind). arXiv:2609.34807
7. Gao et al. Position: Reasoning After Perception Means Reasoning Without Vision（v1: Pixels, Patterns, but No Poetry; Turing Eye Test）. arXiv:2507.16863
8. Li et al. When Harmful Content Gets Camouflaged (CamHarmTI). CVPR 2026 Findings. arXiv:2512.03087
9. İncidelen et al. Sorry Robot, Happy Human: VLMs Read Only One of Two Legible Typographic Layers (DecoyBench). EMNLP 2026 Workshop. arXiv:2609.31403
10. What Do VLMs See? Benchmarking Vision-Language Models on Ambiguous Images (AmbiBench). ICLR 2026 submission, OpenReview R2dCGaqzYW（匿名审稿版；OpenReview 页面列出的作者为 Ma, Jiang, …, Ehinger, Bailey）
11. Chen & Soydaner. Now You See the Hate: Adaptive View Retrieval for Hidden Hateful Illusions. arXiv:2607.19061
12. Rostamkhani et al. Illusory VQA. CVPRW 2025. arXiv:2412.08169
13. Basoc et al. Spatial Colour Mixing Illusions as a Perception Stress Test for VLMs. arXiv:2603.06141
14. Hu, DuTell, Girshick, Corbett. A Framework for Generating Semantically Ambiguous Images to Probe Human and Machine Perception. arXiv:2603.24730
15. Hernández-Cámara et al. Contrast Sensitivity in MLLMs: A Psychophysics-Inspired Evaluation. arXiv:2508.10367
16. Subramanian et al. Spatial-frequency channels, shape bias, and adversarial robustness. NeurIPS 2023. arXiv:2309.13190
17. Doshi, Fel, Konkle, Alvarez. Visual Anagrams Reveal Hidden Differences in Holistic Shape Processing Across Vision Models. NeurIPS 2025. arXiv:2507.00493
18. Geirhos et al. ImageNet-trained CNNs are biased towards texture. ICLR 2019. arXiv:1811.12231
19. Gavrikov et al. Can We Talk Models Into Seeing the World Differently? ICLR 2025. arXiv:2403.09193
20. Fu, Bonnen, Guillory, Darrell. Hidden in Plain Sight: VLMs Overlook Their Visual Representations. COLM 2025. arXiv:2506.08008
21. Nooralahzadeh et al. Arbitration Failure, Not Perceptual Blindness. arXiv:2604.09364
22. Chandhok et al. Response Wide Shut? ACL 2025. arXiv:2507.10442
23. Wu et al. From Drop-off to Recovery: Mechanistic Analysis of Segmentation in MLLMs. arXiv:2603.17228
24. Tartaglini et al. Diagnosing Bottlenecks in Data Visualization Understanding by VLMs. arXiv:2510.21740
25. Encoded but Disconnected. arXiv:2610.00024
26. Xu et al. VACoT. CVPR 2026 Findings. arXiv:2512.02361
27. Kimhi et al. CARES: Context-Aware Resolution Selector. ACL 2026. arXiv:2510.19496
28. Han et al. Less Detail, Better Answers: Degradation-Driven Prompting. CVPRW 2026. arXiv:2604.04838
29. Yang et al. VisionThink. arXiv:2507.13348
30. Navon, D. Forest before trees: The precedence of global features in visual perception. Cognitive Psychology 9(3):353–383, 1977. doi:10.1016/0010-0285(77)90012-3
31. Schyns, P. G., & Oliva, A. From blobs to boundary edges. Psychological Science 5(4):195–200, 1994. doi:10.1111/j.1467-9280.1994.tb00500.x
32. Oliva, A., Torralba, A., & Schyns, P. G. Hybrid images. ACM TOG 25(3):527–532, 2006. doi:10.1145/1141911.1141919
33. Majaj, N. J., Pelli, D. G., Kurshan, P., & Palomares, M. The role of spatial frequency channels in letter identification. Vision Research 42(9):1165–1184, 2002. doi:10.1016/S0042-6989(02)00045-7
34. Wichmann & Hill. The psychometric function I/II. Perception & Psychophysics 63(8), 2001；Schütt et al. psignifit 4. Vision Research 122:105–123, 2016. doi:10.1016/j.visres.2016.02.002
35. Geirhos, Meding, Wichmann. Beyond accuracy: error consistency. NeurIPS 2020. arXiv:2006.16736
36. Funke et al. Five points to check when comparing visual perception in humans and machines. JoV 21(3):16, 2021；Firestone. Performance vs. competence in human–machine comparisons. PNAS 117(43), 2020
37. Karamcheti et al. Prismatic VLMs. ICML 2024. arXiv:2402.07865
38. Tong et al. Eyes Wide Shut? (MMVP). CVPR 2024. arXiv:2401.06209
39. Wolff et al. Low-Pass Filtering Improves Behavioral Alignment of Vision Models. arXiv:2602.13859
40. Cui et al. HAFI-VLM. arXiv:2608.02124
41. Kato & He. Systematic image perturbations reveal persistent gaps between human and machine vision. iScience 29(10):117370, 2026
42. Li, Joo, Yeatman, Reinecke. Virtual chinrest. Scientific Reports 10:904, 2020. doi:10.1038/s41598-019-57204-1
43. Qin et al. Patch-based negative augmentation. NeurIPS 2022. arXiv:2110.07858
44. Chew et al. Is CLIP Cross-Eyed? COLM 2026. arXiv:2604.05971
45. Zhang, Rao, Agrawala. ControlNet. ICCV 2023. arXiv:2302.05543；monster-labs QR Code Monster
46. Geng, Park, Owens. Factorized Diffusion. ECCV 2024. arXiv:2404.11615
47. Boger & Firestone. Visual anagrams reveal high-level effects with 'identical' stimuli. Current Biology 35, 2025. doi:10.1016/j.cub.2025.08.036
48. Athreya & Malladi. More Accurate, Less Human: Gestalt Grouping in Vision Models. arXiv:2608.10195
49. Biscione et al. MindSet: Vision. A toolbox for testing DNNs on key psychological experiments. arXiv:2404.05290
50. Sun et al. Do VLMs Perceive or Recall? Probing Visual Perception vs. Memory with Classic Visual Illusions (VI-Probe). CVPR 2026. arXiv:2601.22150
51. Park et al. Contamination Detection for VLMs via Multi-Modal Semantic Perturbations. ICLR 2026. arXiv:2511.03774
52. Jacob, Pramod, Katti, Arun. Qualitative similarities and differences in visual object representations between brains and deep networks. Nature Communications 12:1872, 2021. doi:10.1038/s41467-021-22078-3

> **2 页提案建议只保留约 15 篇**：[1][2][3][5][6][7][9][10][17][20][21][23][26][30][33][34]。其中 [10][25] 只见到二手摘要或摘要，引用前需再确认。
