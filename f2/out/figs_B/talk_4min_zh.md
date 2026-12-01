# squintVLM 4 分钟讲稿：中英对照（11-30 草稿）

每段先英文（上台讲的），再中文（帮助理解，不用背）。英文原稿是 `talk_4min.md`，两份要一起改。

## 第 1 页 · 怪事 [0:00-0:30]
*开场图：分级集第 3–4 档的一张图（C 来挑）。*

> Here is a forest. There is a large letter hidden in it. Try squinting.

这是一片森林，里面藏着一个大字母。大家眯眼看看。

> Squinting is the trick in our title. Vision-language models miss letters like this one. On HC-Bench, a public set of hidden letters and objects, Qwen2-VL-2B gets 0.32 on hidden letters at full size. Shrink the image and scale it back up, and it reaches up to 0.89. Same model, same question, a blurrier picture. Why does that help?

眯眼就是题目里说的办法。视觉语言模型看不出这种字母。HC-Bench 是一个公开的藏字母、藏物体测试集。Qwen2-VL-2B 看原图，藏字母只有 0.32。把图缩小再放大回去，最高到 0.89。模型和问题都没变，只是图更模糊了。为什么这样反而有用？

## 第 2 页 · 它认识字 [0:30-0:45]
*干净字母的例子。*

> First, the model can read. On clean black letters it gets 30 out of 30 in every view we use, even with only 16 visual tokens. The trouble starts when the letter sits inside texture.

先说明：模型是认识字母的。白底黑字的字母，我们用的每种视图它都是 30 题全对，只给 16 个 token 也一样。问题出在字母藏进纹理以后。

## 第 3 页 · token 少了，还是细节少了 [0:45-1:30]
*图：`e2_2x2_f1_bare.png`、`e3_2x2_photo_bare.png`。*

> Shrinking does two things at once. It removes fine detail, and it can cut the number of visual tokens. We separate the two in a 2-by-2 design.

缩小同时做了两件事：去掉细节，还可能减少视觉 token。我们用 2×2 设计把两者分开。

> On procedural noise letters, with a ten-way choice, chance is 0.10, and we use 100 images per cell. For 2B, removing detail alone raises accuracy from 0.26 to 0.72. Cutting tokens alone gives 0.39. Doing both gives 0.89. 3B needs both: 0.18 and 0.10 for each change alone, 1.00 with both.

先看程序生成的噪声字母。这组是十选一，随机是 0.10，每格 100 张。2B 只去细节，从 0.26 升到 0.72；只减 token 是 0.39；两个都做是 0.89。3B 必须两个都做：单做一个分别是 0.18 和 0.10，两个都做是 1.00。

> On generated scenes, all three models gain mainly from removing detail, and the token count matters little. So detail is the main factor, but tokens are not irrelevant.

在生成的风景图上，三个模型都主要靠去掉细节，token 数影响很小。所以细节是主要原因，但 token 也不是完全没用。

## 第 4 页 · 换数据还成立吗 [1:30-2:30]
*图：`e4_curves_bare.png`、`e4b_thresholds_bare.png`、`e5_same_background_bare.png`。*

> To test this at scale, we generated 200 scenes from photo captions, each with a hidden letter at six strengths. Each question is a four-way choice, so chance is 0.25, and we correct for each model's bias toward certain letters.

为了大规模验证，我们按照片的文字描述生成了 200 个场景，每个场景藏一个字母，分 6 档强度。每题四选一，随机是 0.25。我们还扣掉了模型对某些字母的偏好。

> In the 32-pixel view, 2B climbs from chance to 0.90. At full size it peaks at 0.62. We define the threshold as the level where accuracy reaches 0.625. In the 32-pixel view it drops to between level 3.7 and 4.9 for all three models, including 7B. At full size it is about level 6 or beyond.

32px 视图下，2B 从随机水平一直升到 0.90；看原图最高只有 0.62。我们把准确率到 0.625 的档位叫"门槛"。32px 下，三个模型（包括 7B）的门槛都降到第 3.7 到 4.9 档；看原图要第 6 档左右，或者到第 6 档还没达到。

> One concern is that this set redraws the whole scene at each level. So we also painted the letter onto one fixed base image, where only the letter changes. The 32-pixel view still wins: at level 3, 0.51 at full size against 0.89 at 32 pixels.

有人会担心：这套图每档都会重画整张图。所以我们又把字母画在一张固定的底图上，只有字母在变。32px 照样更好：第 3 档，原图 0.51，32px 0.89。

## 第 5 页 · 反转 [2:30-3:25]
*图：`e6_pairs_bare.png`、`e6_rq3_bare.png`。*

> What if the letter is not painted on, but made of objects: a river shaped like an S, or a lake shaped like a T?

如果字母不是画上去的，而是由物体组成的呢？比如一条弯成 S 的河，或者一片 T 形的湖。

> We took 166 pairs that share the scene, the letter and the seed, and carry nearly the same letter signal in the pixels. A simple pixel template matcher reads every one of these letters in every view, so the information is in the image.

我们取了 166 对图。每对的场景、字母、种子都相同，像素里的字母信号也几乎一样强。一个简单的像素模板匹配程序，在每种视图下都能读出这些字母。所以字母的信息就在图里。

> With the letter painted on, the 32-pixel view gives 0.93 for 2B and 0.86 for 3B. With the letter disguised as objects, it gives 0.46 and 0.59. Squinting still helps the disguised letters: 3B goes from 0.32 to 0.59. But the gap does not close, and 7B shows the same gap.

字母画上去时，32px 下 2B 是 0.93，3B 是 0.86。字母藏成物体时，只有 0.46 和 0.59。缩小对藏成物体的字母仍然有帮助，3B 从 0.32 升到 0.59。但差距补不上，7B 也一样。

## 第 6 页 · 结论 [3:25-4:00]

> To sum up: these models can read the letter, and the pixels contain it. Fine texture hides the large shape, and removing detail reveals it. When the shape is built from objects, removing detail helps but is not enough.

总结一下：模型认识字母，像素里也有字母。细小的纹理把大的形状盖住了，去掉细节，形状就出来了。当形状是由物体组成的，去掉细节有帮助，但不够。

> Our limits: all images are generated, and we tested only Qwen models, which use two distinct vision encoders. Next, we will probe where in the network the letter gets lost, and test a model outside the Qwen family. Thank you.

局限：所有图都是生成的；我们只测了 Qwen 系列，它们实际上只有两种视觉编码器。下一步，我们会查字母信息在网络哪一层丢掉，并测一个非 Qwen 的模型。谢谢大家。
