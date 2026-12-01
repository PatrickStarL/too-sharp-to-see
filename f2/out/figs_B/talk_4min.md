# squintVLM: 4-minute talk (draft, 11-30)

About 560 words, at roughly 140 words per minute. Times in brackets are targets.

## Slide 1. Something odd [0:00-0:30]
*Opening image: a graded-set scene at level 3-4 (C picks it).*

Here is a forest. There is a large letter hidden in it. Try squinting.

Squinting is the trick in our title. Vision-language models miss letters like this one. On HC-Bench, a public set of hidden letters and objects, Qwen2-VL-2B gets 0.32 on hidden letters at full size. Shrink the image and scale it back up, and it reaches up to 0.89. Same model, same question, a blurrier picture. Why does that help?

## Slide 2. It can read [0:30-0:45]
*Clean-letter examples.*

First, the model can read. On clean black letters it gets 30 out of 30 in every view we use, even with only 16 visual tokens. The trouble starts when the letter sits inside texture.

## Slide 3. Fewer tokens, or less detail? [0:45-1:30]
*Figures: `e2_2x2_f1_bare.png`, `e3_2x2_photo_bare.png`.*

Shrinking does two things at once. It removes fine detail, and it can cut the number of visual tokens. We separate the two in a 2-by-2 design.

On procedural noise letters, with a ten-way choice, chance is 0.10, and we use 100 images per cell. For 2B, removing detail alone raises accuracy from 0.26 to 0.72. Cutting tokens alone gives 0.39. Doing both gives 0.89. 3B needs both: 0.18 and 0.10 for each change alone, 1.00 with both.

On generated scenes, all three models gain mainly from removing detail, and the token count matters little. So detail is the main factor, but tokens are not irrelevant.

## Slide 4. Does it hold up? [1:30-2:30]
*Figures: `e4_curves_bare.png`, `e4b_thresholds_bare.png`, `e5_same_background_bare.png`.*

To test this at scale, we generated 200 scenes from photo captions, each with a hidden letter at six strengths. Each question is a four-way choice, so chance is 0.25, and we correct for each model's bias toward certain letters.

In the 32-pixel view, 2B climbs from chance to 0.90. At full size it peaks at 0.62. We define the threshold as the level where accuracy reaches 0.625. In the 32-pixel view it drops to between level 3.7 and 4.9 for all three models, including 7B. At full size it is about level 6 or beyond.

One concern is that this set redraws the whole scene at each level. So we also painted the letter onto one fixed base image, where only the letter changes. The 32-pixel view still wins: at level 3, 0.51 at full size against 0.89 at 32 pixels.

## Slide 5. The twist [2:30-3:25]
*Figures: `e6_pairs_bare.png`, `e6_rq3_bare.png`.*

What if the letter is not painted on, but made of objects: a river shaped like an S, or a lake shaped like a T?

We took 166 pairs that share the scene, the letter and the seed, and carry nearly the same letter signal in the pixels. A simple pixel template matcher reads every one of these letters in every view, so the information is in the image.

With the letter painted on, the 32-pixel view gives 0.93 for 2B and 0.86 for 3B. With the letter disguised as objects, it gives 0.46 and 0.59. Squinting still helps the disguised letters: 3B goes from 0.32 to 0.59. But the gap does not close, and 7B shows the same gap.

## Slide 6. Takeaways [3:25-4:00]

To sum up: these models can read the letter, and the pixels contain it. Fine texture hides the large shape, and removing detail reveals it. When the shape is built from objects, removing detail helps but is not enough.

Our limits: all images are generated, and we tested only Qwen models, which use two distinct vision encoders. Next, we will probe where in the network the letter gets lost, and test a model outside the Qwen family. Thank you.
