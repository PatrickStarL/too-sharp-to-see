"""eval_f2.py with Qwen2-VL-7B-Instruct instead of 2B: same prompt, options and views; writes eval_qwen2vl7b.csv.
The 7B weights (16 GB) are loaded straight onto the GPU, because the AWS box has only 16 GB of RAM."""
import functools

import eval_f2
from transformers import Qwen2VLForConditionalGeneration

eval_f2.MODEL, eval_f2.TAG = "Qwen/Qwen2-VL-7B-Instruct", "qwen2vl7b"
_load = Qwen2VLForConditionalGeneration.from_pretrained.__func__
Qwen2VLForConditionalGeneration.from_pretrained = classmethod(
    functools.partial(lambda load, cls, *a, **k: load(cls, *a, device_map="cuda", **k), _load))
eval_f2.main()
