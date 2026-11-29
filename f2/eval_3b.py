"""eval_f2.py with Qwen2.5-VL-3B-Instruct: same prompt, options and views (448 px, 256 visual tokens);
writes eval_qwen25vl3b.csv (and sanity_qwen25vl3b.txt with --sanity). eval_f2.py itself is not edited.
  python eval_3b.py --sanity                  clean letters; must reach >= 95%
  python eval_3b.py land2-qsc768_sdxl [...]   any method folders
"""
from transformers import Qwen2_5_VLForConditionalGeneration

import eval_f2

eval_f2.MODEL, eval_f2.TAG = "Qwen/Qwen2.5-VL-3B-Instruct", "qwen25vl3b"
eval_f2.Qwen2VLForConditionalGeneration = Qwen2_5_VLForConditionalGeneration   # looked up by eval_f2.Qwen
eval_f2.main()
