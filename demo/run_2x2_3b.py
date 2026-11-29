"""run_2x2.py with Qwen2.5-VL-3B-Instruct (run_2x2.py is not edited): same stimuli, conditions and scoring.
  python run_2x2_3b.py --seeds 10 --out out/2x2_n100_3b
The processor bounds (56x56 to 448x448) give 256 tokens at 448 px and 16 at 112 px for this model too."""
import matplotlib.axes
from transformers import Qwen2_5_VLForConditionalGeneration

import run_2x2

run_2x2.MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
run_2x2.Qwen2VLForConditionalGeneration = Qwen2_5_VLForConditionalGeneration   # looked up by run_2x2.Scorer

_set = matplotlib.axes.Axes.set


def _set_title_3b(self, **kw):   # run_2x2's figure title names the 2B model
    if "title" in kw:
        kw["title"] = kw["title"].replace("Qwen2-VL-2B", "Qwen2.5-VL-3B")
    return _set(self, **kw)


matplotlib.axes.Axes.set = _set_title_3b
run_2x2.main()
