"""run_hcbench.py with Qwen2.5-VL-3B-Instruct (run_hcbench.py is not edited): same items, options and views.
  python run_hcbench_3b.py                    # -> out/hcbench_3b/ (results_hcbench.csv, summary.json, hcbench.png)
run_hcbench.py reads HC-Bench from the Hugging Face cache only; download it once with
  python -c "from huggingface_hub import snapshot_download as s; s('JohnnyZeppelin/HC-Bench', repo_type='dataset')"
The processor bounds (56 x 56 to 448 x 448) give this model the same token counts as 2B.
"""
import builtins
import sys
from pathlib import Path

from transformers import Qwen2_5_VLForConditionalGeneration

import run_hcbench

run_hcbench.MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
run_hcbench.Qwen2VLForConditionalGeneration = Qwen2_5_VLForConditionalGeneration   # looked up by run_hcbench.Scorer
# its printed header names the 2B model
run_hcbench.print = lambda *a, **k: builtins.print(*(str(x).replace("Qwen2-VL-2B", "Qwen2.5-VL-3B") for x in a), **k)
if "--out" not in sys.argv:   # do not overwrite the 2B results in out/hcbench
    sys.argv += ["--out", str(Path(__file__).parent / "out" / "hcbench_3b")]
run_hcbench.main()
