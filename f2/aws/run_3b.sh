#!/bin/bash
# On AWS, after run_qsc.sh: Qwen2.5-VL-3B clean-letter check, then the graded set and the formal pair.
#   bash run_3b.sh [PX]     PX = which graded set (land2-qsc<PX>_sdxl, default 1024)
# Ends with a 5-min sync window and auto-shutdown.
set -uo pipefail
PX=${1:-1024}
source "${VENV:-/opt/pytorch}/bin/activate"   # VENV: the Python environment (AWS Deep Learning AMI default)
export HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1
cd "${REPO_ROOT:-$HOME/too-sharp-to-see}/f2"   # REPO_ROOT: where the repository was copied
stamp() { date -u '+%F %T'; }
end() { echo "=== $1 end (5-min sync window) $(stamp)"; sleep 300; sudo shutdown -h +5; }
trap 'end INTERRUPTED; exit 1' INT TERM

echo "=== start 3B $(stamp)"
python eval_3b.py --sanity land2-qsc${PX}_sdxl formal-paint_sd15 formal-i2i0.7_sd15 || { end FAILED-3B; exit 1; }
echo "ALL DONE 3B $(stamp)"
end ALL
