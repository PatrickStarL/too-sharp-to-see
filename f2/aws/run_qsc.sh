#!/bin/bash
# On AWS: F2 graded ControlNet set (f2/qs_scale.py).
#   bash run_qsc.sh [PX] [3b]      PX = SDXL generation size (default 1024); "3b" adds the Qwen2.5-VL-3B
#                                  clean-letter check and evaluation (this set + the formal painted/redrawn pair)
# Stage 1 = 40-base pilot (generate, Qwen2-VL-2B, scores); stage 2 = the other 160 bases.
# Every exit path prints a "sync window" line, waits 5 minutes for the local rsync, then shuts down.
set -uo pipefail
PX=${1:-1024}
WITH=${2:-}
source "${VENV:-/opt/pytorch}/bin/activate"   # VENV: the Python environment (AWS Deep Learning AMI default)
export HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1
cd "${REPO_ROOT:-$HOME/too-sharp-to-see}/f2"   # REPO_ROOT: where the repository was copied
stamp() { date -u '+%F %T'; }
end() { echo "=== $1 end (5-min sync window) $(stamp)"; sleep 300; sudo shutdown -h +5; }
trap 'end INTERRUPTED; exit 1' INT TERM

echo "=== start px=$PX $WITH $(stamp)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python qs_scale.py run --px $PX --limit 40 || { end FAILED-STAGE1; exit 1; }
echo "=== STAGE1 done $(stamp)"
python qs_scale.py run --px $PX || { end FAILED-STAGE2; exit 1; }
echo "=== STAGE2 done $(stamp)"
if [ "$WITH" = "3b" ]; then
  python eval_3b.py --sanity land2-qsc${PX}_sdxl formal-paint_sd15 formal-i2i0.7_sd15 || { end FAILED-3B; exit 1; }
  echo "=== 3B done $(stamp)"
fi
echo "ALL DONE $(stamp)"
end ALL
