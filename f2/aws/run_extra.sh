#!/bin/bash
# On AWS: extra runs for the presentation, one model at a time.
#   1  F1 2x2 with 100 images per cell, Qwen2-VL-2B  (f1/run_2x2.py --seeds 10)       -> f1/out/2x2_n100/
#   2  the same with Qwen2.5-VL-3B                    (f1/run_2x2_3b.py --seeds 10)    -> f1/out/2x2_n100_3b/
#   3  Qwen2-VL-7B on the graded set, all 5 views     (f2/eval_tokens.py --model 7b)     -> f2/out/land2-qsc1024_sdxl/eval_qwen2vl7b_e2.csv
#   bash run_extra.sh [STEP ...]    default: 1 2 3 (about 1 hour). A failed step is logged and the next one runs.
# Ends with a "sync window" line, waits 5 minutes for the local rsync, then shuts down.
set -uo pipefail
STEPS=${@:-1 2 3}
source "${VENV:-/opt/pytorch}/bin/activate"   # VENV: the Python environment (AWS Deep Learning AMI default)
export HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1
R=${REPO_ROOT:-$HOME/too-sharp-to-see}   # REPO_ROOT: where the repository was copied
stamp() { date -u '+%F %T'; }
end() { echo "=== $1 end (5-min sync window) $(stamp)"; sleep 300; sudo shutdown -h +5; }
trap 'end INTERRUPTED; exit 1' INT TERM
step() { local n=$1; shift; echo "=== $n start $(stamp)"; if "$@"; then echo "=== $n done $(stamp)"; else echo "=== $n FAILED $(stamp)"; fi; }

echo "=== start extra: $STEPS $(stamp)"
for s in $STEPS; do
  case $s in
    1) cd $R/f1 && step F1-2B python run_2x2.py --seeds 10 --out out/2x2_n100 ;;
    2) cd $R/f1 && step F1-3B python run_2x2_3b.py --seeds 10 --out out/2x2_n100_3b ;;
    3) cd $R/f2 && step 7B-e2 python eval_tokens.py --model 7b --sanity land2-qsc1024_sdxl ;;
    *) echo "unknown step $s" ;;
  esac
done
cd $R/f2 && python eval_tokens.py analyze land2-qsc1024_sdxl > /dev/null 2>&1 || true
echo "ALL DONE $(stamp)"
end ALL
