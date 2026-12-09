#!/bin/bash
# On AWS: photo 2x2, token count x detail (f2/eval_tokens.py), Qwen2-VL-2B then Qwen2.5-VL-3B.
#   bash run_e2.sh [NAME ...]    method folders (default land2-qsc1024_sdxl; must already be in data/f2/)
# Each model: clean-letter check at all 5 views, then 5 views per image (about 20 min per model for 1,400 images).
# Every exit path prints a "sync window" line, waits 5 minutes for the local rsync, then shuts down.
set -uo pipefail
NAMES=${@:-land2-qsc1024_sdxl}
source "${VENV:-/opt/pytorch}/bin/activate"   # VENV: the Python environment (AWS Deep Learning AMI default)
export HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1
cd "${REPO_ROOT:-$HOME/too-sharp-to-see}/f2"   # REPO_ROOT: where the repository was copied
stamp() { date -u '+%F %T'; }
end() { echo "=== $1 end (5-min sync window) $(stamp)"; sleep 300; sudo shutdown -h +5; }
trap 'end INTERRUPTED; exit 1' INT TERM

echo "=== start e2 $NAMES $(stamp)"
for m in 2b 3b; do
  python eval_tokens.py --model $m --sanity $NAMES || { end FAILED-$m; exit 1; }
  echo "=== $m done $(stamp)"
done
python eval_tokens.py analyze ${NAMES%% *} || true
echo "ALL DONE $(stamp)"
end ALL
