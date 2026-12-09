#!/bin/bash
# Part 1 (2026-11-30): E8 curated set with 2B, 3B, 7B; formal paint / disguised sets with 7B.
# No shutdown here: part 2 (eval_views.py) follows. Watchdog: if part 2 has not started 90 min after
# part 1 ends, the machine shuts down.
set -uo pipefail
source "${VENV:-/opt/pytorch}/bin/activate"   # VENV: the Python environment (AWS Deep Learning AMI default)
export HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1
stamp() { date -u '+%F %T'; }
step() { local n=$1; shift; echo "=== $n start $(stamp)"; if "$@"; then echo "=== $n done $(stamp)"; else echo "=== $n FAILED $(stamp)"; fi; }
cd "${REPO_ROOT:-$HOME/too-sharp-to-see}/f2"   # REPO_ROOT: where the repository was copied
echo "=== part1 start $(stamp)"; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
step cur-2B python eval_f2.py curated_gpt
step cur-3B python eval_3b.py curated_gpt
step 7B-cur-formal python eval_7b.py curated_gpt formal-paint_sd15 formal-i2i0.7_sd15
python curated.py analyze curated_gpt || true
echo "=== part1 ALL DONE $(stamp)"
touch $HOME/part1.done
( sleep 5400; if [ ! -f $HOME/part2.started ]; then echo "=== watchdog: no part 2, shutting down $(stamp)"; sudo shutdown -h now; fi ) &
