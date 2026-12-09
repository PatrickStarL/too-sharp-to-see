#!/bin/bash
# Part 2 (2026-11-30): eval_views.py (frequency views) with 2B, 3B, 7B, one model at a time, after part 1.
# Ends with a 10-minute sync window, then shuts the machine down.
set -uo pipefail
touch $HOME/part2.started
source "${VENV:-/opt/pytorch}/bin/activate"   # VENV: the Python environment (AWS Deep Learning AMI default)
export HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1
stamp() { date -u '+%F %T'; }
end() { echo "=== part2 $1 (10-min sync window) $(stamp)"; sleep 600; sudo shutdown -h +1; }
trap 'end INTERRUPTED; exit 1' INT TERM
step() { local n=$1; shift; echo "=== $n start $(stamp)"; if "$@"; then echo "=== $n done $(stamp)"; else echo "=== $n FAILED $(stamp)"; fi; }
echo "=== part2 waiting for part 1 $(stamp)"
while [ ! -f $HOME/part1.done ]; do sleep 30; done
cd "${REPO_ROOT:-$HOME/too-sharp-to-see}/f2"   # REPO_ROOT: where the repository was copied
step views-2B python eval_views.py run --model 2b --sanity
step views-3B python eval_views.py run --model 3b --sanity
step views-7B python eval_views.py run --model 7b --sanity
python eval_views.py analyze || true
echo "=== part2 ALL DONE $(stamp)"
end ALL
