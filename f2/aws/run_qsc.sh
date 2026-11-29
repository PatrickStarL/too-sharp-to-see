#!/bin/bash
# On AWS: F2 graded ControlNet set (f2/qs_scale.py) at 768 px.
# Stage 1 = 40-base pilot (generate, Qwen2-VL-2B, scores); stage 2 = the other 160 bases.
# Every exit path prints a "sync window" line, waits 5 minutes for the local rsync, then shuts down.
set -uo pipefail
source /opt/pytorch/bin/activate
export HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1
cd $HOME/squintVLM/f2
stamp() { date -u '+%F %T'; }
end() { echo "=== $1 end (5-min sync window) $(stamp)"; sleep 300; sudo shutdown -h +5; }
trap 'end INTERRUPTED; exit 1' INT TERM

echo "=== start $(stamp)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -g | head -2
python qs_scale.py run --px 768 --limit 40 || { end FAILED-STAGE1; exit 1; }
echo "=== STAGE1 done $(stamp)"
python qs_scale.py run --px 768 || { end FAILED-STAGE2; exit 1; }
echo "ALL DONE $(stamp)"
end ALL
