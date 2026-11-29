#!/bin/bash
# On AWS: runs for the presentation, one model at a time.
#   c  curated set (E8+): Qwen2-VL-2B, Qwen2.5-VL-3B, Qwen2-VL-7B, native and 32 px
#        needs data/f2/$CUR (made locally with `python curated.py prep <folder>`, then rsynced); skipped if absent
#        -> f2/out/$CUR/eval_{qwen2vl2b,qwen25vl3b,qwen2vl7b}.csv
#   w  F1 2x2, Qwen2.5-VL-3B: window attention vs whole-image attention, 448/224/112 px   (demo/run_2x2_window.py)
#        -> demo/out/2x2_window_3b/
#   g  graded set, Qwen2.5-VL-3B with whole-image attention in all layers, native and 32 px  (f2/eval_global.py)
#        -> f2/out/land2-qsc1024_sdxl/eval_qwen25vl3b_glob.csv, f2/out/sanity_qwen25vl3b_glob.txt
#   h  HC-Bench with Qwen2.5-VL-3B (E0+)                                                    (demo/run_hcbench_3b.py)
#        -> demo/out/hcbench_3b/
#   bash run_more.sh [STEP ...]    default: c w g h (about 45 minutes). CUR=<folder> to change the curated set name.
# A failed step is logged and the next one runs. Ends with a "sync window" line, waits 5 minutes for the local
# rsync, then shuts down.
set -uo pipefail
STEPS=${@:-c w g h}
CUR=${CUR:-curated_gpt}
source /opt/pytorch/bin/activate
export HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1
R=$HOME/squintVLM
stamp() { date -u '+%F %T'; }
end() { echo "=== $1 end (5-min sync window) $(stamp)"; sleep 300; sudo shutdown -h +5; }
trap 'end INTERRUPTED; exit 1' INT TERM
step() { local n=$1; shift; echo "=== $n start $(stamp)"; if "$@"; then echo "=== $n done $(stamp)"; else echo "=== $n FAILED $(stamp)"; fi; }

echo "=== start more: $STEPS (curated set: $CUR) $(stamp)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
for s in $STEPS; do
  case $s in
    c) if [ -f $R/data/f2/$CUR/meta.csv ]; then
         cd $R/f2
         step cur-2B python eval_f2.py $CUR
         step cur-3B python eval_3b.py $CUR
         step cur-7B python eval_7b.py $CUR
         python curated.py analyze $CUR || true
       else
         echo "=== cur skipped: no $R/data/f2/$CUR/meta.csv"
       fi ;;
    w) cd $R/demo && step win-3B python run_2x2_window.py --seeds 10 --out out/2x2_window_3b ;;
    g) cd $R/f2 && step glob-3B python eval_global.py --sanity land2-qsc1024_sdxl ;;
    h) cd $R/demo && step hc-3B bash -c "python -c \"from huggingface_hub import snapshot_download as s; \
s('JohnnyZeppelin/HC-Bench', repo_type='dataset')\" > /dev/null && python run_hcbench_3b.py" ;;
    *) echo "unknown step $s" ;;
  esac
done
echo "ALL DONE $(stamp)"
end ALL
