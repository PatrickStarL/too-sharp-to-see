#!/bin/bash
# Part 3 (2026-11-30): layer probes in Qwen2-VL-2B (probe_layers.py). Starts when part 2 has finished: stops
# part 2's tmux session (its sync-window sleep, so its shutdown never fires), runs a 3-image smoke test, then
# the full extraction and the CPU probes. Ends with a 15-minute sync window, then shuts the machine down.
set -uo pipefail
stamp() { date -u '+%F %T'; }
end() { echo "=== part3 $1 (15-min sync window) $(stamp)"; sleep 900; sudo shutdown -h +1; }
echo "=== part3 waiting for part 2 $(stamp)"
until grep -q "part2 ALL DONE\|part2 INTERRUPTED" $HOME/run_part2.log 2>/dev/null; do sleep 30; done
tmux kill-session -t p2 2>/dev/null; echo "=== part3 stopped part 2's session (no part-2 shutdown) $(stamp)"
trap 'end INTERRUPTED; exit 1' INT TERM
source "${VENV:-/opt/pytorch}/bin/activate"   # VENV: the Python environment (AWS Deep Learning AMI default)
export HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1
cd "${REPO_ROOT:-$HOME/too-sharp-to-see}/f2"   # REPO_ROOT: where the repository was copied
echo "=== smoke start $(stamp)"
if python probe_layers.py extract --sets structure --limit 3 && python - <<'PY'
import numpy as np
z = np.load("out/probe/feats/structure_native.npz", allow_pickle=True)
print({k: z[k].shape for k in z.files})
assert z["v_embed"].shape == (3, 16 * 1280) and z["l28"].shape == (3, 16 * 1536) and z["pixels"].shape == (3, 1024)
assert np.isfinite(z["l28"].astype(np.float32)).all()
PY
then
  echo "=== smoke OK $(stamp)"
  rm -f out/probe/feats/*.npz
  echo "=== extract start $(stamp)"
  python probe_layers.py extract && echo "=== extract done $(stamp)" || echo "=== extract FAILED $(stamp)"
  echo "=== probe start $(stamp)"
  python probe_layers.py probe && echo "=== probe done $(stamp)" || echo "=== probe FAILED $(stamp)"
else
  echo "=== smoke FAILED $(stamp)"
fi
echo "=== part3 ALL DONE $(stamp)"
end ALL
