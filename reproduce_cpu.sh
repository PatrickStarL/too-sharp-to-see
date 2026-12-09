#!/usr/bin/env bash
# Rerun every analysis that works from the committed results (no GPU, no generated images) and check that the
# committed reports and tables are still what the code produces.
#
#   ./reproduce_cpu.sh                 run everything, then fail if a committed .txt / .csv output changed
#   ./reproduce_cpu.sh --keep-figures  also keep the redrawn figures (by default they are restored: PNG bytes
#                                      depend on the matplotlib version and fonts, so they are not compared)
#
# Takes about 6 minutes on a laptop CPU. Needs the CPU packages of requirements.txt (no torch). Run from anywhere
# in the repository.
set -euo pipefail
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$ROOT"
KEEP_FIGURES=0
[[ "${1:-}" == "--keep-figures" ]] && KEEP_FIGURES=1

# Committed outputs that the code can only rebuild in part without data/ (they keep sections computed from the
# images or from pilot runs that are no longer in the repository). They are restored after the run, not compared.
EXPECTED_PARTIAL=(
  f2/out/qsc/report_1024.txt      # the 768 px pilot comparison needs out/land2-qsc768_sdxl/ (removed)
)

if [[ -n "$(git status --porcelain -- f1/out f2/out)" ]]; then
  echo "f1/out or f2/out has uncommitted changes; commit or stash them first" >&2
  exit 2
fi

step() { echo; echo "== $*"; }
run() { step "$*"; ( "$@" ) > /dev/null; }

cd "$ROOT/f2"
run python squint_stats.py                              # E4b, detail, E5, without calibration
run python eval_tokens.py analyze land2-qsc1024_sdxl    # E3
run python qs_scale.py analyze                          # E4, 2B
run python qs_scale.py analyze --vlm qwen25vl3b         # E4, 3B
run python eval_views.py analyze                        # E9
run python eval_views.py fig
run python eval_detect.py analyze land2-qsc1024_sdxl    # E10
run python eval_detect.py analyze curated_gpt
run python eval_api.py analyze
run python curated.py pairs curated_gpt                 # E8 paired differences
run python eval_icons.py analyze                        # E7
run python probe_layers.py fig                          # E11
run python probe_layers.py gap
run python make_figs.py
cd "$ROOT/f1"
run python snr_2x2.py                                   # E2b
run python efficiency_2x2.py                            # E2c
cd "$ROOT"

git checkout -- "${EXPECTED_PARTIAL[@]}"
if [[ $KEEP_FIGURES == 0 ]]; then
  git checkout -- $(git ls-files -m -- '*.png' '*.jpg') 2>/dev/null || true
  git clean -q -f -- '*.png' '*.jpg'
fi

step "result"
changed=$(git status --porcelain -- f1/out f2/out | grep -E '\.(txt|csv)$' || true)
if [[ -n "$changed" ]]; then
  echo "These committed outputs differ from what the code produces now:"
  echo "$changed"
  git --no-pager diff --stat -- f1/out f2/out
  exit 1
fi
echo "All committed reports and tables match the code."
