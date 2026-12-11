#!/usr/bin/env bash
# Full val2017 (5000) mAP for a list of existing engines, one at a time, on one idle GPU.
# Used to re-evaluate sweep engines whose subset mAP was too noisy.
#
# Requires: CUDA_VISIBLE_DEVICES (one GPU), EDGE_YOLO_DATA, EDGE_YOLO_ENGINES, edge-yolo env on PATH.
# Usage: scripts/eval_full.sh <out.csv> "<note>" <engine-stem>...   (stem = file name without .engine)
# Engines whose variant row is already in <out.csv> are skipped (safe to re-run after a stop).
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${1:?usage: eval_full.sh <out.csv> <note> <engine-stem>...}"; NOTE="${2:?}"; shift 2
: "${CUDA_VISIBLE_DEVICES:?}" "${EDGE_YOLO_DATA:?}" "${EDGE_YOLO_ENGINES:?}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

i=0
for stem in "$@"; do
  i=$((i + 1))
  if [ -f "$OUT" ] && grep -q ",trt_${stem}," "$OUT"; then echo "[$i/$#] $stem: already done"; continue; fi
  n=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader | wc -l)
  if [ "$n" != 0 ]; then echo "GPU $CUDA_VISIBLE_DEVICES busy before $stem -> stopping"; exit 3; fi
  t0=$(date +%s)
  python scripts/eval_coco.py --backend trt --model "$EDGE_YOLO_ENGINES/$stem.engine" \
    --precision "$([[ $stem == *_fp16_* ]] && echo fp16 || echo int8)" --csv "$OUT" --note "$NOTE"
  echo "[$i/$#] $stem done in $(( $(date +%s) - t0 ))s"
done
echo "== eval_full done"
