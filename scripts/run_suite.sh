#!/usr/bin/env bash
# Full measurement suite on one GPU: build engines -> COCO mAP -> latency benchmarks.
#
# Requires: CUDA_VISIBLE_DEVICES (one GPU), EDGE_YOLO_DATA, EDGE_YOLO_ENGINES (per-node local disk),
# the edge-yolo conda env on PATH, and the ONNX model already in $EDGE_YOLO_DATA/models/.
# Stops if the GPU is busy before any step (run_benchmark also checks by itself).
#
# Usage: scripts/run_suite.sh "<note for CSV rows>" [variants...]
#   variants default: fp32 fp16 int8_entropy int8_minmax
set -euo pipefail
cd "$(dirname "$0")/.."

NOTE="${1:?usage: run_suite.sh <note> [variants...]}"; shift
VARIANTS=("${@:-fp32 fp16 int8_entropy int8_minmax}")
read -r -a VARIANTS <<< "${VARIANTS[*]}"
: "${CUDA_VISIBLE_DEVICES:?}" "${EDGE_YOLO_DATA:?}" "${EDGE_YOLO_ENGINES:?}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

require_idle() {
  local n
  n=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader | wc -l)
  if [ "$n" != 0 ]; then echo "GPU $CUDA_VISIBLE_DEVICES busy before: $1 -> stopping"; exit 3; fi
}

TAG=$(python -c "import sys; sys.path.insert(0,'scripts'); import common, torch; print(common.gpu_tag(torch.cuda.get_device_name(0)))")
echo "== suite on $TAG, commit $(git rev-parse --short HEAD), variants: ${VARIANTS[*]}"

engine() { echo "$EDGE_YOLO_ENGINES/yolo11n_640_$1_$TAG.engine"; }

# Build + evaluate one variant at a time, so the first variant's mAP is available early.
for v in "${VARIANTS[@]}"; do
  require_idle "build $v"
  if [[ $v == int8_* ]]; then
    python scripts/build_engine.py --precision int8 --calib "${v#int8_}"
  else
    python scripts/build_engine.py --precision "$v"
  fi
  require_idle "eval $v"
  python scripts/eval_coco.py --backend trt --model "$(engine "$v")" --precision "${v%%_*}" --note "$NOTE"
done

for p in fp32 fp16; do
  python scripts/run_benchmark.py --backend pytorch --precision "$p" --note "$NOTE"
done
for v in "${VARIANTS[@]}"; do
  python scripts/run_benchmark.py --backend trt --model "$(engine "$v")" --note "$NOTE"
done
echo "== suite done"
