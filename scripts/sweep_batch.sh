#!/usr/bin/env bash
# Batch sweep: FP16 vs. INT8 (minmax, TensorRT picks per-layer precision) at batch 1/4/16/32.
# Shows when INT8's ~2x math throughput turns into speed (batch 1 is overhead / under-fill bound).
#
# Requires: CUDA_VISIBLE_DEVICES (one GPU), EDGE_YOLO_DATA, EDGE_YOLO_ENGINES, edge-yolo env on PATH,
# the batch-1 INT8 minmax calibration cache (reused: scales are per tensor name).
# Usage: scripts/sweep_batch.sh [batches...]     (default: 1 4 16 32)
# Results: results/batch/bench.csv (run_benchmark rows; latency = one batch, throughput = images/s)
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?}" "${EDGE_YOLO_DATA:?}" "${EDGE_YOLO_ENGINES:?}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
BATCHES=("${@:-1 4 16 32}"); read -r -a BATCHES <<< "${BATCHES[*]}"
TAG=$(python -c "import sys; sys.path.insert(0,'scripts'); import common, torch; print(common.gpu_tag(torch.cuda.get_device_name(0)))")
CALIB="$EDGE_YOLO_ENGINES/yolo11n_640_int8_minmax_${TAG}.calib.cache"
[ -f "$CALIB" ] || { echo "missing $CALIB (build the batch-1 int8 minmax engine first)"; exit 2; }
OUT=results/batch/bench.csv
mkdir -p results/batch

for b in "${BATCHES[@]}"; do
  stem=yolo11n_640; [ "$b" -gt 1 ] && stem="yolo11n_640_b$b"
  onnx="$EDGE_YOLO_DATA/models/$stem.onnx"
  [ -f "$onnx" ] || python scripts/export_onnx.py --batch "$b" > /dev/null
  for p in fp16 int8_minmax; do
    eng="$EDGE_YOLO_ENGINES/${stem}_${p}_${TAG}.engine"
    if [ ! -f "$eng" ]; then
      if [ "$p" = fp16 ]; then python scripts/build_engine.py --onnx "$onnx" --precision fp16 > /dev/null
      else python scripts/build_engine.py --onnx "$onnx" --precision int8 --calib minmax --calib-cache "$CALIB" > /dev/null; fi
    fi
    echo "b$b $p: $(python scripts/run_benchmark.py --backend trt --model "$eng" --variant "b${b}_${p}" --no-plot \
      --csv "$OUT" --note "batch sweep" | grep -E "median_ms|throughput" | awk '{print $1"="$2}' | tr '\n' ' ')"
  done
done
