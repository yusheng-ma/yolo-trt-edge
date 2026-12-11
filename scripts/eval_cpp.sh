#!/usr/bin/env bash
# COCO val2017 mAP of a TensorRT engine through the C++ runtime (cpp/build/edge_infer),
# scored by the same pycocotools script as every other variant (eval_coco.py --backend dets-csv).
#
# Requires: CUDA_VISIBLE_DEVICES (one GPU), EDGE_YOLO_DATA, edge-yolo env on PATH, cpp/build built.
# Usage: scripts/eval_cpp.sh <engine> <out.csv> "<note>" [--limit N]
# Extra edge_infer flags via EDGE_INFER_ARGS, e.g. EDGE_INFER_ARGS="--post gpu" (variant name gets a suffix).
set -euo pipefail
cd "$(dirname "$0")/.."
ENGINE="${1:?usage: eval_cpp.sh <engine> <out.csv> <note> [--limit N]}"; OUT="${2:?}"; NOTE="${3:?}"; shift 3
: "${CUDA_VISIBLE_DEVICES:?}" "${EDGE_YOLO_DATA:?}"
LIMIT=0; [ "${1:-}" = "--limit" ] && LIMIT="$2"
n=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader | wc -l)
[ "$n" = 0 ] || { echo "GPU $CUDA_VISIBLE_DEVICES busy -> stopping"; exit 3; }

stem=$(basename "$ENGINE" .engine)
SUFFIX=$(echo "${EDGE_INFER_ARGS:-}" | tr -d " -" )
[ -n "$SUFFIX" ] && stem="${stem}_${SUFFIX}"
LIST="$EDGE_YOLO_DATA/eval/val2017_list.txt"
DETS="$EDGE_YOLO_DATA/eval/cpp_${stem}_dets.csv"
mkdir -p "$EDGE_YOLO_DATA/eval"
python - "$LIST" "$LIMIT" <<'PY'
import json, sys
sys.path.insert(0, "scripts")
import common as C
ims = sorted(json.load(open(C.COCO_ANN))["images"], key=lambda i: i["id"])
ims = ims[: int(sys.argv[2])] if int(sys.argv[2]) else ims
open(sys.argv[1], "w").writelines(f"{i['id']} {C.COCO_IMAGES / i['file_name']}\n" for i in ims)
PY
t0=$(date +%s)
cpp/build/edge_infer --engine "$ENGINE" --list "$LIST" --out "$DETS" ${EDGE_INFER_ARGS:-}
echo "edge_infer: $(( $(date +%s) - t0 ))s"
GPU=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name --format=csv,noheader)
EXTRA=(); [ "$LIMIT" != 0 ] && EXTRA=(--limit "$LIMIT")
python scripts/eval_coco.py --backend dets-csv --model "$DETS" --variant "cpp_${stem}" --precision "$(
  [[ $stem == *fp16* ]] && echo fp16 || { [[ $stem == *fp32* ]] && echo fp32 || echo int8; })" \
  --device-name "$GPU" --csv "$OUT" --note "$NOTE" "${EXTRA[@]}"
