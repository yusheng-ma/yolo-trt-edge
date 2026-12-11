#!/usr/bin/env python3
"""ONNX -> Q/DQ ONNX with NVIDIA TensorRT Model Optimizer (ModelOpt) INT8 PTQ.

Runs in the separate env `edge-yolo-modelopt` (env/modelopt.yml); calibration on CPU only.
Input: the calibration array from dump_calib.py (same 512 train2017 images as the TensorRT
calibrators). Output: $EDGE_YOLO_DATA/models/<onnx stem>_mo_<method>.onnx, then
    build_engine.py --onnx <that> --precision int8 --calib qdq     (main env)

ORT uses every core by default, so cap it, e.g. `taskset -c 0-3`.

Example:
    taskset -c 0-3 python scripts/quantize_modelopt.py --method max
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("EDGE_YOLO_DATA", Path(__file__).resolve().parents[1] / "data"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", type=Path, default=DATA / "models/yolo11n_640.onnx")
    ap.add_argument("--calib", type=Path, default=DATA / "calib/calib_512_640.npy")
    ap.add_argument("--method", choices=["max", "entropy"], default="max")
    args = ap.parse_args()

    from modelopt.onnx.quantization import quantize

    out = args.onnx.with_name(f"{args.onnx.stem}_mo_{args.method}.onnx")
    data = np.load(args.calib, mmap_mode="r")
    quantize(str(args.onnx), quantize_mode="int8", calibration_data=np.ascontiguousarray(data),
             calibration_method=args.method, calibration_eps=["cpu"], high_precision_dtype="fp16",
             output_path=str(out), log_file=str(out.with_suffix(".log")))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
