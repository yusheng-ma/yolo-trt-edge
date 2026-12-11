#!/usr/bin/env python3
"""Dump the INT8 calibration images as one preprocessed array (N, 3, imgsz, imgsz) float32 .npy.

Same images (COCO train2017, seed 0) and the same letterbox as build_engine.py's calibrator,
so ModelOpt PTQ (quantize_modelopt.py, separate env) sees exactly the minmax/entropy inputs.
Writes $EDGE_YOLO_DATA/calib/calib_<n>_<imgsz>.npy (~4.9 MB per image at 640).

Example:
    python scripts/dump_calib.py --n 512
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

import common as C


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()
    out = C.DATA / "calib" / f"calib_{args.n}_{args.imgsz}.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(out, mode="w+", dtype=np.float32, shape=(args.n, 3, args.imgsz, args.imgsz))
    for k, p in enumerate(C.calib_image_list(args.n)):
        arr[k] = C.letterbox(cv2.imread(str(p)), args.imgsz)[0]
    arr.flush()
    print(f"wrote {out} {arr.shape}")


if __name__ == "__main__":
    main()
