#!/usr/bin/env python3
"""Build a TensorRT engine from ONNX for one precision config.

Precisions:
    fp32  - FP32 only (TF32 disabled)
    fp16  - FP16 allowed
    int8  - INT8 + FP16 allowed (TensorRT picks per layer), PTQ calibration on COCO train2017

Engines are GPU-specific: the GPU tag goes into the file name, and engines live in
$EDGE_YOLO_ENGINES (per-node local disk). A small JSON with the build settings is
written next to each engine.

Example:
    CUDA_VISIBLE_DEVICES=0 python scripts/build_engine.py --precision int8 --calib entropy
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

import common as C


def make_calibrator(trt, kind: str, images: list[Path], imgsz: int, cache: Path, prog: C.Progress):
    import torch

    base = {"entropy": trt.IInt8EntropyCalibrator2, "minmax": trt.IInt8MinMaxCalibrator}[kind]

    class Calibrator(base):
        def __init__(self):
            super().__init__()
            self.images, self.k = images, 0
            self.buf = torch.empty((1, 3, imgsz, imgsz), dtype=torch.float32, device="cuda")

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            if self.k >= len(self.images):
                return None
            chw, _, _ = C.letterbox(cv2.imread(str(self.images[self.k])), imgsz)
            self.buf.copy_(torch.from_numpy(chw).unsqueeze(0))
            torch.cuda.synchronize()
            self.k += 1
            prog.update(self.k)
            if self.k % 100 == 0:
                print(f"  calibration {self.k}/{len(self.images)}", flush=True)
            return [int(self.buf.data_ptr())]

        def read_calibration_cache(self):
            return cache.read_bytes() if cache.exists() else None

        def write_calibration_cache(self, data):
            cache.write_bytes(bytes(data))

    return Calibrator()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", type=Path, default=C.MODELS / "yolo11n_640.onnx")
    ap.add_argument("--precision", choices=["fp32", "fp16", "int8"], required=True)
    ap.add_argument("--calib", choices=["entropy", "minmax"], default="entropy", help="INT8 only")
    ap.add_argument("--calib-images", type=int, default=512, help="INT8 only; from train2017")
    ap.add_argument("--workspace-gb", type=float, default=4.0)
    ap.add_argument("--out", type=Path, help="default: $EDGE_YOLO_ENGINES/<onnx>_<precision>[_<calib>]_<gpu>.engine")
    args = ap.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES explicitly (shared server policy).")

    import tensorrt as trt
    import torch

    gpu = torch.cuda.get_device_name(0)
    tag = args.precision + (f"_{args.calib}" if args.precision == "int8" else "")
    out = args.out or C.ENGINES / f"{args.onnx.stem}_{tag}_{C.gpu_tag(gpu)}.engine"
    out.parent.mkdir(parents=True, exist_ok=True)

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)  # explicit batch is the only mode in TensorRT 10
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(args.onnx.read_bytes()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise SystemExit("ONNX parse failed")
    imgsz = network.get_input(0).shape[-1]

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(args.workspace_gb * (1 << 30)))
    config.clear_flag(trt.BuilderFlag.TF32)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED  # keep layer info for the inspector (W2)
    calib_cache = None
    prog = C.Progress(f"build_engine {tag}")
    if args.precision in ("fp16", "int8"):
        config.set_flag(trt.BuilderFlag.FP16)
    if args.precision == "int8":
        config.set_flag(trt.BuilderFlag.INT8)
        calib_cache = out.with_suffix(".calib.cache")
        images = C.calib_image_list(args.calib_images)
        prog.phase("calibrate + build", total=len(images))
        config.int8_calibrator = make_calibrator(trt, args.calib, images, imgsz, calib_cache, prog)
    else:
        prog.phase("build (kernel autotuning)")

    print(f"building {out.name} on {gpu} (TensorRT {trt.__version__}) ...", flush=True)
    t0 = time.time()
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise SystemExit("engine build failed")
    out.write_bytes(bytes(blob))
    prog.close()
    build_s = time.time() - t0

    meta = {"engine": out.name, "onnx": args.onnx.name, "precision": args.precision,
            "calib": args.calib if args.precision == "int8" else None,
            "calib_images": args.calib_images if args.precision == "int8" else None,
            "calib_source": "coco train2017, random sample seed 0" if args.precision == "int8" else None,
            "tf32": False, "workspace_gb": args.workspace_gb, "imgsz": imgsz, "gpu": gpu,
            "tensorrt": trt.__version__, "commit": C.git_commit(), "build_seconds": round(build_s, 1),
            "size_mb": round(out.stat().st_size / 2**20, 2)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
