#!/usr/bin/env python3
"""Build a TensorRT engine from ONNX for one precision config.

Precisions:
    fp32  - FP32 only (TF32 disabled)
    fp16  - FP16 allowed
    int8  - INT8 + FP16 allowed (TensorRT picks per layer), PTQ calibration on COCO train2017
            (--calib qdq: the ONNX already carries Q/DQ nodes, e.g. from quantize_modelopt.py;
             explicit quantization, no calibrator)

Engines are GPU-specific: the GPU tag goes into the file name, and engines live in
$EDGE_YOLO_ENGINES (per-node local disk). A small JSON with the build settings is
written next to each engine.

Example:
    CUDA_VISIBLE_DEVICES=0 python scripts/build_engine.py --precision int8 --calib entropy
"""
from __future__ import annotations

import argparse
import json
import re
import sys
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
            if self.k == len(self.images):
                prog.phase("build (kernel autotuning)")  # calibration done; TensorRT now tunes kernels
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
    ap.add_argument("--calib", choices=["entropy", "minmax", "qdq"], default="entropy",
                    help="INT8 only; qdq = ONNX already has Q/DQ nodes (explicit quantization)")
    ap.add_argument("--calib-images", type=int, default=512, help="INT8 only; from train2017")
    ap.add_argument("--workspace-gb", type=float, default=4.0)
    ap.add_argument("--fp16-layers", metavar="REGEX",
                    help="INT8 only: keep layers whose name matches REGEX in FP16 "
                         "(names come from ONNX nodes, e.g. '^/model\\.23/' = detection head)")
    ap.add_argument("--int8-layers", metavar="REGEX",
                    help="INT8 only: force conv/matmul layers matching REGEX to INT8 (other matching layers "
                         "unconstrained) and ALL non-matching layers to FP16 (per-group sensitivity sweeps)")
    ap.add_argument("--calib-cache", type=Path,
                    help="INT8 only: reuse this calibration cache (skips calibration if it exists)")
    ap.add_argument("--timing-cache", default="auto",
                    help="TensorRT timing cache file shared across builds on one GPU: 'auto' = "
                         "$EDGE_YOLO_ENGINES/timing_<gpu>.cache, 'none' = disabled, or a path")
    ap.add_argument("--name", help="extra tag in the engine file name, e.g. 'head16'")
    ap.add_argument("--out", type=Path, help="default: $EDGE_YOLO_ENGINES/<onnx>_<precision>[_<calib>]_<gpu>.engine")
    args = ap.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES explicitly (shared server policy).")

    import tensorrt as trt
    import torch

    gpu = torch.cuda.get_device_name(0)
    if (args.fp16_layers or args.int8_layers) and args.precision != "int8":
        raise SystemExit("--fp16-layers / --int8-layers only make sense with --precision int8")
    if args.fp16_layers and args.int8_layers:
        raise SystemExit("use either --fp16-layers or --int8-layers")
    tag = args.precision + (f"_{args.calib}" if args.precision == "int8" else "") + (f"_{args.name}" if args.name else "")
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
    pinned = []
    if args.fp16_layers:
        # Per-layer precision: pin matching layers (and their float outputs) to FP16 and make
        # TensorRT obey it; all other layers may still use INT8.
        pat = re.compile(args.fp16_layers)
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            if not pat.search(layer.name):
                continue
            outs = [layer.get_output(k) for k in range(layer.num_outputs)]
            if not all(o.dtype in (trt.float32, trt.float16) for o in outs):
                continue  # shape / int layers: leave alone
            layer.precision = trt.float16
            for k in range(layer.num_outputs):
                layer.set_output_type(k, trt.float16)
            pinned.append(layer.name)
        if not pinned:
            raise SystemExit(f"--fp16-layers {args.fp16_layers!r} matched no layer")
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        print(f"pinned {len(pinned)} of {network.num_layers} layers to FP16", flush=True)
    forced_int8 = []
    if args.int8_layers:
        # Force matching float layers to INT8 and every other float layer to FP16, so the build
        # really quantizes exactly that group (TensorRT would otherwise keep a layer in FP16 when
        # that is faster, which hides its INT8 cost and gain).
        pat = re.compile(args.int8_layers)
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            outs = [layer.get_output(k) for k in range(layer.num_outputs)]
            if not all(o.dtype in (trt.float32, trt.float16) for o in outs):
                continue
            if pat.search(layer.name):
                # Force INT8 only on the math layers (conv / matmul). Other layers of the group
                # (activations, softmax, ...) stay unconstrained: some have no INT8 kernel at all
                # (e.g. Softmax), and activations are normally fused into the INT8 conv anyway.
                if layer.type in (trt.LayerType.CONVOLUTION, trt.LayerType.MATRIX_MULTIPLY):
                    layer.precision = trt.int8
                    forced_int8.append(layer.name)
            else:
                layer.precision = trt.float16
                for k in range(layer.num_outputs):
                    layer.set_output_type(k, trt.float16)
                pinned.append(layer.name)
        if not forced_int8:
            print(f"--int8-layers {args.int8_layers!r} matched no conv/matmul layer", flush=True)
            sys.exit(4)  # distinct exit code: nothing to quantize in this group
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        print(f"forced {len(forced_int8)} layers to INT8, pinned {len(pinned)} to FP16", flush=True)

    timing_path = None
    if args.timing_cache != "none":
        timing_path = (C.ENGINES / f"timing_{C.gpu_tag(gpu)}.cache" if args.timing_cache == "auto"
                       else Path(args.timing_cache))
        data = timing_path.read_bytes() if timing_path.exists() else b""
        config.set_timing_cache(config.create_timing_cache(data), ignore_mismatch=False)
    prog = C.Progress(f"build_engine {tag}")
    if args.precision in ("fp16", "int8"):
        config.set_flag(trt.BuilderFlag.FP16)
    if args.precision == "int8" and args.calib == "qdq":
        if args.fp16_layers or args.int8_layers:
            raise SystemExit("--calib qdq: precision comes from the Q/DQ nodes; per-layer flags not supported")
        config.set_flag(trt.BuilderFlag.INT8)
        prog.phase("build (explicit Q/DQ, kernel autotuning)")
    elif args.precision == "int8":
        config.set_flag(trt.BuilderFlag.INT8)
        calib_cache = args.calib_cache or out.with_suffix(".calib.cache")
        images = C.calib_image_list(args.calib_images)
        if network.get_input(0).shape[0] != 1 and not calib_cache.exists():
            raise SystemExit("the calibrator feeds batch 1: for a batch > 1 network pass --calib-cache "
                             "from the batch-1 build (scales are per tensor name, independent of batch)")
        if calib_cache.exists():
            prog.phase("build (calibration cache reused)")
        else:
            prog.phase("calibrate + build", total=len(images))
        config.int8_calibrator = make_calibrator(trt, args.calib, images, imgsz, calib_cache, prog)
    else:
        prog.phase("build (kernel autotuning)")

    print(f"building {out.name} on {gpu} (TensorRT {trt.__version__}) ...", flush=True)
    t0 = time.time()
    blob = builder.build_serialized_network(network, config)
    constraints = "obey" if config.get_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS) else "none"
    if blob is None and args.int8_layers:
        # Some forced combinations have no kernel at all (e.g. a depthwise conv fused with an add in
        # INT8). Retry with the group's depthwise convs left unconstrained. (PREFER is not used: it
        # turns the FP16 pins into hints too, and TensorRT then quantizes layers outside the group.)
        unforced = []
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            if layer.name in forced_int8 and layer.type == trt.LayerType.CONVOLUTION:
                conv = layer
                conv.__class__ = trt.IConvolutionLayer
                if conv.num_groups > 1:
                    layer.reset_precision()
                    unforced.append(layer.name)
        if unforced:
            print(f"OBEY build failed; retrying with {len(unforced)} grouped/depthwise conv(s) unconstrained", flush=True)
            forced_int8 = [n for n in forced_int8 if n not in unforced]
            blob = builder.build_serialized_network(network, config)
            constraints = f"obey ({len(unforced)} depthwise convs unconstrained)"
    if blob is None:
        raise SystemExit("engine build failed")
    out.write_bytes(bytes(blob))
    if timing_path:
        timing_path.write_bytes(bytes(config.get_timing_cache().serialize()))
    prog.close()
    build_s = time.time() - t0

    # What precision did the conv layers actually get? (from the engine inspector)
    eng = trt.Runtime(logger).deserialize_cuda_engine(bytes(blob))
    layers = json.loads(eng.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))["Layers"]
    conv_dt = [(l.get("Outputs") or [{}])[0].get("Format/Datatype", "") for l in layers if "Conv" in l.get("LayerType", "")]
    del eng
    meta = {"engine": out.name, "onnx": args.onnx.name, "precision": args.precision,
            "calib": args.calib if args.precision == "int8" else None,
            "calib_images": args.calib_images if args.precision == "int8" and args.calib != "qdq" else None,
            "calib_source": ("coco train2017, random sample seed 0" if args.precision == "int8" and args.calib != "qdq"
                             else "Q/DQ scales in the ONNX" if args.precision == "int8" else None),
            "tf32": False, "workspace_gb": args.workspace_gb, "imgsz": imgsz, "gpu": gpu,
            "tensorrt": trt.__version__, "commit": C.git_commit(), "build_seconds": round(build_s, 1),
            "size_mb": round(out.stat().st_size / 2**20, 2),
            "fp16_layers_regex": args.fp16_layers, "fp16_layers_pinned": len(pinned),
            "int8_layers_regex": args.int8_layers, "int8_layers_forced": len(forced_int8),
            "calib_cache": str(calib_cache.name) if calib_cache else None,
            "timing_cache": timing_path.name if timing_path else None,
            "precision_constraints": constraints, "conv_kernels": len(conv_dt),
            "conv_kernels_int8_out": sum(1 for d in conv_dt if "Int8" in d)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
