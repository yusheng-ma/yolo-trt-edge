#!/usr/bin/env python3
"""Network-only latency through the C++ runtime: plain stream launches vs. a CUDA graph.

For each engine (FP16 and INT8 minmax at the given batch sizes) runs cpp/build/bench_infer
(warmup / iters per mode, CUDA events, synchronize each iteration) and records the GPU state.
Same scope as run_benchmark.py; the "graph" mode is what the performance model's per-kernel
floor (measured inside a CUDA graph) assumes.

Appends to results/graph/bench.csv; per-iteration CSVs go to $EDGE_YOLO_DATA/bench/.

Example:
    CUDA_VISIBLE_DEVICES=0 python scripts/bench_graph.py --batches 1 4 16 32
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import subprocess

import numpy as np
import pynvml

import common as C
from run_benchmark import NvmlSampler, gpu_processes

FIELDS = ["date", "commit", "engine", "precision", "batch", "mode", "warmup", "iters", "median_us", "p90_us",
          "mean_us", "min_us", "gpu", "sm_clock_mhz_median", "mem_clock_mhz_median", "temp_c_max",
          "power_w_median", "clocks_locked", "driver", "tensorrt", "note"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 32])
    ap.add_argument("--precisions", nargs="+", default=["fp16", "int8_minmax"])
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit():
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to exactly one GPU index (shared server policy).")

    import tensorrt as trt

    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ["CUDA_VISIBLE_DEVICES"]))
    gpu = pynvml.nvmlDeviceGetName(h)
    gpu = gpu.decode() if isinstance(gpu, bytes) else gpu
    tag = C.gpu_tag(gpu)
    raw = C.DATA / "bench"
    raw.mkdir(parents=True, exist_ok=True)
    out = C.REPO / "results/graph/bench.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    for b in args.batches:
        for p in args.precisions:
            stem = f"yolo11n_640{'' if b == 1 else f'_b{b}'}_{p}_{tag}"
            engine = C.ENGINES / f"{stem}.engine"
            if gpu_processes(h):
                raise SystemExit(f"GPU busy (pids {gpu_processes(h)}); stopping.")
            per_iter = raw / f"graph_{stem}_{dt.datetime.now():%Y%m%d-%H%M%S}.csv"
            sampler = NvmlSampler(h)
            sampler.start()
            subprocess.run([str(C.REPO / "cpp/build/bench_infer"), "--engine", str(engine), "--out", str(per_iter),
                            "--warmup", str(args.warmup), "--iters", str(args.iters)], check=True)
            st = sampler.stop()
            if gpu_processes(h):
                raise SystemExit("Another process appeared on the GPU during the run; discarding.")
            us = {}
            for r in csv.DictReader(per_iter.open()):
                us.setdefault(r["mode"], []).append(float(r["us"]))
            new = not out.exists()
            with out.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                for mode, v in us.items():
                    v = np.array(v)
                    w.writerow({"date": dt.date.today().isoformat(), "commit": C.git_commit(), "engine": stem,
                                "precision": p, "batch": b, "mode": mode, "warmup": args.warmup,
                                "iters": args.iters, "median_us": f"{np.median(v):.1f}",
                                "p90_us": f"{np.percentile(v, 90):.1f}", "mean_us": f"{v.mean():.1f}",
                                "min_us": f"{v.min():.1f}", "gpu": gpu,
                                "sm_clock_mhz_median": int(np.median(st[:, 0])),
                                "mem_clock_mhz_median": int(np.median(st[:, 1])), "temp_c_max": int(st[:, 2].max()),
                                "power_w_median": f"{np.median(st[:, 3]):.1f}", "clocks_locked": False,
                                "driver": pynvml.nvmlSystemGetDriverVersion(), "tensorrt": trt.__version__,
                                "note": args.note})
                    print(f"b{b:<3d} {p:<12s} {mode:<7s} median {np.median(v):8.1f} µs  p90 "
                          f"{np.percentile(v, 90):8.1f} µs", flush=True)


if __name__ == "__main__":
    main()
