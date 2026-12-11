#!/usr/bin/env python3
"""Latency / throughput benchmark for one model variant (model inference only).

What is timed: the network forward pass on the GPU, input already in GPU memory.
Preprocessing, H2D copy, decode and NMS are NOT included (measured later in the
end-to-end C++ pipeline).

Two measurements, both with CUDA events on a dedicated stream:
  - latency:    per iteration, synchronize after each one (batch-1 real-time case) -> median / p90
  - throughput: `iters` iterations enqueued back to back, one event pair around all of them

Protocol (CLAUDE.md): refuses to run if any other process is on the GPU; samples SM/memory
clock, temperature and power with NVML during the timed loops. Clocks are NOT locked (no root).

Appends one row to results/benchmark.csv, raw per-iteration latencies to
$EDGE_YOLO_DATA/bench/, and a histogram PNG to results/plots/.

Examples:
    CUDA_VISIBLE_DEVICES=0 python scripts/run_benchmark.py --backend trt --model engines/yolo11n_640_fp16_rtx4090.engine
    CUDA_VISIBLE_DEVICES=0 python scripts/run_benchmark.py --backend pytorch --precision fp16
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # make CUDA and NVML indices agree

import numpy as np
import pynvml

import common as C

CSV_FIELDS = ["date", "commit", "variant", "backend", "precision", "batch", "imgsz", "warmup", "iters",
              "median_ms", "p90_ms", "mean_ms", "min_ms", "max_ms", "throughput_ips", "gpu", "gpu_mem_mb",
              "sm_clock_mhz_median", "sm_clock_mhz_min", "sm_clock_mhz_max", "mem_clock_mhz_median",
              "temp_c_max", "power_w_median", "clocks_locked", "driver", "cuda", "torch", "tensorrt", "note"]


class NvmlSampler(threading.Thread):
    """Samples GPU clocks / temperature / power every `period` seconds while running."""

    def __init__(self, handle, period: float = 0.05):
        super().__init__(daemon=True)
        self.h, self.period, self.samples = handle, period, []
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            self.samples.append((
                pynvml.nvmlDeviceGetClockInfo(self.h, pynvml.NVML_CLOCK_SM),
                pynvml.nvmlDeviceGetClockInfo(self.h, pynvml.NVML_CLOCK_MEM),
                pynvml.nvmlDeviceGetTemperature(self.h, pynvml.NVML_TEMPERATURE_GPU),
                pynvml.nvmlDeviceGetPowerUsage(self.h) / 1000.0,
            ))
            time.sleep(self.period)

    def stop(self):
        self._halt.set()
        self.join()
        return np.array(self.samples)


def gpu_processes(handle) -> list[int]:
    procs = (pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
             + pynvml.nvmlDeviceGetGraphicsRunningProcesses(handle))
    return sorted({p.pid for p in procs})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", choices=["pytorch", "trt"], required=True)
    ap.add_argument("--model", type=Path, help="TensorRT .engine, or .pt for pytorch (default yolo11n.pt)")
    ap.add_argument("--precision", default=None, help="pytorch: fp32|fp16; trt: label only (default from engine JSON)")
    ap.add_argument("--variant", help="row name in the CSV")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--csv", type=Path, default=C.REPO / "results/benchmark.csv")
    ap.add_argument("--dry-run", action="store_true", help="print only; write nothing (allowed on a busy GPU)")
    ap.add_argument("--no-plot", action="store_true", help="skip the histogram PNG (sweeps)")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not vis.isdigit():
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to exactly one GPU index (shared server policy).")

    # --- idle check BEFORE creating a CUDA context ---
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(int(vis))
    busy = gpu_processes(h)
    if busy and not args.dry_run:
        raise SystemExit(f"GPU {vis} is busy (pids {busy}); benchmark numbers would be invalid. Aborting.")
    if busy:
        print(f"WARNING: GPU busy (pids {busy}); dry run only.")

    import torch

    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    gpu = torch.cuda.get_device_name(0)
    stream = torch.cuda.Stream()

    # One real val image, letterboxed, already on the GPU.
    import cv2

    chw, _, _ = C.letterbox(cv2.imread(str(C.COCO_IMAGES / "000000000139.jpg")), 640)
    x = torch.from_numpy(chw).unsqueeze(0).cuda()
    trt_version = ""

    if args.backend == "trt":
        import json
        import tensorrt as trt

        trt_version = trt.__version__
        runner = C.TrtRunner(args.model)
        runner.input.copy_(x.expand_as(runner.input))  # same image in every batch slot
        batch = runner.input.shape[0]
        meta_path = args.model.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        precision = args.precision or meta.get("precision", "?")
        if meta.get("calib"):
            precision += f"_{meta['calib']}"
        variant = args.variant or f"trt_{precision}"

        def step():
            runner.execute(stream)
    else:
        from ultralytics import YOLO

        precision = args.precision or "fp32"
        model = YOLO(str(args.model or C.WEIGHTS)).model.fuse().eval().cuda()
        if precision == "fp16":
            model, x = model.half(), x.half()
        elif precision != "fp32":
            raise SystemExit("pytorch precision must be fp32 or fp16")
        variant = args.variant or f"pytorch_{precision}"
        batch = 1

        @torch.inference_mode()
        def step():
            model(x)

    torch.cuda.synchronize()
    print(f"{variant} on {gpu}: warmup {args.warmup}, timed {args.iters} ...", flush=True)

    prog = C.Progress(f"run_benchmark {variant}")
    with torch.cuda.stream(stream):
        prog.phase("warmup", total=args.warmup)
        for i in range(args.warmup):
            step()
            if i % 20 == 0:
                stream.synchronize()
                prog.update(i + 1)
        stream.synchronize()
        prog.phase("timed latency", total=args.iters)

        sampler = NvmlSampler(h)
        sampler.start()
        # Latency: synchronize every iteration.
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters)]
        for i, (s, e) in enumerate(zip(starts, ends)):
            s.record(stream)
            step()
            e.record(stream)
            e.synchronize()
            prog.update(i + 1)  # throttled file write, outside the event pair
        lat = np.array([s.elapsed_time(e) for s, e in zip(starts, ends)])
        # Throughput: back to back.
        t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0.record(stream)
        for _ in range(args.iters):
            step()
        t1.record(stream)
        t1.synchronize()
        thr = args.iters * batch / (t0.elapsed_time(t1) / 1000.0)  # images per second
        st = sampler.stop()
    prog.close()

    mine = [p.usedGpuMemory for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h) if p.pid == os.getpid()]
    gpu_mem_mb = round(mine[0] / 2**20) if mine and mine[0] else ""
    others = [p for p in gpu_processes(h) if p != os.getpid()]
    if others and not args.dry_run:
        raise SystemExit(f"Another process appeared on the GPU during the run (pids {others}); discarding.")

    row = {
        "date": dt.date.today().isoformat(), "commit": C.git_commit(), "variant": variant,
        "backend": args.backend, "precision": precision, "batch": batch, "imgsz": 640,
        "warmup": args.warmup, "iters": args.iters,
        "median_ms": f"{np.median(lat):.4f}", "p90_ms": f"{np.percentile(lat, 90):.4f}",
        "mean_ms": f"{lat.mean():.4f}", "min_ms": f"{lat.min():.4f}", "max_ms": f"{lat.max():.4f}",
        "throughput_ips": f"{thr:.1f}", "gpu": gpu, "gpu_mem_mb": gpu_mem_mb,
        "sm_clock_mhz_median": int(np.median(st[:, 0])), "sm_clock_mhz_min": int(st[:, 0].min()),
        "sm_clock_mhz_max": int(st[:, 0].max()), "mem_clock_mhz_median": int(np.median(st[:, 1])),
        "temp_c_max": int(st[:, 2].max()), "power_w_median": f"{np.median(st[:, 3]):.1f}",
        "clocks_locked": False, "driver": pynvml.nvmlSystemGetDriverVersion(),
        "cuda": torch.version.cuda, "torch": torch.__version__, "tensorrt": trt_version, "note": args.note,
    }
    for k in ["median_ms", "p90_ms", "throughput_ips", "gpu_mem_mb", "sm_clock_mhz_median",
              "sm_clock_mhz_min", "sm_clock_mhz_max", "temp_c_max", "power_w_median"]:
        print(f"  {k:<22s} {row[k]}")
    if args.dry_run:
        print("dry run: nothing written")
        return

    gtag = C.gpu_tag(gpu)
    raw_dir = C.DATA / "bench"
    raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    np.savetxt(raw_dir / f"{variant}_{gtag}_{stamp}.csv", lat, fmt="%.5f", header="latency_ms", comments="")

    png = None
    if not args.no_plot:
        png = save_plot(lat, variant, gpu, gtag, args.iters, batch)

    args.csv = args.csv.resolve()
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    new = not args.csv.exists()
    with args.csv.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"appended to {args.csv.relative_to(C.REPO)}" + (f", plot {png.relative_to(C.REPO)}" if png else ""))


def save_plot(lat, variant, gpu, gtag, iters, batch=1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = C.REPO / "results/plots"
    plots.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(lat, bins=60, color="#4C72B0")
    for v, name, ls in [(np.median(lat), "median", "-"), (np.percentile(lat, 90), "p90", "--")]:
        ax.axvline(v, color="k", ls=ls, lw=1, label=f"{name} {v:.3f} ms")
    ax.set_xlabel("latency per inference (ms)")
    ax.set_ylabel("count")
    ax.set_title(f"{variant} on {gpu} (batch {batch}, {iters} iters)", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    png = plots / f"bench_{variant}_{gtag}.png"
    fig.savefig(png, dpi=120)
    return png


if __name__ == "__main__":
    main()
