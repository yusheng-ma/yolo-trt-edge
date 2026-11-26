#!/usr/bin/env python3
"""Kernel-level trace of one TensorRT engine with Nsight Systems (no hardware counters needed).

Runs the engine under `nsys profile -t cuda,nvtx`, exports SQLite, and for one inference
(the last of --iters) maps every GPU kernel to its TensorRT layer (TensorRT emits one NVTX
range per layer; kernel -> launch API call via correlationId -> enclosing NVTX range).

Per kernel: layer, kernel name, grid and block dims, thread blocks (= gridX*gridY*gridZ),
registers/thread, shared memory, GPU start/end and duration (no profiler sync added),
and the idle gap before it on the GPU.

Writes results/nsys/<engine>_kernels.csv and appends to results/nsys/summary.csv.
The raw .nsys-rep and .sqlite go to $EDGE_YOLO_DATA/nsys/ (git-ignored).

Example:
    CUDA_VISIBLE_DEVICES=0 python scripts/trace_kernels.py --engine engines/yolo11n_640_fp16_rtx4090.engine
"""
from __future__ import annotations

import argparse
import bisect
import csv
import datetime as dt
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import common as C

FIELDS = ["seq", "layer", "kernel", "grid", "block", "ctas", "threads_per_block", "regs_per_thread",
          "static_smem_b", "dynamic_smem_b", "start_us", "duration_us", "gap_before_us"]


def child(engine: Path, warmup: int, iters: int) -> None:
    """Runs inside nsys: warm up, then `iters` synchronous inferences."""
    import torch

    runner = C.TrtRunner(engine)
    runner.input.uniform_(0, 1)
    with torch.cuda.stream(runner.stream):
        for _ in range(warmup):
            runner.execute(runner.stream)
        runner.stream.synchronize()
        torch.cuda.nvtx.range_push("timed_iterations")
        for i in range(iters):
            torch.cuda.nvtx.range_push(f"iter_{i}")
            runner.execute(runner.stream)
            runner.stream.synchronize()
            torch.cuda.nvtx.range_pop()
        torch.cuda.nvtx.range_pop()


def parse(sqlite_path: Path, iters: int) -> list[dict]:
    db = sqlite3.connect(sqlite_path)
    q = lambda sql: db.execute(sql).fetchall()
    strings = dict(q("SELECT id, value FROM StringIds"))
    nvtx_text = lambda text, tid: text if text is not None else strings.get(tid, "")
    nvtx = [(s, e, nvtx_text(t, tid), g) for s, e, t, tid, g in
            q("SELECT start, end, text, textId, globalTid FROM NVTX_EVENTS WHERE end IS NOT NULL")]
    iters_rng = sorted((s, e) for s, e, t, _ in nvtx if t.startswith("iter_"))
    if len(iters_rng) < iters:
        raise SystemExit(f"found {len(iters_rng)} iteration ranges, expected {iters}")
    it_s, it_e = iters_rng[-1]  # last iteration (CPU time)
    layer_rngs = sorted((s, e, t) for s, e, t, _ in nvtx
                        if it_s <= s and e <= it_e and not t.startswith(("iter_", "timed_")))
    api = dict((c, s) for c, s in q("SELECT correlationId, start FROM CUPTI_ACTIVITY_KIND_RUNTIME"))
    kern = q("SELECT start, end, correlationId, shortName, gridX, gridY, gridZ, blockX, blockY, blockZ, "
             "registersPerThread, staticSharedMemory, dynamicSharedMemory FROM CUPTI_ACTIVITY_KIND_KERNEL "
             "ORDER BY start")
    starts = [r[0] for r in layer_rngs]
    rows, prev_end = [], None
    for (ks, ke, corr, sname, gx, gy, gz, bx, by, bz, regs, ssm, dsm) in kern:
        a = api.get(corr)
        if a is None or not (it_s <= a <= it_e):
            continue
        # innermost layer range containing the launch call
        i = bisect.bisect_right(starts, a) - 1
        layer = ""
        while i >= 0:
            s, e, t = layer_rngs[i]
            if s <= a <= e:
                layer = t
                break
            i -= 1
        rows.append({
            "seq": len(rows), "layer": layer, "kernel": strings.get(sname, str(sname)),
            "grid": f"{gx}x{gy}x{gz}", "block": f"{bx}x{by}x{bz}", "ctas": gx * gy * gz,
            "threads_per_block": bx * by * bz, "regs_per_thread": regs, "static_smem_b": ssm,
            "dynamic_smem_b": dsm, "start_ns": ks, "duration_us": f"{(ke - ks) / 1000:.3f}",
            "gap_before_us": f"{(ks - prev_end) / 1000:.3f}" if prev_end is not None else "",
        })
        prev_end = ke
    t0 = rows[0]["start_ns"] if rows else 0
    for r in rows:
        r["start_us"] = f"{(r.pop('start_ns') - t0) / 1000:.3f}"
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", type=Path, required=True)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        child(args.engine, args.warmup, args.iters)
        return

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not vis.isdigit():
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to exactly one GPU index (shared server policy).")
    import pynvml

    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(int(vis))
    if pynvml.nvmlDeviceGetComputeRunningProcesses(h):
        raise SystemExit("GPU is busy; trace timings would be invalid. Aborting.")
    gpu = pynvml.nvmlDeviceGetName(h)
    gpu = gpu.decode() if isinstance(gpu, bytes) else gpu

    stem = args.engine.stem
    raw = C.DATA / "nsys"
    raw.mkdir(parents=True, exist_ok=True)
    rep = raw / stem
    nsys = shutil.which("nsys") or "nsys"
    cmd = [nsys, "profile", "-t", "cuda,nvtx", "--sample=none", "--cpuctxsw=none", "--force-overwrite=true",
           "--export=sqlite", "-o", str(rep), sys.executable, __file__, "--child",
           "--engine", str(args.engine), "--warmup", str(args.warmup), "--iters", str(args.iters)]
    print("running:", " ".join(cmd[:8]), "...", flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    rows = parse(rep.with_suffix(".sqlite"), args.iters)
    if not rows:
        raise SystemExit("no kernels found in the last iteration")

    out_dir = C.REPO / "results/nsys"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{stem}_kernels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    busy = sum(float(r["duration_us"]) for r in rows)
    last = rows[-1]
    span = float(last["start_us"]) + float(last["duration_us"])
    gaps = sum(float(r["gap_before_us"]) for r in rows if r["gap_before_us"])
    stats = {"date": dt.date.today().isoformat(), "commit": C.git_commit(), "engine": stem, "gpu": gpu,
             "kernels": len(rows), "unmapped_kernels": sum(1 for r in rows if not r["layer"]),
             "gpu_span_us": f"{span:.1f}", "sum_kernel_us": f"{busy:.1f}", "sum_gaps_us": f"{gaps:.1f}",
             "gpu_busy_pct": f"{100 * busy / span:.1f}", "median_kernel_us":
                 f"{sorted(float(r['duration_us']) for r in rows)[len(rows) // 2]:.2f}",
             "iters": args.iters, "warmup": args.warmup}
    summ = out_dir / "summary.csv"
    new = not summ.exists()
    with summ.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats))
        if new:
            w.writeheader()
        w.writerow(stats)
    for k, v in stats.items():
        print(f"  {k:<18s} {v}")
    print(f"wrote results/nsys/{stem}_kernels.csv")


if __name__ == "__main__":
    main()
