#!/usr/bin/env python3
"""Measure the practical ceilings of one GPU for the roofline / performance model.

    dram_copy_bandwidth   : device-to-device copy of a large buffer (read + write bytes)
    dram_read_bandwidth   : sum-reduction of a large buffer (read bytes)
    l2_copy_bandwidth     : copy of buffers small enough that source + destination stay in L2
                            (sizes limited to < half the L2 size reported by the device)
    fp32_tflops           : FP32 GEMM, TF32 disabled (CUDA cores)
    fp16_tensor_fp32acc_tflops / fp16_tensor_fp16acc_tflops : FP16 GEMM on tensor cores
    int8_tensor_tops      : INT8 GEMM (torch._int_mm, int32 accumulate)
    kernel_overhead_*_us  : GPU time per tiny kernel, 2000 back to back: launched from Python,
                            and replayed from a CUDA graph (GPU-side floor, no CPU launch cost)
    kernel_floor_{conv,gemm}_us : GPU time per tiny FP16 conv / GEMM op that does real work, chained
                            back to back in a CUDA graph (latency floor of a small real kernel)

Each value is the best (max throughput / min overhead) over a few sizes, median over reps,
timed with CUDA events. Whitepaper specs come from analysis/gpu_specs.csv (with source).
Refuses to run on a busy GPU. Appends to results/ceilings.csv.

Example:
    CUDA_VISIBLE_DEVICES=0 python analysis/ceilings.py
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np
import pynvml

import common as C
from run_benchmark import NvmlSampler, gpu_processes

FIELDS = ["date", "commit", "gpu", "metric", "measured", "unit", "spec", "measured_over_spec", "best_size",
          "reps", "sm_clock_mhz_median", "mem_clock_mhz_median", "temp_c_max", "power_w_median",
          "clocks_locked", "torch", "spec_source", "spec_verified"]


def time_ms(fn, reps: int, stream) -> float:
    import torch

    times = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(stream)
        fn()
        e.record(stream)
        e.synchronize()
        times.append(s.elapsed_time(e))
    return float(np.median(times))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not vis.isdigit():
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to exactly one GPU index (shared server policy).")
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(int(vis))
    if gpu_processes(h) and not args.dry_run:
        raise SystemExit("GPU is busy; ceilings would be invalid. Aborting.")

    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.cuda.get_device_name(0)
    stream = torch.cuda.Stream()
    results = {}  # metric -> (value, unit, size)
    prog = C.Progress("ceilings", total=6)

    sampler = NvmlSampler(h)
    sampler.start()
    with torch.cuda.stream(stream):
        # --- memory bandwidth ---
        best_copy = best_read = (0.0, "")
        for mib in (256, 1024, 2048):
            n = mib * 2**20 // 4
            a = torch.empty(n, dtype=torch.float32, device="cuda").uniform_()
            b = torch.empty_like(a)
            for _ in range(3):
                b.copy_(a)
            ms = time_ms(lambda: b.copy_(a), args.reps, stream)
            best_copy = max(best_copy, (2 * a.numel() * 4 / ms / 1e6, f"{mib}MiB"))
            ms = time_ms(lambda: a.sum(), args.reps, stream)
            best_read = max(best_read, (a.numel() * 4 / ms / 1e6, f"{mib}MiB"))
            del a, b
        results["dram_copy_bandwidth"] = (best_copy[0], "GB/s", best_copy[1])
        results["dram_read_bandwidth"] = (best_read[0], "GB/s", best_read[1])

        # L2-resident copy: src + dst together well under the L2 size, repeated many times per timing
        # so the data stays in L2 after the first pass.
        l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
        best_l2 = (0.0, "")
        for mib in (1, 2, 4, 8, 16):
            if 2 * mib * 2**20 > l2_bytes // 2:
                continue
            a = torch.empty(mib * 2**20 // 4, dtype=torch.float32, device="cuda").uniform_()
            b = torch.empty_like(a)
            inner = 50

            def copies():
                for _ in range(inner):
                    b.copy_(a)

            copies()
            ms = time_ms(copies, args.reps, stream)
            best_l2 = max(best_l2, (2 * a.numel() * 4 * inner / ms / 1e6, f"{mib}MiB x{inner}"))
            del a, b
        results["l2_copy_bandwidth"] = (best_l2[0], "GB/s", f"{best_l2[1]} (L2 {l2_bytes // 2**20} MiB)")
        prog.update(1)

        # --- GEMMs ---
        def gemm(dtype, sizes, metric, unit, fp16acc=False):
            best = (0.0, "")
            if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                torch.backends.cuda.matmul.allow_fp16_accumulation = fp16acc
            elif fp16acc:
                print("torch has no allow_fp16_accumulation; skipping", metric)
                return
            for n in sizes:
                if dtype == torch.int8:
                    x = torch.randint(-64, 64, (n, n), dtype=torch.int8, device="cuda")
                    y = torch.randint(-64, 64, (n, n), dtype=torch.int8, device="cuda").t().contiguous().t()
                    fn = lambda: torch._int_mm(x, y)
                else:
                    x = torch.randn(n, n, dtype=dtype, device="cuda")
                    y = torch.randn(n, n, dtype=dtype, device="cuda")
                    fn = lambda: torch.mm(x, y)
                for _ in range(3):
                    fn()
                ms = time_ms(fn, args.reps, stream)
                best = max(best, (2 * n**3 / ms / 1e9, f"{n}^3"))
                del x, y
            results[metric] = (best[0], unit, best[1])

        gemm(torch.float32, (4096, 8192), "fp32_tflops", "TFLOPS")
        prog.update(2)
        gemm(torch.float16, (4096, 8192, 16384), "fp16_tensor_fp32acc_tflops", "TFLOPS")
        prog.update(3)
        gemm(torch.float16, (4096, 8192, 16384), "fp16_tensor_fp16acc_tflops", "TFLOPS", fp16acc=True)
        prog.update(4)
        gemm(torch.int8, (4096, 8192, 16384), "int8_tensor_tops", "TOPS")
        if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
            torch.backends.cuda.matmul.allow_fp16_accumulation = False
        prog.update(5)

        # --- per-kernel overhead: many tiny kernels back to back ---
        t = torch.zeros(1, device="cuda")
        k = 2000
        for _ in range(100):
            t.add_(1)

        def tiny():
            for _ in range(k):
                t.add_(1)

        ms = time_ms(tiny, max(5, args.reps // 4), stream)
        results["kernel_overhead_python_us"] = (ms * 1000 / k, "us", "1 elem x 2000, Python launches")
        # Same kernels captured in a CUDA graph: removes Python/CPU launch cost -> GPU-side floor.
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            tiny()
        g.replay()
        ms = time_ms(g.replay, max(5, args.reps // 4), stream)
        results["kernel_overhead_graph_us"] = (ms * 1000 / k, "us", "1 elem x 2000, CUDA graph")
        # Latency floor of a small kernel that does real work (loads weights, fills the pipeline):
        # tiny FP16 conv / GEMM, each op consumes the previous output, replayed from a CUDA graph.
        conv = torch.nn.Conv2d(16, 16, 3, padding=1, bias=False).cuda().half().eval()
        xc = torch.randn(1, 16, 20, 20, device="cuda", dtype=torch.half)
        a64 = torch.randn(64, 64, device="cuda", dtype=torch.half)
        n_op = 500
        for name, op, x0, size in [("kernel_floor_conv_us", lambda x: conv(x), xc, "1x16x20x20 3x3 conv FP16"),
                                   ("kernel_floor_gemm_us", lambda x: x @ a64, a64.clone(), "64^3 GEMM FP16")]:
            with torch.inference_mode():
                x = x0
                for _ in range(20):
                    x = op(x)  # warm up cuDNN / cuBLAS heuristics before capture
                torch.cuda.synchronize()
                g2 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g2, stream=stream):
                    x = x0
                    for _ in range(n_op):
                        x = op(x)
                g2.replay()
                ms = time_ms(g2.replay, max(5, args.reps // 4), stream)
            results[name] = (ms * 1000 / n_op, "us", f"{size} x {n_op}, CUDA graph, per op")
        prog.update(6)
    st = sampler.stop()
    prog.close()

    specs = {}
    for r in csv.DictReader((REPO / "analysis/gpu_specs.csv").open()):
        if r["gpu"] == gpu:
            specs[r["metric"]] = r
    spec_alias = {"dram_copy_bandwidth": "dram_bandwidth", "dram_read_bandwidth": "dram_bandwidth"}

    rows = []
    for metric, (val, unit, size) in results.items():
        sp = specs.get(spec_alias.get(metric, metric))
        spec = float(sp["value"]) if sp else None
        rows.append({
            "date": dt.date.today().isoformat(), "commit": C.git_commit(), "gpu": gpu, "metric": metric,
            "measured": f"{val:.2f}", "unit": unit, "spec": sp["value"] if sp else "",
            "measured_over_spec": f"{val / spec:.3f}" if spec else "", "best_size": size, "reps": args.reps,
            "sm_clock_mhz_median": int(np.median(st[:, 0])), "mem_clock_mhz_median": int(np.median(st[:, 1])),
            "temp_c_max": int(st[:, 2].max()), "power_w_median": f"{np.median(st[:, 3]):.1f}",
            "clocks_locked": False, "torch": torch.__version__,
            "spec_source": sp["source"] if sp else "", "spec_verified": sp["verified"] if sp else "",
        })
        print(f"  {metric:<28s} {val:10.2f} {unit:<7s} spec {rows[-1]['spec'] or '-':>7}  "
              f"ratio {rows[-1]['measured_over_spec'] or '-':>6}  ({size})")
    print(f"  SM clock median {rows[0]['sm_clock_mhz_median']} MHz, temp max {rows[0]['temp_c_max']} C")
    if args.dry_run:
        print("dry run: nothing written")
        return
    out = REPO / "results/ceilings.csv"
    new = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"appended to {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
