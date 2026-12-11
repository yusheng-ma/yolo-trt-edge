#!/usr/bin/env python3
"""Frames per second of the C++ pipeline: serial vs. CPU/GPU overlapped (cpp/build/bench_pipeline).

Runs both frame sources (raw: decoded before timing, like ISP frames; jpeg: stb decode in the loop)
for each precision, records the GPU state, appends to results/pipeline/pipeline_post.csv and plots
results/pipeline/pipeline_post.png. Post-processing at conf 0.25 (deployment threshold).

Example:
    CUDA_VISIBLE_DEVICES=0 python scripts/bench_pipeline.py --n 500
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import subprocess

import numpy as np
import pynvml

import common as C
from run_benchmark import NvmlSampler, gpu_processes

FIELDS = ["date", "commit", "engine", "source", "post", "mode", "frames", "fps", "us_per_frame", "mean_latency_us",
          "mean_detections", "overflow_frames", "gpu", "sm_clock_mhz_median", "mem_clock_mhz_median", "temp_c_max", "power_w_median",
          "clocks_locked", "driver", "note"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--precisions", nargs="+", default=["fp16", "int8_minmax"])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit():
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to exactly one GPU index (shared server policy).")
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ["CUDA_VISIBLE_DEVICES"]))
    gpu = pynvml.nvmlDeviceGetName(h)
    gpu = gpu.decode() if isinstance(gpu, bytes) else gpu
    ims = sorted(json.load(open(C.COCO_ANN))["images"], key=lambda i: i["id"])[: args.warmup + args.n]
    raw = C.DATA / "bench"
    raw.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    lst = raw / f"pipeline_list_{stamp}.txt"
    lst.write_text("".join(f"{i['id']} {C.COCO_IMAGES / i['file_name']}\n" for i in ims))
    out = C.REPO / "results/pipeline/pipeline_post.csv"  # pipeline.csv (19d17e3) predates the post column
    out.parent.mkdir(parents=True, exist_ok=True)

    for prec in args.precisions:
        stem = f"yolo11n_640_{prec}_{C.gpu_tag(gpu)}"
        for source, post in (("raw", "cpu"), ("raw", "gpu"), ("jpeg", "cpu"), ("jpeg", "gpu")):
            if gpu_processes(h):
                raise SystemExit(f"GPU busy (pids {gpu_processes(h)}); stopping.")
            tmp = raw / f"pipeline_{stem}_{source}_{post}_{stamp}.csv"
            sampler = NvmlSampler(h)
            sampler.start()
            subprocess.run([str(C.REPO / "cpp/build/bench_pipeline"), "--engine", str(C.ENGINES / f"{stem}.engine"),
                            "--list", str(lst), "--out", str(tmp), "--n", str(args.n), "--warmup", str(args.warmup),
                            "--source", source, "--post", post], check=True)
            st = sampler.stop()
            if gpu_processes(h):
                raise SystemExit("Another process appeared on the GPU during the run; discarding.")
            base = {"date": dt.date.today().isoformat(), "commit": C.git_commit(), "engine": stem, "gpu": gpu,
                    "sm_clock_mhz_median": int(np.median(st[:, 0])), "mem_clock_mhz_median": int(np.median(st[:, 1])),
                    "temp_c_max": int(st[:, 2].max()), "power_w_median": f"{np.median(st[:, 3]):.1f}",
                    "clocks_locked": False, "driver": pynvml.nvmlSystemGetDriverVersion(),
                    "note": (args.note + "; batch 1, conf 0.25, CUDA graph").lstrip("; ")}
            new = not out.exists()
            with out.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                for r in csv.DictReader(tmp.open()):
                    w.writerow(base | r)
    plot(out, gpu)


def plot(path, gpu: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
    # slot 1 blue = full download + CPU scan, slot 3 aqua = GPU filter; light = serial, dark = overlapped
    COL = {("cpu", "serial"): "#9ec5f4", ("cpu", "overlapped"): "#257de0",
           ("gpu", "serial"): "#8fe0cd", ("gpu", "overlapped"): "#00a888"}
    LAB = {("cpu", "serial"): "CPU scan, serial", ("cpu", "overlapped"): "CPU scan, overlapped",
           ("gpu", "serial"): "GPU filter, serial", ("gpu", "overlapped"): "GPU filter, overlapped"}
    rows = list(csv.DictReader(path.open()))
    groups = [(e, s) for e in dict.fromkeys(r["engine"] for r in rows) for s in ("raw", "jpeg")]
    fig, ax = plt.subplots(figsize=(10, 3.9), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for gi, (e, s) in enumerate(groups):
        for mi, key in enumerate(COL):
            r = next((x for x in rows if x["engine"] == e and x["source"] == s and x.get("post", "cpu") == key[0]
                      and x["mode"] == key[1]), None)
            if r is None:
                continue
            v = float(r["fps"])
            x = gi + (mi - 1.5) * 0.2
            ax.bar(x, v, width=0.19, color=COL[key], label=LAB[key] if gi == 0 else None, zorder=2)
            ax.text(x, v + 15, f"{v:,.0f}", ha="center", va="bottom", fontsize=7, color=INK)
    prec = lambda e: "Mixed INT8/FP16 (ILP)" if "mix" in e else "FP16" if "fp16" in e else "INT8"
    ax.set_xticks(range(len(groups)), [f"{prec(e)}\n{'raw frames' if s == 'raw' else 'JPEG decode in loop'}"
                                       for e, s in groups], fontsize=8.5)
    ax.set_ylabel("frames / s (batch 1)")
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(length=0)
    ax.set_ylim(0, max(float(r["fps"]) for r in rows) * 1.3)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=4)
    ax.set_title(f"C++ pipeline throughput ({gpu.replace('NVIDIA GeForce ', '')}): post-processing placement "
                 "and CPU/GPU overlap", loc="left", fontsize=10, color=INK)
    fig.text(0.01, 0.01, "Upload + fused letterbox + network (CUDA graph) on the GPU; NMS (conf 0.25) on the CPU.\n"
             "CPU scan: download the full 2.8 MB head output. GPU filter: threshold on the GPU, download only "
             "candidates. Source: results/pipeline/pipeline_post.csv", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path.parent / "pipeline_post.png", dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()
