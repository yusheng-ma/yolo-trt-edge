#!/usr/bin/env python3
"""Preprocessing benchmark: fused CUDA letterbox kernel vs. CPU paths, on the first --n val2017 images.

Methods (per image, JPEG decode excluded from every timing):
    C++ CPU reference    : cpp letterbox_cpu, 1 thread (std::chrono)
    Python OpenCV        : scripts/common.py letterbox (cv2.resize + copyMakeBorder + transpose + /255),
                           cv2.setNumThreads(1), the path eval_coco uses
    GPU H2D (uint8)      : upload of the raw RGB image from pinned memory (CUDA events)
    GPU fused kernel     : letterbox + /255 + HWC->CHW in one kernel (CUDA events)
Also checks GPU vs. C++ CPU outputs (max difference in 1/255 steps).

Writes results/cpp/preprocess.csv (summary + GPU state), results/cpp/preprocess.png,
per-image CSV to $EDGE_YOLO_DATA/bench/.

Example:
    CUDA_VISIBLE_DEVICES=0 python scripts/bench_preprocess.py --n 500
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import subprocess
import time

import cv2
import numpy as np
import pynvml

import common as C
from run_benchmark import NvmlSampler, gpu_processes

FIELDS = ["date", "commit", "method", "n_images", "median_us", "p90_us", "mean_us", "gpu", "sm_clock_mhz_median",
          "mem_clock_mhz_median", "temp_c_max", "power_w_median", "clocks_locked", "driver", "note"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit():
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to exactly one GPU index (shared server policy).")

    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ["CUDA_VISIBLE_DEVICES"]))
    if gpu_processes(h):
        raise SystemExit(f"GPU busy (pids {gpu_processes(h)}); not benchmarking.")
    gpu = pynvml.nvmlDeviceGetName(h)
    gpu = gpu.decode() if isinstance(gpu, bytes) else gpu

    ims = sorted(json.load(open(C.COCO_ANN))["images"], key=lambda i: i["id"])[: args.warmup + args.n]
    raw = C.DATA / "bench"
    raw.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    lst, per_img = raw / f"preprocess_list_{stamp}.txt", raw / f"preprocess_{C.gpu_tag(gpu)}_{stamp}.csv"
    lst.write_text("".join(f"{i['id']} {C.COCO_IMAGES / i['file_name']}\n" for i in ims))

    sampler = NvmlSampler(h)
    sampler.start()
    subprocess.run([str(C.REPO / "cpp/build/bench_preprocess"), "--list", str(lst), "--out", str(per_img),
                    "--n", str(args.n), "--warmup", str(args.warmup)], check=True)
    st = sampler.stop()
    if gpu_processes(h):
        raise SystemExit("Another process appeared on the GPU during the run; discarding.")
    rows = list(csv.DictReader(per_img.open()))

    cv2.setNumThreads(1)
    py = []
    for k, info in enumerate(ims):
        img = cv2.imread(str(C.COCO_IMAGES / info["file_name"]))
        t0 = time.perf_counter()
        C.letterbox(img, 640)
        t1 = time.perf_counter()
        if k >= args.warmup:
            py.append((t1 - t0) * 1e6)

    series = {
        "C++ CPU reference (1 thread)": [float(r["cpu_us"]) for r in rows],
        "Python OpenCV (1 thread)": py,
        "GPU H2D upload (uint8 RGB)": [float(r["h2d_us"]) for r in rows],
        "GPU fused kernel": [float(r["kernel_us"]) for r in rows],
        "GPU H2D + kernel": [float(r["h2d_us"]) + float(r["kernel_us"]) for r in rows],
    }
    diff_imgs = sum(int(r["n_diff"]) > 0 for r in rows)
    max_lsb = max(int(r["max_diff_lsb"]) for r in rows)
    note = (f"{args.note}; decode excluded; GPU vs C++ CPU: {diff_imgs}/{len(rows)} images differ, "
            f"max {max_lsb}/255").lstrip("; ")
    base = {"date": dt.date.today().isoformat(), "commit": C.git_commit(), "n_images": len(rows), "gpu": gpu,
            "sm_clock_mhz_median": int(np.median(st[:, 0])), "mem_clock_mhz_median": int(np.median(st[:, 1])),
            "temp_c_max": int(st[:, 2].max()), "power_w_median": f"{np.median(st[:, 3]):.1f}",
            "clocks_locked": False, "driver": pynvml.nvmlSystemGetDriverVersion(), "note": note}
    out = C.REPO / "results/cpp/preprocess.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for m, v in series.items():
            v = np.array(v)
            w.writerow(base | {"method": m, "median_us": f"{np.median(v):.2f}", "p90_us": f"{np.percentile(v, 90):.2f}",
                               "mean_us": f"{v.mean():.2f}"})
            print(f"{m:<30s} median {np.median(v):9.2f} µs  p90 {np.percentile(v, 90):9.2f} µs")
    print(note)
    plot(series, gpu, len(rows))


def plot(series: dict, gpu: str, n: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
    CPU, GPU_ = "#f47230", "#257de0"
    names = list(series)[::-1]
    med = [np.median(series[k]) for k in names]
    p90 = [np.percentile(series[k], 90) for k in names]
    fig, ax = plt.subplots(figsize=(8.5, 3.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    y = np.arange(len(names))
    ax.barh(y, med, color=[GPU_ if k.startswith("GPU") else CPU for k in names], height=0.55, zorder=2)
    ax.errorbar(med, y, xerr=[np.zeros(len(med)), np.array(p90) - np.array(med)], fmt="none", ecolor=INK2,
                capsize=3, lw=1, zorder=3)
    for yi, m, q in zip(y, med, p90):
        ax.text(q * 1.15, yi, f"{m:,.1f} µs", va="center", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(min(med) / 2, max(p90) * 4)
    ax.set_yticks(y, names, fontsize=8.5)
    ax.grid(axis="x", color=GRID, lw=0.7, which="both")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("time per image (µs, log scale): bar = median, whisker = p90")
    ax.set_title(f"Letterbox preprocessing to a 640×640 float tensor ({gpu.replace('NVIDIA GeForce ', '')})",
                 loc="left", fontsize=10, color=INK)
    fig.text(0.01, 0.01, f"{n} val2017 images, JPEG decode excluded. Source: results/cpp/preprocess.csv",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(C.REPO / "results/cpp/preprocess.png", dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()
