#!/usr/bin/env python3
"""End-to-end per-image time breakdown: C++ pipeline vs. the Python (eval_coco) pipeline, batch 1.

C++ (cpp/build/bench_e2e): stb decode -> uint8 upload -> fused letterbox kernel -> network in a
CUDA graph -> raw output download -> CPU decode + NMS.
Python (naive reference, the eval_coco path): cv2.imread -> OpenCV letterbox (1 thread) -> float
tensor upload -> network (plain launches) -> torch / torchvision decode + NMS on the GPU -> results to CPU.
Stages run back to back (latency view, no overlap). Post-processing at conf 0.001 (eval) and 0.25
(deployment); end-to-end totals use 0.25.

Writes results/e2e/stages.csv (mean / median / p90 per stage), results/e2e/e2e_<precision>.png;
per-image CSVs to $EDGE_YOLO_DATA/bench/.

Example:
    CUDA_VISIBLE_DEVICES=0 python scripts/bench_e2e.py --precision fp16 --n 500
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

FIELDS = ["date", "commit", "pipeline", "engine", "stage", "n_images", "mean_us", "median_us", "p90_us", "gpu",
          "sm_clock_mhz_median", "mem_clock_mhz_median", "temp_c_max", "power_w_median", "clocks_locked",
          "driver", "note"]
CPP_STAGES = ["decode_us", "h2d_us", "pre_us", "infer_us", "d2h_us", "post_c0001_us", "post_c025_us"]


def python_pipeline(engine, ims, warmup: int, backend: str = "trt") -> dict[str, list[float]]:
    """backend trt: the eval_coco TensorRT path. pytorch: the naive baseline, Ultralytics YOLO11n in PyTorch
    FP32 eager mode (TF32 off), same pre/post-processing."""
    import torch

    cv2.setNumThreads(1)
    if backend == "trt":
        runner = C.TrtRunner(engine)
    else:
        from ultralytics import YOLO

        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        model = YOLO(str(C.WEIGHTS)).model.fuse().eval().cuda()

        @torch.inference_mode()
        def runner(x):
            out = model(x)
            out = out[0] if isinstance(out, (list, tuple)) else out
            torch.cuda.synchronize()
            return out
    t = {k: [] for k in ("decode_us", "pre_us", "h2d_us", "infer_us", "post_c0001_us", "post_c025_us", "wall_us")}
    for k, info in enumerate(ims):
        t0 = time.perf_counter()
        img = cv2.imread(str(C.COCO_IMAGES / info["file_name"]))
        t1 = time.perf_counter()
        chw, gain, pad = C.letterbox(img, 640)
        t2 = time.perf_counter()
        x = torch.from_numpy(chw).unsqueeze(0).cuda()
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        raw = runner(x)  # copies into the engine input, enqueues, synchronizes
        t4 = time.perf_counter()
        hw = img.shape[:2]
        res = C.postprocess(raw[0], gain, pad, hw, conf=0.001)
        [r.cpu() for r in res]
        t5 = time.perf_counter()
        res = C.postprocess(raw[0], gain, pad, hw, conf=0.25)
        [r.cpu() for r in res]
        t6 = time.perf_counter()
        if k < warmup:
            continue
        for key, a, b in (("decode_us", t0, t1), ("pre_us", t1, t2), ("h2d_us", t2, t3), ("infer_us", t3, t4),
                          ("post_c0001_us", t4, t5), ("post_c025_us", t5, t6)):
            t[key].append((b - a) * 1e6)
        t["wall_us"].append((t4 - t0 + t6 - t5) * 1e6)
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--precision", default="fp16")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--note", default="")
    ap.add_argument("--naive", action="store_true",
                    help="only the naive baseline: Python pipeline with PyTorch FP32 eager (no TensorRT, no C++)")
    args = ap.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit():
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to exactly one GPU index (shared server policy).")

    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ["CUDA_VISIBLE_DEVICES"]))
    if gpu_processes(h):
        raise SystemExit(f"GPU busy (pids {gpu_processes(h)}); not benchmarking.")
    gpu = pynvml.nvmlDeviceGetName(h)
    gpu = gpu.decode() if isinstance(gpu, bytes) else gpu
    stem = f"yolo11n_640_{args.precision}_{C.gpu_tag(gpu)}"
    engine = C.ENGINES / f"{stem}.engine"
    ims = sorted(json.load(open(C.COCO_ANN))["images"], key=lambda i: i["id"])[: args.warmup + args.n]
    raw = C.DATA / "bench"
    raw.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    lst, per_img = raw / f"e2e_list_{stamp}.txt", raw / f"e2e_{stem}_{stamp}.csv"
    lst.write_text("".join(f"{i['id']} {C.COCO_IMAGES / i['file_name']}\n" for i in ims))

    if args.naive:
        naive(args, h, gpu, ims)
        return
    sampler = NvmlSampler(h)
    sampler.start()
    subprocess.run([str(C.REPO / "cpp/build/bench_e2e"), "--engine", str(engine), "--list", str(lst), "--out",
                    str(per_img), "--n", str(args.n), "--warmup", str(args.warmup)], check=True)
    py = python_pipeline(engine, ims, args.warmup)
    st = sampler.stop()
    if [p for p in gpu_processes(h) if p != os.getpid()]:  # this process uses the GPU for the Python pipeline
        raise SystemExit("Another process appeared on the GPU during the run; discarding.")
    rows = list(csv.DictReader(per_img.open()))
    cpp = {k: [float(r[k]) for r in rows] for k in CPP_STAGES + ["wall_us"]}
    dets = {k: float(np.mean([int(r[k]) for r in rows])) for k in ("det_c0001", "det_c025")}

    base = {"date": dt.date.today().isoformat(), "commit": C.git_commit(), "engine": stem, "n_images": len(rows),
            "gpu": gpu, "sm_clock_mhz_median": int(np.median(st[:, 0])), "mem_clock_mhz_median": int(np.median(st[:, 1])),
            "temp_c_max": int(st[:, 2].max()), "power_w_median": f"{np.median(st[:, 3]):.1f}",
            "clocks_locked": False, "driver": pynvml.nvmlSystemGetDriverVersion(),
            "note": (f"{args.note}; batch 1, stages back to back; mean detections per image "
                     f"{dets['det_c0001']:.0f} (conf 0.001) / {dets['det_c025']:.1f} (conf 0.25)").lstrip("; ")}
    out = C.REPO / "results/e2e/stages.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for name, d in (("C++", cpp), ("Python", py)):
            for stage, v in d.items():
                v = np.array(v)
                w.writerow(base | {"pipeline": name, "stage": stage.removesuffix("_us"), "mean_us": f"{v.mean():.1f}",
                                   "median_us": f"{np.median(v):.1f}", "p90_us": f"{np.percentile(v, 90):.1f}"})
                print(f"{name:<7s} {stage:<15s} mean {v.mean():8.1f}  median {np.median(v):8.1f}  p90 "
                      f"{np.percentile(v, 90):8.1f} µs")
    print(base["note"])
    plot(cpp, py, gpu, args.precision, len(rows))


def naive(args, h, gpu: str, ims) -> None:
    """Naive baseline: Python pipeline with PyTorch FP32 eager; appends rows with pipeline 'Python + PyTorch FP32'."""
    sampler = NvmlSampler(h)
    sampler.start()
    py = python_pipeline(None, ims, args.warmup, backend="pytorch")
    st = sampler.stop()
    if [p for p in gpu_processes(h) if p != os.getpid()]:
        raise SystemExit("Another process appeared on the GPU during the run; discarding.")
    base = {"date": dt.date.today().isoformat(), "commit": C.git_commit(), "engine": "yolo11n.pt (PyTorch FP32 eager)",
            "n_images": len(py["wall_us"]), "gpu": gpu, "sm_clock_mhz_median": int(np.median(st[:, 0])),
            "mem_clock_mhz_median": int(np.median(st[:, 1])), "temp_c_max": int(st[:, 2].max()),
            "power_w_median": f"{np.median(st[:, 3]):.1f}", "clocks_locked": False,
            "driver": pynvml.nvmlSystemGetDriverVersion(),
            "note": (args.note + "; naive baseline, batch 1, stages back to back, TF32 off").lstrip("; ")}
    out = C.REPO / "results/e2e/stages.csv"
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        for stage, v in py.items():
            v = np.array(v)
            w.writerow(base | {"pipeline": "Python + PyTorch FP32", "stage": stage.removesuffix("_us"),
                               "mean_us": f"{v.mean():.1f}", "median_us": f"{np.median(v):.1f}",
                               "p90_us": f"{np.percentile(v, 90):.1f}"})
            print(f"naive   {stage:<15s} mean {v.mean():8.1f}  median {np.median(v):8.1f}  p90 "
                  f"{np.percentile(v, 90):8.1f} µs")


def plot(cpp: dict, py: dict, gpu: str, prec: str, n: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
    stages = [("decode", "JPEG decode (CPU)", "#9c9a94"), ("pre", "preprocess", "#f47230"),
              ("h2d", "upload (H2D)", "#f2a600"), ("infer", "network", "#257de0"),
              ("d2h", "output download (D2H)", "#6a4ce2"), ("post_c025", "decode + NMS, conf 0.25", "#00b894")]
    fig, ax = plt.subplots(figsize=(10, 3.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    names = ["Python (OpenCV + torch, plain launches)", "C++ (fused kernel + CUDA graph)"]
    for yi, d in enumerate((py, cpp)):
        left = 0.0
        for key, label, col in stages:
            v = float(np.mean(d.get(key + "_us", [0.0])))
            ax.barh(yi, v, left=left, color=col, height=0.5, edgecolor=SURFACE, linewidth=1.5,
                    label=label if yi == 0 else None)
            if v > 60:
                ax.text(left + v / 2, yi, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white")
            left += v
        dec = float(np.mean(d["decode_us"]))
        ax.text(left + 15, yi, f"{left:,.0f} µs;  {left - dec:,.0f} µs without JPEG decode", va="center",
                fontsize=8.5, color=INK)
    ax.set_yticks([0, 1], names, fontsize=8.5)
    ax.set_xlim(0, max(sum(float(np.mean(d.get(k + "_us", [0]))) for k, _, _ in stages) for d in (py, cpp)) * 1.45)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("time per image (µs, mean over images; stages back to back)")
    ax.legend(ncol=3, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    ax.set_title(f"End-to-end per image, YOLO11n {prec.upper()} batch 1, {gpu.replace('NVIDIA GeForce ', '')}, "
                 f"{n} val2017 images", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.text(0.01, 0.02, "A camera pipeline gets raw frames from the ISP, so JPEG decode is a dataset cost. "
             "Sums of per-stage means. Source: results/e2e/stages.csv", fontsize=7, color=INK2)
    fig.savefig(C.REPO / f"results/e2e/e2e_{prec}.png", dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()
