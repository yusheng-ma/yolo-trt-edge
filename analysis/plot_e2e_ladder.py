#!/usr/bin/env python3
"""End-to-end speedup ladder (RTX 4090): from a naive PyTorch pipeline to the fastest C++ configuration.

Raw frames (no JPEG decode), letterbox + network + decode/NMS at conf 0.25, per frame. Every row is read from a
committed CSV row; Python rows are sums of per-stage means (results/e2e/stages.csv), C++ rows are wall-clock over
1024 frames (results/pipeline/pipeline_batch.csv). Frame latency is the batch latency (all frames of a batch
finish together). mAP: COCO val2017, all 5000 images, conf 0.001.

Writes results/e2e/ladder.csv, results/e2e/ladder.md and results/e2e/ladder.png.
"""
from __future__ import annotations

import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
LOSSLESS, INT8 = "#257de0", "#f47230"
STAGES = ("pre", "h2d", "infer", "post_c025")  # JPEG decode excluded


def python_row(pipeline: str, engine: str, commit: str) -> float:
    v = {r["stage"]: float(r["mean_us"]) for r in csv.DictReader((R / "e2e/stages.csv").open())
         if r["pipeline"] == pipeline and r["engine"] == engine and r["commit"] == commit}
    return sum(v[s] for s in STAGES)


def cpp_row(precision: str, batch: int, post: str, mode: str) -> dict:
    eng = f"yolo11n_640{'' if batch == 1 else f'_b{batch}'}_{precision}_rtx4090"
    for r in csv.DictReader((R / "pipeline/pipeline_batch.csv").open()):
        if r["engine"] == eng and r["source"] == "raw" and r["post"] == post and r["mode"] == mode:
            return r
    raise SystemExit(f"missing {eng} {post} {mode}")


def cpp_map(variant: str) -> str:
    rows = [r for r in csv.DictReader((R / "cpp/eval.csv").open()) if r["variant"] == variant]
    return rows[-1]["mAP50_95"]


def main() -> None:
    naive = python_row("Python + PyTorch FP32", "yolo11n.pt (PyTorch FP32 eager)", "f751cf0")
    py_trt = python_row("Python", "yolo11n_640_fp16_rtx4090", "5554bd9")
    steps = [
        ("Naive: Python + PyTorch FP32 (OpenCV letterbox, torch NMS)", naive, naive, "0.3930", "lossless",
         "results/e2e/stages.csv @ f751cf0"),
        ("TensorRT FP16 engine, same Python pipeline", py_trt, py_trt, "0.3930", "lossless",
         "results/e2e/stages.csv @ 5554bd9"),
    ]
    for name, prec, b, post, mode, mp, kind in [
        ("C++ runtime: fused CUDA letterbox, CUDA graph, CPU NMS", "fp16", 1, "cpu", "serial",
         "cpp_yolo11n_640_fp16_rtx4090", "lossless"),
        ("+ threshold on the GPU, download only candidates", "fp16", 1, "gpu", "serial",
         "cpp_yolo11n_640_fp16_rtx4090_postgpu", "lossless"),
        ("+ batch 16 camera streams per run", "fp16", 16, "gpu", "serial",
         "cpp_yolo11n_640_b16_fp16_rtx4090_postgpu", "lossless"),
        ("+ overlap CPU and GPU across batches", "fp16", 16, "gpu", "overlapped",
         "cpp_yolo11n_640_b16_fp16_rtx4090_postgpu", "lossless"),
        ("INT8 network (PTQ, minmax)", "int8_minmax", 16, "gpu", "overlapped",
         "cpp_yolo11n_640_b16_int8_minmax_rtx4090_postgpu", "int8"),
    ]:
        r = cpp_row(prec, b, post, mode)
        steps.append((name, float(r["us_per_frame"]), float(r["mean_latency_us"]), cpp_map(mp), kind,
                      f"results/pipeline/pipeline_batch.csv @ {r['commit']}"))

    rows = []
    for i, (name, us, lat, mp, kind, src) in enumerate(steps):
        rows.append({"step": i, "name": name, "us_per_frame": f"{us:.1f}", "fps": f"{1e6 / us:.0f}",
                     "frame_latency_us": f"{lat:.0f}", "speedup_vs_naive": f"{naive / us:.1f}",
                     "mAP50_95": mp, "accuracy": kind, "source": src})
    with (R / "e2e/ladder.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| # | Step | Per frame | Frames/s | Frame latency | vs. naive | mAP50-95 |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lat = float(r["frame_latency_us"])
        lines.append(f"| {r['step']} | {r['name']} | {float(r['us_per_frame']):,.0f} µs | {int(r['fps']):,} | "
                     f"{lat / 1000:.1f} ms | {r['speedup_vs_naive']}× | {r['mAP50_95']} |")
    (R / "e2e/ladder.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    plot(rows)


def plot(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8.5, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(11, 4.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    y = list(range(len(rows)))[::-1]
    fps = [int(r["fps"]) for r in rows]
    ax.barh(y, fps, color=[LOSSLESS if r["accuracy"] == "lossless" else INT8 for r in rows], height=0.62, zorder=2)
    for yi, r in zip(y, rows):
        lat = float(r["frame_latency_us"]) / 1000
        ax.text(int(r["fps"]) + 60, yi, f"{int(r['fps']):,} fps   {r['speedup_vs_naive']}×   latency {lat:.1f} ms   "
                f"mAP {r['mAP50_95']}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [r["name"] for r in rows], fontsize=8.5)
    ax.set_xlim(0, max(fps) * 1.75)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("frames per second, end to end (raw frames, NMS at conf 0.25)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=LOSSLESS, label="no accuracy loss"), Patch(color=INT8, label="INT8: −1.4 mAP")],
              frameon=False, loc="upper right", fontsize=8)
    fig.suptitle("YOLO11n end to end on an RTX 4090: from a naive PyTorch pipeline to 16 batched camera streams",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.01, "Each step adds to the one above. Python rows: sums of stage means; C++ rows: wall-clock over "
             "1024 frames. Frame latency = batch latency. Source: results/e2e/ladder.csv", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(R / "e2e/ladder.png", dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()
