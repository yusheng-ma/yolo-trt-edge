#!/usr/bin/env python3
"""Batch sweep plot: throughput and INT8-over-FP16 speedup vs. batch size (scripts/sweep_batch.sh).

Left : throughput (images/s, back-to-back enqueue) for FP16 and INT8.
Right: INT8 speedup over FP16, from per-batch latency (median) and from throughput, with the
       measured GEMM ceiling ratio INT8 / FP16 (results/ceilings.csv) as the math-bound limit.
Writes results/batch/batch.csv (one row per batch) and results/batch/batch.png.
"""
from __future__ import annotations

import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
COL = {"fp16": "#f47230", "int8_minmax": "#257de0"}
LABEL = {"fp16": "FP16", "int8_minmax": "INT8 (minmax, TensorRT picks per layer)"}


def main() -> None:
    rows = list(csv.DictReader((REPO / "results/batch/bench.csv").open()))
    d = {(int(r["batch"]), r["variant"].split("_", 1)[1]): r for r in rows}
    batches = sorted({b for b, _ in d})
    ceil = {r["metric"]: float(r["measured"]) for r in csv.DictReader((REPO / "results/ceilings.csv").open())}
    math_ratio = ceil["int8_tensor_tops"] / ceil["fp16_tensor_fp16acc_tflops"]  # last measured run wins

    out = []
    for b in batches:
        f, i = d[(b, "fp16")], d[(b, "int8_minmax")]
        out.append({"batch": b,
                    "fp16_latency_ms": f["median_ms"], "int8_latency_ms": i["median_ms"],
                    "fp16_us_per_image": f"{1000 * float(f['median_ms']) / b:.1f}",
                    "int8_us_per_image": f"{1000 * float(i['median_ms']) / b:.1f}",
                    "fp16_images_per_s": f["throughput_ips"], "int8_images_per_s": i["throughput_ips"],
                    "speedup_latency": f"{float(f['median_ms']) / float(i['median_ms']):.3f}",
                    "speedup_throughput": f"{float(i['throughput_ips']) / float(f['throughput_ips']):.3f}",
                    "commit": i["commit"]})
    with (REPO / "results/batch/batch.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    for ax in (a, b):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(batches, [str(x) for x in batches])
        ax.set_xlabel("batch size")
    for p in ("fp16", "int8_minmax"):
        y = [float(d[(x, p)]["throughput_ips"]) for x in batches]
        a.plot(batches, y, color=COL[p], lw=2, marker="o", ms=7, mec=SURFACE, mew=2, label=LABEL[p])
        a.annotate(f"{y[-1]:,.0f}", (batches[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
                   va="center", fontsize=8)
    a.set_ylim(0, None)
    a.set_ylabel("images / s (back-to-back, network only)")
    a.set_title("Throughput", loc="left", fontsize=10, color=INK)
    a.legend(frameon=False, loc="upper left", fontsize=8)

    sl = [float(r["speedup_latency"]) for r in out]
    st = [float(r["speedup_throughput"]) for r in out]
    b.axhline(math_ratio, color=INK, lw=1.2, ls=(0, (4, 3)))
    b.text(batches[0], math_ratio + 0.04, f"math-bound limit: INT8 / FP16 GEMM peak, measured ({math_ratio:.2f}x)",
           fontsize=7.5, color=INK, va="bottom")
    b.axhline(1, color=INK2, lw=0.8)
    b.plot(batches, st, color=COL["int8_minmax"], lw=2, marker="o", ms=7, mec=SURFACE, mew=2,
           label="from throughput")
    b.plot(batches, sl, color=INK2, lw=1.2, marker="s", ms=5, mec=SURFACE, mew=1.5, ls="--",
           label="from per-batch latency (median)")
    for x, y in zip(batches, st):
        b.annotate(f"{y:.2f}x", (x, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8)
    b.set_ylim(0.8, max(math_ratio, max(st)) + 0.35)
    b.set_ylabel("INT8 speedup over FP16")
    b.set_title("INT8 speedup vs. batch", loc="left", fontsize=10, color=INK)
    b.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.72), fontsize=8)
    fig.suptitle("YOLO11n 640×640 on RTX 4090: when does INT8 pay off?", x=0.01, ha="left", fontsize=11.5,
                 color=INK)
    fig.text(0.01, 0.01, "Sources: results/batch/bench.csv (run_benchmark, 200 warmup / 1000 iters, clocks not "
             "locked), results/ceilings.csv", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(REPO / "results/batch/batch.png", dpi=150, facecolor=SURFACE)
    for r in out:
        print(r)


if __name__ == "__main__":
    main()
