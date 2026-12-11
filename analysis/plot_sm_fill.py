#!/usr/bin/env python3
"""How full the GPU is, per batch size, from the Nsight Systems kernel traces (scripts/trace_kernels.py).

Per engine (FP16 / INT8 minmax at batch 1/4/16/32), over the convolution kernels of one inference:
    conv_kernels_ge_1_wave  share of conv kernels launching at least one thread block per SM (>= 128 on the 4090)
    sm_fill_time_weighted   sum(duration * fill) / sum(duration), fill = blocks / (ceil(blocks / SMs) * SMs):
                            the average fraction of SMs with a block, assuming one resident block per SM
and, over all kernels, GPU busy % (kernel time / GPU span, from results/nsys/summary.csv).
Next to it the measured INT8 / FP16 speedup (results/batch/bench.csv) and its share of the measured INT8 / FP16
GEMM ceiling ratio (results/ceilings.csv).

Writes results/nsys/sm_fill.csv and results/nsys/sm_fill.png.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SMS = 128  # RTX 4090, Ada whitepaper Appendix A Table 2
BATCHES = (1, 4, 16, 32)
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
COL = {"fp16": "#f47230", "int8_minmax": "#257de0"}


def stem(prec: str, b: int) -> str:
    return f"yolo11n_640{'' if b == 1 else f'_b{b}'}_{prec}_rtx4090"


def conv_stats(path: Path) -> tuple[float, float, int]:
    ks = [r for r in csv.DictReader(path.open()) if "Conv" in r["layer"] and not r["layer"].startswith("Reformat")]
    fill = lambda c: c / (math.ceil(c / SMS) * SMS)
    dur = sum(float(r["duration_us"]) for r in ks)
    tw = sum(float(r["duration_us"]) * fill(int(r["ctas"])) for r in ks) / dur
    ge1 = sum(int(r["ctas"]) >= SMS for r in ks) / len(ks)
    return ge1, tw, len(ks)


def main() -> None:
    summ = {}
    for r in csv.DictReader((REPO / "results/nsys/summary.csv").open()):
        summ[r["engine"]] = r  # last row per engine wins (latest trace)
    speed = {}
    for r in csv.DictReader((REPO / "results/batch/bench.csv").open()):
        speed[(int(r["batch"]), r["variant"].split("_", 1)[1])] = float(r["median_ms"])
    ceil = {r["metric"]: float(r["measured"]) for r in csv.DictReader((REPO / "results/ceilings.csv").open())
            if "4090" in r["gpu"]}
    ratio_max = ceil["int8_tensor_tops"] / ceil["fp16_tensor_fp16acc_tflops"]

    rows = []
    for b in BATCHES:
        sp = speed[(b, "fp16")] / speed[(b, "int8_minmax")]
        for p in ("fp16", "int8_minmax"):
            s = stem(p, b)
            ge1, tw, n = conv_stats(REPO / f"results/nsys/{s}_kernels.csv")
            rows.append({"batch": b, "precision": p, "conv_kernels": n, "conv_kernels_ge_1_wave_pct": f"{100 * ge1:.0f}",
                         "sm_fill_time_weighted_pct": f"{100 * tw:.0f}", "gpu_busy_pct": summ[s]["gpu_busy_pct"],
                         "int8_over_fp16": f"{sp:.2f}", "share_of_math_ratio_pct": f"{100 * sp / ratio_max:.0f}",
                         "trace_commit": summ[s]["commit"]})
    out = REPO / "results/nsys/sm_fill.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.1), facecolor=SURFACE)
    for ax in (a, b):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(BATCHES, [str(x) for x in BATCHES])
        ax.set_xlabel("batch size")
    fill = {p: [float(r["sm_fill_time_weighted_pct"]) for r in rows if r["precision"] == p] for p in COL}
    for p, lab in (("fp16", "FP16"), ("int8_minmax", "INT8")):
        y = fill[p]
        a.plot(BATCHES, y, color=COL[p], lw=2, marker="o", ms=7, mec=SURFACE, mew=2, label=lab)
        other = fill["int8_minmax" if p == "fp16" else "fp16"]
        for x, v, o in zip(BATCHES, y, other):
            a.annotate(f"{v:.0f}%", (x, v), xytext=(0, 8 if v >= o else -14), textcoords="offset points",
                       ha="center", fontsize=7.5, color=INK)
    a.set_ylim(0, 105)
    a.set_ylabel("SMs with work during conv kernels (%, time-weighted)")
    a.set_title("Batch 1 leaves most SMs idle", loc="left", fontsize=10, color=INK)
    a.legend(frameon=False, loc="lower right", fontsize=8)

    sp = [float(r["int8_over_fp16"]) for r in rows if r["precision"] == "fp16"]
    b.axhline(ratio_max, color=INK, lw=1.2, ls=(0, (4, 3)))
    b.text(BATCHES[0], ratio_max + 0.04, f"theoretical: INT8 / FP16 math ratio, measured ({ratio_max:.2f}x)",
           fontsize=7.5, color=INK, va="bottom")
    b.axhline(1, color=INK2, lw=0.8)
    b.plot(BATCHES, sp, color=COL["int8_minmax"], lw=2, marker="o", ms=7, mec=SURFACE, mew=2)
    for x, v in zip(BATCHES, sp):
        b.annotate(f"{v:.2f}x ({100 * v / ratio_max:.0f}%)", (x, v), xytext=(0, 9), textcoords="offset points",
                   ha="center", fontsize=7.5, color=INK)
    b.set_ylim(0.8, ratio_max + 0.4)
    b.set_ylabel("INT8 speedup over FP16 (network)")
    b.set_title("...so INT8's extra math only pays off with a full GPU", loc="left", fontsize=10, color=INK)
    fig.suptitle("YOLO11n on RTX 4090: filling the SMs is what turns INT8 math into speed", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.text(0.01, 0.01, "Nsight Systems kernel traces (thread blocks per conv kernel; no hardware counters), "
             "results/nsys/sm_fill.csv; speedup: results/batch/bench.csv; ceiling ratio: results/ceilings.csv",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(REPO / "results/nsys/sm_fill.png", dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()
