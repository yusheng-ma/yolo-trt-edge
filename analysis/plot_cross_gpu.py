#!/usr/bin/env python3
"""Check the what-if "RTX 3090" scenario against the measurement: model M4 vs. CUDA-graph latency on both GPUs.

Left : predicted vs. measured latency, RTX 4090 and RTX 3090, FP16 / INT8, batch 1/4/16/32 (log-log).
Right: RTX 3090 / RTX 4090 latency ratio, predicted (what the what-if answers) vs. measured.
The 3090 prediction was committed before the 3090 measurement (c821f26).

Inputs : results/perf_model/predictions.csv (4090), results/perf_model/predictions_rtx3090.csv (3090).
Outputs: results/perf_model/cross_gpu.csv, results/perf_model/cross_gpu.png
"""
from __future__ import annotations

import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
M4 = "M4 latency + work"
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
COL = {"fp16": "#f47230", "int8_minmax": "#257de0"}
NAME = {"fp16": "FP16", "int8_minmax": "INT8"}


def load(path: Path) -> dict:
    return {(r["precision"], int(r["batch"])): (float(r["predicted_us"]), float(r["measured_us"]))
            for r in csv.DictReader(path.open()) if r["model"] == M4}


def main() -> None:
    d = REPO / "results/perf_model"
    g4, g3 = load(d / "predictions.csv"), load(d / "predictions_rtx3090.csv")
    keys = sorted(g4, key=lambda k: (k[0], k[1]))
    rows = []
    for k in keys:
        (p4, m4), (p3, m3) = g4[k], g3[k]
        rows.append({"precision": k[0], "batch": k[1], "pred_4090_us": p4, "meas_4090_us": m4, "pred_3090_us": p3,
                     "meas_3090_us": m3, "ratio_pred": f"{p3 / p4:.3f}", "ratio_meas": f"{m3 / m4:.3f}",
                     "ratio_error_pct": f"{100 * (p3 / p4 - m3 / m4) / (m3 / m4):+.1f}"})
    with (d / "cross_gpu.csv").open("w", newline="") as f:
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
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 5), facecolor=SURFACE, gridspec_kw={"width_ratios": [1, 1.15]})
    for ax in (a, b):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)

    # left: predicted vs. measured
    lo, hi = 200, 12000
    a.plot([lo, hi], [lo, hi], color=INK, lw=1)
    a.fill_between([lo, hi], [lo * 0.8, hi * 0.8], [lo * 1.2, hi * 1.2], color=GRID, alpha=0.6, lw=0, zorder=0)
    a.text(hi * 0.62, hi * 0.62 * 1.24, "±20%", fontsize=7.5, color=INK2, rotation=38)
    for gpu, data, marker in (("RTX 4090", g4, "o"), ("RTX 3090 (predicted first)", g3, "s")):
        for prec in COL:
            xs = [data[(prec, bb)][1] for bb in (1, 4, 16, 32)]
            ys = [data[(prec, bb)][0] for bb in (1, 4, 16, 32)]
            a.scatter(xs, ys, s=52, marker=marker, color=COL[prec] if marker == "o" else SURFACE,
                      edgecolor=COL[prec], linewidth=1.8, zorder=3, label=f"{gpu}, {NAME[prec]}")
    for k in keys:
        x, y = g3[k][1], g3[k][0]
        if k[0] == "fp16":
            a.annotate(f"b{k[1]}", (x, y), xytext=(6, -10), textcoords="offset points", fontsize=7, color=INK2)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(lo, hi)
    a.set_ylim(lo, hi)
    a.set_xlabel("measured latency, CUDA graph (µs)")
    a.set_ylabel("predicted latency, model M4 (µs)")
    a.set_title("Prediction vs. measurement on both GPUs", loc="left", fontsize=10, color=INK)
    a.legend(frameon=False, fontsize=7.5, loc="upper left")

    # right: the what-if question, how much slower is the 3090
    x = range(len(keys))
    w = 0.38
    rp = [float(r["ratio_pred"]) for r in rows]
    rm = [float(r["ratio_meas"]) for r in rows]
    b.bar([i - w / 2 for i in x], rp, width=w * 0.95, color="#c6dbf5", label="predicted (what-if row)", zorder=2)
    b.bar([i + w / 2 for i in x], rm, width=w * 0.95, color="#184f95", label="measured", zorder=2)
    for i, (p, m) in enumerate(zip(rp, rm)):
        b.text(i - w / 2, p + 0.02, f"{p:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
        b.text(i + w / 2, m + 0.02, f"{m:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
    b.axhline(1, color=INK, lw=1)
    b.set_xticks(list(x), [f"{NAME[p]}\nb{bb}" for p, bb in keys], fontsize=8)
    b.set_ylim(0, max(rp + rm) * 1.18)
    b.set_ylabel("RTX 3090 latency / RTX 4090 latency")
    b.set_title("What-if \"RTX 3090\": how much slower than the 4090?", loc="left", fontsize=10, color=INK)
    b.legend(frameon=False, fontsize=8, loc="upper left")

    fig.suptitle("Latency model M4 across GPUs: the RTX 3090 prediction was committed before measuring it",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.01, "Model inputs: each GPU's microbenchmarks (results/ceilings.csv) + the RTX 4090 engine "
             "structure. Measured: C++ runtime, CUDA graph, results/graph/bench.csv. Source: "
             "results/perf_model/cross_gpu.csv", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(d / "cross_gpu.png", dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()
