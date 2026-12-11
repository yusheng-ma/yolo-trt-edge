#!/usr/bin/env python3
"""What-if studies with the latency model (M4, analysis/perf_model.py): change one hardware parameter
at a time and predict YOLO11n latency at batch 1 and batch 32 (FP16 and INT8).

Baseline: RTX 4090 measured ceilings + the RTX 4090 engine structure. Scenarios:
    half bandwidth      DRAM and L2 bandwidth x 0.5
    2x INT8 math        INT8 tensor throughput x 2
    2x all math         every math peak x 2
    half per-kernel cost alpha * k x 0.5: half the per-kernel latency floor or half the kernels (more
                        layer fusion); the same term in M4, so one scenario
    RTX 3090            measured RTX 3090 ceilings (same engine structure)
Predictions only (M4 under-predicts the 4090 CUDA-graph measurement by 12-37%, results/perf_model/
predictions.csv); read the relative changes, not the absolute values.

Writes results/perf_model/what_if.csv, what_if.png, and what_if_vs_measured.png: the same table with the
measured numbers next to the predictions where a measurement exists (RTX 4090 baseline and RTX 3090,
CUDA graph, results/graph/bench.csv); the other scenarios are hypothetical hardware.
"""
from __future__ import annotations

import copy
import csv
from pathlib import Path

from perf_model import MODELS, hw_params, load_layers, predict

REPO = Path(__file__).resolve().parents[1]
M4 = MODELS[-1]


def scenarios(base: dict) -> list[tuple[str, dict, float]]:
    """(name, hw, kernel scale)."""
    out = [("RTX 4090 (baseline)", base, 1.0)]
    h = copy.deepcopy(base)
    h["bw_dram"] *= 0.5
    h["bw_l2"] *= 0.5
    out.append(("half bandwidth", h, 1.0))
    h = copy.deepcopy(base)
    h["peak"]["int8"] *= 2
    out.append(("2x INT8 math", h, 1.0))
    h = copy.deepcopy(base)
    h["peak"] = {k: v * 2 for k, v in h["peak"].items()}
    out.append(("2x all math", h, 1.0))
    out.append(("half per-kernel cost (fusion)", base, 0.5))
    out.append(("RTX 3090 (measured ceilings)", hw_params("NVIDIA GeForce RTX 3090"), 1.0))
    return out


def main() -> None:
    base = hw_params("NVIDIA GeForce RTX 4090")
    rows = []
    for prec in ("fp16", "int8_minmax"):
        layers = load_layers(f"yolo11n_640_{prec}_rtx4090")
        for b in (1, 32):
            ref = None
            for name, hw, kscale in scenarios(base):
                ls = [dict(l, kernels=l["kernels"] * kscale) for l in layers]
                t = predict(ls, hw, b)[0][M4]
                ref = ref or t
                rows.append({"precision": prec, "batch": b, "scenario": name, "predicted_us": f"{t:.1f}",
                             "change_pct": f"{100 * (t - ref) / ref:+.1f}"})
    out = REPO / "results/perf_model/what_if.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['precision']:<12s} b{r['batch']:<3d} {r['scenario']:<30s} {r['predicted_us']:>8s} µs  "
              f"{r['change_pct']:>7s}%")
    plot(rows, out.with_suffix(".png"))
    plot_vs_measured(rows, out.parent / "what_if_vs_measured.png")


def plot(rows: list[dict], path: Path) -> None:
    """The what-if table as an image: one row per scenario, one column per (precision, batch)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
    FASTER, SLOWER = "#00a888", "#f47230"
    names = list(dict.fromkeys(r["scenario"] for r in rows))
    cols = [(p, b) for p in ("fp16", "int8_minmax") for b in (1, 32)]
    col_labels = [f"{'FP16' if p == 'fp16' else 'INT8'}\nbatch {b}" for p, b in cols]
    cell = {(r["scenario"], r["precision"], r["batch"]): r for r in rows}

    text, colors = [], []
    for n in names:
        trow, crow = [], []
        for p, b in cols:
            r = cell[(n, p, b)]
            if n == names[0]:
                trow.append(f"{float(r['predicted_us']):,.0f} µs")
                crow.append(SURFACE)
            else:
                v = float(r["change_pct"])
                trow.append(f"{v:+.0f}%")
                # tint by size of the change: white at 0, full color at |change| >= 80%
                a = min(abs(v) / 80, 1) * 0.85
                base = mcolors.to_rgb(FASTER if v < 0 else SLOWER)
                crow.append(tuple(1 - a * (1 - c) for c in base))
        text.append(trow)
        colors.append(crow)

    fig, ax = plt.subplots(figsize=(9.5, 3.6), facecolor=SURFACE)
    ax.axis("off")
    tab = ax.table(cellText=text, cellColours=colors, rowLabels=names, colLabels=col_labels, loc="center",
                   cellLoc="center", rowLoc="right")
    tab.auto_set_font_size(False)
    tab.set_fontsize(9.5)
    tab.scale(1, 2.0)
    for (ri, ci), c in tab.get_celld().items():
        c.set_edgecolor(GRID)
        c.get_text().set_color(INK)
        if ri == 0:
            c.set_facecolor(SURFACE)
            c.get_text().set_fontweight("bold")
            c.set_height(c.get_height() * 1.4)
        if ci == -1:
            c.set_facecolor(SURFACE)
            c.set_edgecolor(SURFACE)
        if ri == 1 and ci >= 0:
            c.get_text().set_fontweight("bold")
    fig.suptitle("What-if: change one hardware parameter, predicted YOLO11n latency (model M4, RTX 4090 baseline)",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.text(0.01, 0.02, "First row: predicted baseline latency. Other rows: change vs. baseline (green = faster, "
             "orange = slower). Predictions, not measurements;\nM4 under-predicts measured latency by 12-37% on the "
             "RTX 4090, so read relative changes. Source: results/perf_model/what_if.csv", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(path, dpi=150, facecolor=SURFACE)


def measured() -> dict:
    """(gpu tag, precision, batch) -> CUDA-graph median latency µs."""
    out = {}
    for r in csv.DictReader((REPO / "results/graph/bench.csv").open()):
        if r["mode"] == "graph":
            tag = "4090" if "4090" in r["gpu"] else "3090" if "3090" in r["gpu"] else None
            if tag:
                out[(tag, r["precision"], int(r["batch"]))] = float(r["median_us"])
    return out


def plot_vs_measured(rows: list[dict], path: Path) -> None:
    """What-if table with 'predicted / measured' in each cell; n/a where the hardware does not exist."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
    FASTER, SLOWER, NA = "#00a888", "#f47230", "#f1f0ec"
    meas = measured()
    names = list(dict.fromkeys(r["scenario"] for r in rows))
    cols = [(p, b) for p in ("fp16", "int8_minmax") for b in (1, 32)]
    col_labels = [f"{'FP16' if p == 'fp16' else 'INT8'}, batch {b}\npredicted  |  measured" for p, b in cols]
    cell = {(r["scenario"], r["precision"], r["batch"]): r for r in rows}

    def tint(v: float):
        a = min(abs(v) / 80, 1) * 0.85
        base = mcolors.to_rgb(FASTER if v < 0 else SLOWER)
        return tuple(1 - a * (1 - c) for c in base)

    text, colors = [], []
    for n in names:
        trow, crow = [], []
        for p, b in cols:
            pred = cell[(n, p, b)]
            m4090 = meas.get(("4090", p, b))
            if n == names[0]:
                trow.append(f"{float(pred['predicted_us']):,.0f} µs  |  {m4090:,.0f} µs")
                crow.append(SURFACE)
            elif "3090" in n:
                m3090 = meas.get(("3090", p, b))
                mv = 100 * (m3090 / m4090 - 1)
                trow.append(f"{float(pred['change_pct']):+.0f}%  |  {mv:+.0f}%")
                crow.append(tint(mv))
            else:
                trow.append(f"{float(pred['change_pct']):+.0f}%  |  n/a")
                crow.append(NA)
        text.append(trow)
        colors.append(crow)

    fig, ax = plt.subplots(figsize=(11.5, 3.9), facecolor=SURFACE)
    ax.axis("off")
    tab = ax.table(cellText=text, cellColours=colors, rowLabels=names, colLabels=col_labels, loc="center",
                   cellLoc="center", rowLoc="right")
    tab.auto_set_font_size(False)
    tab.set_fontsize(9.5)
    tab.scale(1, 2.0)
    for (ri, ci), c in tab.get_celld().items():
        c.set_edgecolor(GRID)
        c.get_text().set_color(INK)
        if ri == 0:
            c.set_facecolor(SURFACE)
            c.get_text().set_fontweight("bold")
            c.set_height(c.get_height() * 1.4)
        if ci == -1:
            c.set_facecolor(SURFACE)
            c.set_edgecolor(SURFACE)
        if ri == 1 and ci >= 0:
            c.get_text().set_fontweight("bold")
    fig.suptitle("What-if vs. measurement: model M4 prediction  |  measured latency (CUDA graph)", x=0.01,
                 ha="left", fontsize=10.5, color=INK)
    fig.text(0.01, 0.02, "First row: latency. Other rows: change vs. the RTX 4090 baseline (each side vs. its own "
             "baseline). Colored cells: tint by the measured change.\nGrey n/a: hypothetical hardware, no "
             "measurement possible. The RTX 3090 prediction was committed before measuring (c821f26). Sources: "
             "results/perf_model/what_if.csv, results/graph/bench.csv", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(path, dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()
