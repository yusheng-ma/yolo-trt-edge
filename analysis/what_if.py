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

Writes results/perf_model/what_if.csv and results/perf_model/what_if.png.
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


def plot(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
    FASTER, SLOWER = "#00a888", "#f47230"
    names = list(dict.fromkeys(r["scenario"] for r in rows))[1:]  # skip the baseline row
    panels = [(p, b) for p in ("fp16", "int8_minmax") for b in (1, 32)]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.8), facecolor=SURFACE, sharey=True)
    for ax, (p, b) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        sub = {r["scenario"]: r for r in rows if r["precision"] == p and r["batch"] == b}
        vals = [float(sub[n]["change_pct"]) for n in names]
        y = list(range(len(names)))[::-1]
        ax.barh(y, vals, color=[FASTER if v < 0 else SLOWER for v in vals], height=0.6, zorder=2)
        for yi, v in zip(y, vals):
            ax.text(v + (2 if v >= 0 else -2), yi, f"{v:+.0f}%", va="center", ha="left" if v >= 0 else "right",
                    fontsize=7.5, color=INK)
        ax.axvline(0, color=INK, lw=1)
        ax.set_xlim(-70, 115)
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for s_ in ("top", "right", "left"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(length=0)
        base = next(r for r in rows if r["precision"] == p and r["batch"] == b)
        ax.set_title(f"{'FP16' if p == 'fp16' else 'INT8'}, batch {b}\n(baseline {float(base['predicted_us']):,.0f} µs)",
                     fontsize=9, color=INK)
        ax.set_xlabel("predicted latency change", fontsize=8)
    axes[0].set_yticks(list(range(len(names)))[::-1], names, fontsize=8.5)
    fig.suptitle("What-if: one hardware parameter at a time (latency model M4, RTX 4090 baseline)", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.text(0.01, 0.01, "Predictions, not measurements. M4 under-predicts the measured RTX 4090 latency by 12-37%; "
             "read relative changes. Source: results/perf_model/what_if.csv", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()
