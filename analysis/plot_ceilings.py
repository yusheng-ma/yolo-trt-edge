#!/usr/bin/env python3
"""Plot measured GPU ceilings next to whitepaper specs (latest run per GPU and metric).

Three panels per GPU, one unit each (no dual axes): memory bandwidth (GB/s),
math throughput (TFLOPS / TOPS), per-kernel overhead (µs).

Reads results/ceilings.csv, writes results/ceilings.png.
"""
from __future__ import annotations

import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MEASURED, SPEC = "#2a78d6", "#a9a8a2"  # series slot 1; spec = neutral reference
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"

PANELS = [
    ("Memory bandwidth (GB/s)", [("dram_read_bandwidth", "DRAM read"), ("dram_copy_bandwidth", "DRAM copy\n(read+write)"),
                                 ("l2_copy_bandwidth", "L2-resident\ncopy")]),
    ("Math throughput (TFLOPS / TOPS)", [("fp32_tflops", "FP32\n(no TF32)"),
                                         ("fp16_tensor_fp32acc_tflops", "FP16 tensor\nFP32 acc"),
                                         ("fp16_tensor_fp16acc_tflops", "FP16 tensor\nFP16 acc"),
                                         ("int8_tensor_tops", "INT8 tensor")]),
    ("Per-kernel overhead (µs)", [("kernel_overhead_python_us", "tiny kernel,\nPython launch"),
                                                    ("kernel_overhead_graph_us", "tiny kernel,\nCUDA graph")]),
]


def main() -> None:
    rows = list(csv.DictReader((REPO / "results/ceilings.csv").open()))
    latest = {}
    for r in rows:  # file is append-only, so later rows win
        latest[(r["gpu"], r["metric"])] = r
    gpus = sorted({g for g, _ in latest})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK, "ytick.color": INK2})
    fig, axes = plt.subplots(len(gpus), 3, figsize=(12, 3.6 * len(gpus) + 0.6), squeeze=False,
                             gridspec_kw={"width_ratios": [3, 4, 2.2]}, facecolor=SURFACE)
    for gi, gpu in enumerate(gpus):
        for pi, (title, metrics) in enumerate(PANELS):
            ax = axes[gi][pi]
            ax.set_facecolor(SURFACE)
            present = [(m, lab) for m, lab in metrics if (gpu, m) in latest]
            xs = range(len(present))
            meas = [float(latest[(gpu, m)]["measured"]) for m, _ in present]
            spec = [float(latest[(gpu, m)]["spec"]) if latest[(gpu, m)]["spec"] else None for m, _ in present]
            has_spec = any(v is not None for v in spec)
            w = 0.36 if has_spec else 0.5
            off = w / 2 + 0.02 if has_spec else 0
            ax.bar([x - off for x in xs], meas, width=w, color=MEASURED, edgecolor=SURFACE, linewidth=2,
                   label="measured")
            if has_spec:
                ax.bar([x + off for x, v in zip(xs, spec) if v is not None], [v for v in spec if v is not None],
                       width=w, color=SPEC, edgecolor=SURFACE, linewidth=2, label="whitepaper spec")
            top = max(meas + [v for v in spec if v is not None])
            for x, v, sv in zip(xs, meas, spec):
                txt = f"{v:.0f}" if v >= 10 else f"{v:.2f}"
                ax.text(x - off, v + top * 0.015, txt, ha="center", va="bottom", fontsize=7.5, color=INK)
                if sv:
                    ax.text(x + off, sv + top * 0.015, f"{sv:g}", ha="center", va="bottom", fontsize=7.5, color=INK2)
            ticks = [lab + (f"\n{100 * v / sv:.0f}% of spec" if sv else "")
                     for (_, lab), v, sv in zip(present, meas, spec)]
            ax.set_xticks(list(xs), ticks)
            ax.set_ylim(0, top * 1.22)
            ax.set_title(title, fontsize=9, loc="left", color=INK)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if pi == 0:
                ax.set_ylabel(gpu.replace("NVIDIA GeForce ", ""), fontsize=10, color=INK)
            if gi == 0 and pi == 1:
                ax.legend(frameon=False, fontsize=8, loc="upper left")
        r0 = latest[(gpu, "dram_read_bandwidth")]
        axes[gi][2].text(1.0, -0.32, f"commit {r0['commit']}, {r0['date']}, SM clock median {r0['sm_clock_mhz_median']} MHz "
                         "(not locked)", transform=axes[gi][2].transAxes, ha="right", fontsize=7, color=INK2)
    fig.suptitle("Measured GPU ceilings vs. whitepaper specs (dense peaks at boost clock)", x=0.01, ha="left",
                 fontsize=10.5, color=INK)
    fig.text(0.01, 0.005, "Source: results/ceilings.csv (analysis/ceilings.py); specs: analysis/gpu_specs.csv. "
             "L2-resident copy is a lower bound (small copies still pay launch overhead).", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out = REPO / "results/ceilings.png"
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    print(f"wrote {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
