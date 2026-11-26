#!/usr/bin/env python3
"""Where does the time go, by layer type? Aggregates results/layers/<engine>.csv files.

Layer types are folded into four groups:
    Convolution : TensorRT conv kernels (CaskConvolution, CaskJitConv, CaskGemmConvolution)
    Reformat    : layout / precision conversions (no useful math)
    PointWise   : element-wise ops not fused into a conv (PointWiseV2, Scale)
    Other       : pooling, resize, softmax, matrix multiply, shuffle, generated kernels, ...

Writes results/layers/layer_types.csv and results/layers/layer_types.png.
Times are TensorRT-profiler medians (include per-layer sync overhead): compare shares,
not absolute values.

Example:
    python analysis/plot_layer_types.py                       # all *_rtx4090.csv layer tables
    python analysis/plot_layer_types.py --engines yolo11n_640_fp16_rtx3090 yolo11n_640_fp16_rtx4090
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LAYERS = REPO / "results/layers"

GROUPS = ["Convolution", "Reformat", "PointWise", "Other"]
# Validated categorical slots 1-4 (light surface); contrast WARN on 3/4 -> values are direct-labeled.
COLORS = {"Convolution": "#2a78d6", "Reformat": "#eb6834", "PointWise": "#1baf7a", "Other": "#eda100"}
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def group_of(layer_type: str) -> str | None:
    if layer_type in ("NoOp", "Constant"):
        return None  # no kernel launched
    if "Conv" in layer_type:
        return "Convolution"
    if layer_type == "Reformat":
        return "Reformat"
    if layer_type in ("PointWiseV2", "PointWise", "Scale"):
        return "PointWise"
    return "Other"


def label_of(stem: str) -> str:
    # yolo11n_640_int8_minmax_rtx4090 -> "INT8 minmax (rtx4090)"
    parts = stem.split("_")[2:]
    gpu = parts[-1]
    prec = " ".join(p.upper() if p in ("fp32", "fp16", "int8") else p for p in parts[:-1])
    return f"{prec} ({gpu})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engines", nargs="+", help="engine stems (default: all *_rtx4090 tables)")
    args = ap.parse_args()

    order = {"fp32": 0, "fp16": 1, "int8": 2}
    stems = args.engines or sorted(
        (p.stem for p in LAYERS.glob("yolo11n_*_rtx4090.csv")),
        key=lambda s: (order.get(s.split("_")[2], 9), s))

    table = []
    for stem in stems:
        agg = {g: [0, 0.0] for g in GROUPS}
        for r in csv.DictReader((LAYERS / f"{stem}.csv").open()):
            g = group_of(r["type"])
            if g:
                agg[g][0] += 1
                agg[g][1] += float(r["median_ms"]) * 1000
        total = sum(v[1] for v in agg.values())
        for g in GROUPS:
            table.append({"engine": stem, "group": g, "layers": agg[g][0], "time_us": round(agg[g][1], 1),
                          "share_pct": round(100 * agg[g][1] / total, 1)})

    out_csv = LAYERS / "layer_types.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["engine", "group", "layers", "time_us", "share_pct"])
        w.writeheader()
        w.writerows(table)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.75 * len(stems) + 1.9), sharey=True,
                             gridspec_kw={"width_ratios": [3, 2]}, facecolor=SURFACE)
    labels = [label_of(s) for s in stems]
    y = list(range(len(stems)))[::-1]
    for ax, key, xlabel in [(axes[0], "time_us", "time per inference (µs, TensorRT profiler median)"),
                            (axes[1], "layers", "number of layers (kernels launched)")]:
        ax.set_facecolor(SURFACE)
        left = [0.0] * len(stems)
        xmax = max(sum(r[key] for r in table if r["engine"] == s) for s in stems)
        for g in GROUPS:
            vals = [next(r[key] for r in table if r["engine"] == s and r["group"] == g) for s in stems]
            ax.barh(y, vals, left=left, height=0.56, color=COLORS[g], edgecolor=SURFACE, linewidth=2,
                    label=g)
            for yi, v, l0, s in zip(y, vals, left, stems):
                if v >= 0.07 * xmax:  # direct label only where it fits
                    txt = f"{v:.0f}"
                    if key == "time_us":
                        share = next(r["share_pct"] for r in table if r["engine"] == s and r["group"] == g)
                        txt += f"\n{share:.0f}%"
                    ax.text(l0 + v / 2, yi, txt, ha="center", va="center", fontsize=7.5, color=INK)
            left = [a + b for a, b in zip(left, vals)]
        for yi, tot in zip(y, left):
            ax.text(tot + xmax * 0.01, yi, f"{tot:.0f}", va="center", fontsize=8, color=INK2)
        ax.set_xlim(0, xmax * 1.1)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(y, labels)
    axes[0].legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, fontsize=8.5)
    fig.suptitle("YOLO11n TensorRT engines: time and layer count by layer type (batch 1, 640×640)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.text(0.01, 0.01, "Profiler times include per-layer sync overhead; compare shares across engines. "
             "NoOp/Constant layers (no kernel) excluded. Source: results/layers/layer_types.csv",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    out_png = LAYERS / "layer_types.png"
    fig.savefig(out_png, dpi=130, facecolor=SURFACE)
    print(f"wrote {out_csv.relative_to(REPO)}, {out_png.relative_to(REPO)}")


if __name__ == "__main__":
    main()
