#!/usr/bin/env python3
"""Plots from the Nsight Systems kernel traces (results/nsys/<engine>_kernels.csv).

Figure 1 results/nsys/kernels_blocks.png
    left : thread blocks derived from tactic names (analysis/roofline.py) vs. measured grid size
    right: conv layers by measured waves (blocks / SMs), per engine
Figure 2 results/nsys/kernels_timeline.png
    one inference on the GPU: every kernel as a bar from start to end, colored by layer type;
    white space between bars = GPU idle between kernels. Full span per engine + a zoomed window.

Example:
    python analysis/plot_kernels.py --engines yolo11n_640_fp16_rtx4090 yolo11n_640_int8_minmax_rtx4090
"""
from __future__ import annotations

import argparse
import collections
import csv
from pathlib import Path

from plot_layer_types import COLORS as TYPE_COLORS, GROUPS, group_of, label_of

REPO = Path(__file__).resolve().parents[1]
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834"]  # categorical slots 1, 2 (one per engine)
SMS = {"NVIDIA GeForce RTX 4090": 128, "NVIDIA GeForce RTX 3090": 82}
WAVE_BINS = [(0, 0.25, "< 0.25"), (0.25, 0.5, "0.25–0.5"), (0.5, 1, "0.5–1"), (1, 2, "1–2"), (2, 1e9, "≥ 2")]


def load(engine: str):
    K = list(csv.DictReader((REPO / f"results/nsys/{engine}_kernels.csv").open()))
    R = {r["name"]: r for r in csv.DictReader((REPO / f"results/roofline/{engine}_roofline.csv").open())}
    T = {r["name"]: r["type"] for r in csv.DictReader((REPO / f"results/layers/{engine}.csv").open())}
    gpu = [r for r in csv.DictReader((REPO / "results/nsys/summary.csv").open()) if r["engine"] == engine][-1]["gpu"]
    by = collections.defaultdict(list)
    for k in K:
        by[k["layer"]].append(k)
    conv = []
    for name, r in R.items():
        if r["flops_kind"] != "conv" or not by.get(name):
            continue
        main = max(by[name], key=lambda k: float(k["duration_us"]))
        conv.append({"name": name, "derived": int(r["ctas"]) if r["ctas"] else None, "measured": int(main["ctas"])})
    return K, T, conv, gpu


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engines", nargs="+",
                    default=["yolo11n_640_fp16_rtx4090", "yolo11n_640_int8_minmax_rtx4090"])
    args = ap.parse_args()
    data = {e: load(e) for e in args.engines}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

    def style(ax):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    # ---------------- figure 1 ----------------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=SURFACE, gridspec_kw={"width_ratios": [1, 1.25]})
    style(a1)
    style(a2)
    lo, hi = 5, 2000
    a1.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
    a1.text(hi * 0.8, hi * 0.55, "derived = measured", rotation=45, fontsize=7.5, color=INK2, ha="right")
    notes = []
    for (e, (_, _, conv, gpu)), col in zip(data.items(), SERIES):
        pts = [c for c in conv if c["derived"]]
        ok = sum(1 for c in pts if c["derived"] == c["measured"])
        a1.scatter([c["derived"] for c in pts], [c["measured"] for c in pts], s=26, color=col, edgecolors=SURFACE,
                   linewidths=1.2, label=f"{label_of(e)}: {ok}/{len(pts)} match", zorder=3)
        for c in pts:
            if c["derived"] != c["measured"]:
                a1.annotate(f"{c['name'].split(' ')[0]}\nderived {c['derived']}, measured {c['measured']}",
                            (c["derived"], c["measured"]), xytext=(-40, -60), textcoords="offset points",
                            fontsize=7, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
        sms = SMS[gpu]
        notes.append(sms)
    a1.axhline(notes[0], color=INK2, lw=0.8, ls=":")
    a1.text(lo * 1.1, notes[0] * 1.1, f"{notes[0]} SMs = 1 wave", fontsize=7.5, color=INK2)
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_xlim(lo, hi)
    a1.set_ylim(lo, hi)
    a1.set_xlabel("thread blocks derived from tactic name")
    a1.set_ylabel("thread blocks measured (nsys grid size)")
    a1.legend(frameon=False, fontsize=7.8, loc="upper left")
    a1.set_title("Check: derived vs. measured blocks per conv layer", loc="left", fontsize=9.5, color=INK)

    width = 0.38
    for i, ((e, (_, _, conv, gpu)), col) in enumerate(zip(data.items(), SERIES)):
        sms = SMS[gpu]
        counts = [sum(1 for c in conv if b0 <= c["measured"] / sms < b1) for b0, b1, _ in WAVE_BINS]
        xs = [j + (i - 0.5) * width for j in range(len(WAVE_BINS))]
        under = sum(counts[:3])
        a2.bar(xs, counts, width=width * 0.95, color=col, edgecolor=SURFACE, linewidth=2,
               label=f"{label_of(e)}: {under} of {len(conv)} conv layers under 1 wave")
        for x, c in zip(xs, counts):
            a2.text(x, c + 0.6, str(c), ha="center", fontsize=7.5, color=INK)
    a2.axvline(2.5, color=INK, lw=1, ls="--")
    a2.set_ylim(0, a2.get_ylim()[1] * 1.25)
    a2.text(2.58, a2.get_ylim()[1] * 0.55, "← some SMs idle | every SM\n     busy in wave 1 →", fontsize=7.5,
            color=INK, va="top")
    a2.set_xticks(range(len(WAVE_BINS)), [f"{l} waves" for _, _, l in WAVE_BINS])
    a2.set_ylabel("conv layers")
    a2.legend(frameon=False, fontsize=7.8, loc="upper right")
    a2.set_title("Conv layers by measured waves (blocks / SMs)", loc="left", fontsize=9.5, color=INK)
    fig.suptitle("Thread blocks per conv layer, measured with Nsight Systems (RTX 4090, batch 1)", x=0.01, ha="left",
                 fontsize=10.5, color=INK)
    fig.text(0.01, 0.01, "Measured = gridX·gridY·gridZ of the layer's main kernel in one traced inference. "
             "Source: results/nsys/*_kernels.csv, results/roofline/*_roofline.csv", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out1 = REPO / "results/nsys/kernels_blocks.png"
    fig.savefig(out1, dpi=130, facecolor=SURFACE)

    # ---------------- figure 2: timeline ----------------
    n = len(data)
    fig, axes = plt.subplots(n + 1, 1, figsize=(12, 1.25 * (n + 1) + 1.6), facecolor=SURFACE,
                             gridspec_kw={"height_ratios": [1] * n + [1.2]})
    span_max = max(float(K[-1]["start_us"]) + float(K[-1]["duration_us"]) for K, _, _, _ in data.values())

    def strip(ax, K, T, x0, x1, label):
        ax.set_facecolor("#ffffff")
        for k in K:
            s, d = float(k["start_us"]), float(k["duration_us"])
            if s + d < x0 or s > x1:
                continue
            g = group_of(T.get(k["layer"], "")) or "Other"
            ax.broken_barh([(s, d)], (0, 1), facecolors=TYPE_COLORS[g], edgecolors="none")
        ax.set_xlim(x0, x1)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8.5, color=INK)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)

    for ax, (e, (K, T, _, _)) in zip(axes, data.items()):
        busy = sum(float(k["duration_us"]) for k in K)
        span = float(K[-1]["start_us"]) + float(K[-1]["duration_us"])
        strip(ax, K, T, 0, span_max, f"{label_of(e)}\n{len(K)} kernels")
        ax.text(span + 4, 0.5, f"{span:.0f} µs span\nGPU busy {100 * busy / span:.0f}%", va="center", fontsize=7.5,
                color=INK2)
    K0, T0, _, _ = next(iter(data.values()))
    z0 = 250.0
    strip(axes[-1], K0, T0, z0, z0 + 60, f"zoom: {label_of(next(iter(data)))}\n{z0:.0f}–{z0 + 60:.0f} µs")
    gaps = [(float(k["start_us"]), float(k["gap_before_us"])) for k in K0 if k["gap_before_us"]]
    for s, g in gaps:
        if z0 <= s <= z0 + 60 and g >= 0.3:
            axes[-1].text(s - g / 2, 1.04, f"{g:.1f}", ha="center", fontsize=6.3, color=INK2)
    axes[-1].set_xlabel("time since first kernel of the inference (µs)")
    for ax in axes[:-1]:
        ax.set_xlabel("")
    axes[0].legend(handles=[Patch(color=TYPE_COLORS[g], label=g) for g in GROUPS], ncol=4, frameon=False,
                   fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.02))
    fig.suptitle("One inference on the GPU, kernel by kernel (white = GPU idle between kernels)", x=0.01, ha="left",
                 fontsize=10.5, color=INK, y=0.995)
    fig.text(0.01, 0.01, "Zoom labels: idle gap before a kernel in µs (gaps ≥ 0.3 µs). Nsight Systems trace, last of 20 "
             "synchronous inferences. Source: results/nsys/*_kernels.csv", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 0.93, 0.95))
    out2 = REPO / "results/nsys/kernels_timeline.png"
    fig.savefig(out2, dpi=130, facecolor=SURFACE)
    print(f"wrote {out1.relative_to(REPO)}, {out2.relative_to(REPO)}")


if __name__ == "__main__":
    main()
