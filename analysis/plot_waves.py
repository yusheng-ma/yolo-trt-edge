#!/usr/bin/env python3
"""Visualize how conv layers map onto the GPU's SMs (thread blocks per layer vs. number of SMs).

Block counts are DERIVED, not measured: tile size from the TensorRT tactic name
(tilesizeMxNxK, implicit GEMM with M = output pixels, N = output channels), so
ctas = ceil(pixels / M_tile) * ceil(out_channels / N_tile). Split-K and several blocks per SM
are not modeled.

Outputs:
    results/roofline/<engine>_waves_examples.png   per-layer tiling + block-to-SM assignment
    results/roofline/<engine>_waves_all_convs.png  waves for every conv layer in network order

Example:
    python analysis/plot_waves.py --engine yolo11n_640_fp16_rtx4090
"""
from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
BUSY, IDLE = "#2a78d6", "#e4e3df"
UNDER, OVER = "#eb6834", "#2a78d6"  # categorical slots 2 / 1
WAVE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SMS = {"NVIDIA GeForce RTX 4090": 128, "NVIDIA GeForce RTX 3090": 82}

DEFAULT_LAYERS = ["/model.0/conv/Conv", "/model.8/cv2/conv/Conv", "/model.8/m.0/m/m.0/cv1/conv/Conv"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", default="yolo11n_640_fp16_rtx4090")
    ap.add_argument("--layers", nargs="+", default=DEFAULT_LAYERS, help="layer name prefixes for the example figure")
    args = ap.parse_args()

    roof = list(csv.DictReader((REPO / f"results/roofline/{args.engine}_roofline.csv").open()))
    lay = {r["name"]: r for r in csv.DictReader((REPO / f"results/layers/{args.engine}.csv").open())}
    gpu = [r for r in csv.DictReader((REPO / "results/layers/summary.csv").open()) if r["engine"] == args.engine][-1]["gpu"]
    sms = SMS[gpu]
    gname = gpu.replace("NVIDIA GeForce ", "")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

    # ---------------- figure 1: worked examples ----------------
    picks = []
    for pref in args.layers:
        r = next(r for r in roof if r["name"].startswith(pref) and r["waves"])
        L = lay[r["name"]]
        m = re.search(r"tilesize(\d+)x(\d+)x(\d+)", L["tactic"])
        _, cout, h, w = [int(x) for x in L["out_shapes"].split(";")[0].split("x")]
        tm, tn = int(m.group(1)), int(m.group(2))
        picks.append(dict(name=r["name"], short=pref, cout=cout, h=h, w=w, tm=tm, tn=tn,
                          rows=math.ceil(h * w / tm), cols=math.ceil(cout / tn), ctas=int(r["ctas"]),
                          waves=float(r["waves"]), us=float(r["measured_us"]), roof=float(r["t_roof_dram_us"])))

    fig, axes = plt.subplots(len(picks), 2, figsize=(12, 3.3 * len(picks)), facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [1.15, 1]})
    for (axL, axR), p in zip(axes, picks):
        for ax in (axL, axR):
            ax.set_facecolor(SURFACE)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        # Left: blocks laid out 40 per row, colored by the wave they run in.
        per_row = 40
        nrow = math.ceil(p["ctas"] / per_row)
        for b in range(p["ctas"]):
            wv = b // sms
            axL.add_patch(Rectangle((b % per_row, -(b // per_row)), 0.86, 0.86,
                                    color=WAVE_RAMP[min(wv, len(WAVE_RAMP) - 1)]))
        axL.set_xlim(-0.5, per_row + 0.5)
        axL.set_ylim(-max(nrow, 4) - 0.5, 1.6)
        axL.set_aspect("equal")
        axL.text(0, 1.25, f"{p['short']}", fontsize=9.5, color=INK, fontweight="bold")
        axL.text(0, -max(nrow, 4) - 0.2,
                 f"output {p['cout']} ch × {p['h']}×{p['w']} px = {p['h'] * p['w']:,} px;  tile {p['tm']} px × {p['tn']} ch\n"
                 f"⌈{p['h'] * p['w']:,} / {p['tm']}⌉ × ⌈{p['cout']} / {p['tn']}⌉ = {p['rows']} × {p['cols']} = "
                 f"{p['ctas']} thread blocks  (one square = one block, shade = wave)",
                 fontsize=7.8, color=INK2, va="top")
        # Right: SM grid 8 x 16; color = number of blocks it gets (round-robin).
        cols = 16
        for s in range(sms):
            nb = p["ctas"] // sms + (1 if s < p["ctas"] % sms else 0)
            c = IDLE if nb == 0 else WAVE_RAMP[min(nb, len(WAVE_RAMP)) - 1]
            axR.add_patch(Rectangle((s % cols, -(s // cols)), 0.88, 0.88, color=c))
            if nb:
                axR.text(s % cols + 0.44, -(s // cols) + 0.44, str(nb), ha="center", va="center", fontsize=6.5,
                         color="#ffffff" if nb >= 3 else INK)
        axR.set_xlim(-0.5, cols + 0.5)
        axR.set_ylim(-sms / cols - 0.6, 1.6)
        axR.set_aspect("equal")
        busy = min(p["ctas"], sms)
        axR.text(0, 1.25, f"{gname}: {sms} SMs — {busy} busy, {sms - busy} idle in the first wave",
                 fontsize=9, color=INK)
        axR.text(0, -sms / cols - 0.25,
                 f"waves = {p['ctas']} / {sms} = {p['waves']:.2f}   |   measured {p['us']:.2f} µs vs. "
                 f"roofline (DRAM) {p['roof']:.2f} µs  →  {p['us'] / p['roof']:.1f}× slower",
                 fontsize=7.8, color=INK2, va="top")
    fig.suptitle(f"How many SMs does a layer use? Thread blocks derived from the TensorRT tactic tile size "
                 f"({args.engine})", x=0.01, ha="left", fontsize=10, color=INK)
    fig.text(0.01, 0.005, "Number in an SM = blocks it runs (round-robin, 1 block per SM at a time assumed). Block "
             "counts are derived from tactic names, not measured; split-K not modeled. "
             f"Source: results/roofline/{args.engine}_roofline.csv", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    out1 = REPO / f"results/roofline/{args.engine}_waves_examples.png"
    fig.savefig(out1, dpi=130, facecolor=SURFACE)

    # ---------------- figure 2: every conv layer ----------------
    conv = [r for r in roof if r["flops_kind"] == "conv"]
    fig, ax = plt.subplots(figsize=(12, 4.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    xs, ys, cs, unknown = [], [], [], []
    for i, r in enumerate(conv):
        if r["waves"]:
            xs.append(i)
            ys.append(float(r["waves"]))
            cs.append(UNDER if float(r["waves"]) < 1 else OVER)
        else:
            unknown.append(i)
    ax.bar(xs, ys, color=cs, width=0.8, edgecolor=SURFACE, linewidth=0.5)
    for i in unknown:
        ax.plot([i], [0.012], marker="x", color=INK2, ms=5)
    ax.axhline(1, color=INK, lw=1, ls="--")
    n_under = sum(1 for y in ys if y < 1)
    ax.text(len(conv) - 0.5, 1.08, f"1 wave = {sms} blocks (every SM gets work)", ha="right", fontsize=8, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(0.01, max(ys) * 2)
    ax.set_xlim(-1, len(conv))
    # block boundaries as x tick labels
    blocks, last = [], None
    for i, r in enumerate(conv):
        if r["block"] != last:
            blocks.append((i, r["block"].replace("model.", "")))
            last = r["block"]
    ax.set_xticks([b[0] for b in blocks], [b[1] for b in blocks], fontsize=6.5, rotation=90)
    ax.set_xlabel("conv layers in network order (tick = first conv of YOLO block model.N)")
    ax.set_ylabel("waves = thread blocks / SMs (log)")
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.legend(handles=[Patch(color=UNDER, label=f"< 1 wave: {n_under} layers (some SMs idle)"),
                       Patch(color=OVER, label=f"≥ 1 wave: {len(ys) - n_under} layers"),
                       Line2D([], [], marker="x", ls="", color=INK2, label=f"no tile size in tactic: {len(unknown)} "
                                                                             "(depthwise conv)")],
              frameon=False, fontsize=8, loc="upper right", ncol=3, bbox_to_anchor=(1, 1.13))
    ax.set_title(f"{args.engine}: {len(conv)} conv layers, {len(ys)} with tile size, {n_under} under one wave",
                 loc="left", fontsize=10, color=INK, pad=22)
    fig.text(0.01, 0.01, "Derived from tactic tile sizes and output shapes (not measured). "
             f"Source: results/roofline/{args.engine}_roofline.csv (columns ctas, waves)", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out2 = REPO / f"results/roofline/{args.engine}_waves_all_convs.png"
    fig.savefig(out2, dpi=130, facecolor=SURFACE)
    print(f"wrote {out1.relative_to(REPO)}, {out2.relative_to(REPO)}")


if __name__ == "__main__":
    main()
