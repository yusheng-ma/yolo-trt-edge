#!/usr/bin/env python3
"""Summarize and plot the per-group INT8 sensitivity sweep (scripts/sweep_sensitivity.py).

Per group (that group INT8, everything else FP16):
    cost = mAP50-95 change vs. all-FP16 on the same val2017 subset (ranking only)
    gain = median latency change vs. the mean of all FP16 reference runs (negative = faster)
The spread of the repeated FP16 runs is drawn as a noise band: latency changes inside it
cannot be told apart from run-to-run variation.

Writes results/sensitivity/sensitivity.csv and results/sensitivity/sensitivity.png.
"""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODES = {
    # dir, baseline variant, drift-repeat variant, sign words
    "one-int8": dict(dir="results/sensitivity", base="sens_ref_all-FP16", rep="sens_ref_fp16_repeat",
                     base_name="all-FP16", what="only this group is INT8 (rest FP16)",
                     cost_t="Cost: accuracy lost when only this group is INT8",
                     gain_t="Gain: latency change when only this group is INT8"),
    "one-fp16": dict(dir="results/sensitivity_loo", base="loo_ref_all-INT8", rep="loo_ref_int8_repeat",
                     base_name="all-INT8", what="only this group is FP16 (every other conv/matmul INT8)",
                     cost_t="Recovery: accuracy regained by reverting this group to FP16",
                     gain_t="Cost: latency added by reverting this group to FP16"),
}
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
COST, FASTER, SLOWER, BAND = "#2a78d6", "#1baf7a", "#eb6834", "#e4e3df"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=list(MODES), default="one-int8")
    args = ap.parse_args()
    M = MODES[args.mode]
    D = REPO / M["dir"]
    E = {r["variant"]: r for r in csv.DictReader((D / "eval_subset.csv").open())}
    B = list(csv.DictReader((D / "bench.csv").open()))
    G = list(csv.DictReader((D / "groups.csv").open()))
    lat = {}
    for r in B:
        lat.setdefault(r["variant"], []).append(float(r["median_ms"]))
    refs = lat[M["base"]] + lat.get(M["rep"], [])
    l0 = statistics.mean(refs)
    lo, hi = (min(refs) - l0) * 1000, (max(refs) - l0) * 1000
    m0 = float(E[M["base"]]["mAP50_95"])
    n_img = E[M["base"]]["n_images"]
    # full val2017 re-eval (scripts/eval_full.sh), if present: plot that instead of the subset
    F, f0 = {}, None
    if (D / "eval_full.csv").exists():
        for r in csv.DictReader((D / "eval_full.csv").open()):
            v = r["variant"].removeprefix("trt_yolo11n_640_").removeprefix("int8_minmax_").rsplit("_", 1)[0]
            F[v] = r
        F[f"{D.name.replace('sensitivity_loo', 'loo').replace('sensitivity', 'sens')}_ref_all-FP16"] = F.get("fp16")
        f0 = float(F[M["base"]]["mAP50_95"]) if M["base"] in F else None

    rows = []
    for g in G:
        v = g["variant"]
        if v == M["base"] or v not in E:  # reference / groups without conv-matmul (skipped)
            continue
        rows.append({"group": g["group"], "variant": v, "int8_layers_forced": g["int8_layers_forced"],
                     "mAP50_95_subset": E[v]["mAP50_95"], "d_mAP_points": f"{100 * (float(E[v]['mAP50_95']) - m0):.2f}",
                     **({"mAP50_95_full": F[v]["mAP50_95"],
                         "d_mAP_full_points": f"{100 * (float(F[v]['mAP50_95']) - f0):.2f}",
                         "full_eval_commit": F[v]["commit"]} if f0 is not None else {}),
                     "median_ms": f"{lat[v][0]:.4f}", "d_latency_us": f"{1000 * (lat[v][0] - l0):.1f}",
                     "inside_noise_band": lo <= 1000 * (lat[v][0] - l0) <= hi,
                     "eval_commit": E[v]["commit"], "bench_commit": next(r["commit"] for r in B if r["variant"] == v)})
    with (D / "sensitivity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})
    n = len(rows)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 0.26 * n + 2.2), sharey=True, facecolor=SURFACE)
    y = list(range(n))[::-1]
    short = lambda g: g.replace(" (dfl, decode)", " (dfl)")
    if args.mode == "one-int8":
        labels = [f"{short(r['group'])}  ({r['int8_layers_forced']} conv/matmul)" for r in rows]
    else:  # forced count there = INT8 layers elsewhere, not this group's size
        labels = [short(r["group"]) for r in rows]
    for ax in (a1, a2):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="x", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.axvline(0, color=INK2, lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    full = f0 is not None
    dm = [float(r["d_mAP_full_points" if full else "d_mAP_points"]) for r in rows]
    a1.barh(y, dm, color=COST, height=0.62, edgecolor=SURFACE, linewidth=1)
    for yi, v in zip(y, dm):
        a1.text(v - 0.02 if v < 0 else v + 0.02, yi, f"{v:+.2f}", va="center", ha="right" if v < 0 else "left",
                fontsize=7, color=INK)
    a1.set_yticks(y, labels, fontsize=7.5)
    a1.set_xlabel(f"mAP50-95 change (points) vs. {M['base_name']}, "
                  + ("all 5000 val2017 images" if full else f"first {n_img} val images"))
    a1.set_title(M["cost_t"], loc="left", fontsize=9.5, color=INK)
    a1.set_xlim(min(0, min(dm)) * 1.25 - 0.1, max(0.15, max(dm) * 1.3) + 0.1)

    dl = [float(r["d_latency_us"]) for r in rows]
    a2.axvspan(lo, hi, color=BAND, zorder=0)
    a2.text(hi + 0.3, y[0] + 0.6, f"{M['base_name']} run-to-run spread ({len(refs)} runs)", fontsize=7, color=INK2,
            va="bottom")
    a2.barh(y, dl, color=[FASTER if v < 0 else SLOWER for v in dl], height=0.62, edgecolor=SURFACE, linewidth=1)
    for yi, v in zip(y, dl):
        a2.text(v + (0.4 if v >= 0 else -0.4), yi, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right",
                fontsize=7, color=INK)
    a2.set_xlabel(f"latency change (µs) vs. mean {M['base_name']} {l0 * 1000:.1f} µs   (negative = faster)")
    a2.set_title(M["gain_t"], loc="left", fontsize=9.5, color=INK)
    span = max(abs(min(dl + [lo])), abs(max(dl + [hi])))
    a2.set_xlim(-span * 1.3, span * 1.3)
    fig.suptitle(f"Per-group INT8 sensitivity on RTX 4090: {M['what']}, minmax calibration",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.text(0.01, 0.005, ("" if full else "Subset mAP is for ranking only (final numbers use all 5000 images). ")
             + "Latency: run_benchmark "
             f"median, batch 1. Source: {M['dir']}/sensitivity.csv", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(D / "sensitivity.png", dpi=130, facecolor=SURFACE)
    print(f"wrote {M['dir']}/sensitivity.csv, sensitivity.png")
    print(f"{M['base_name']} ref mean {l0 * 1000:.1f} µs, spread {lo:+.1f}..{hi:+.1f} µs over {len(refs)} runs; subset mAP {m0:.4f}")


if __name__ == "__main__":
    main()
