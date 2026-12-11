#!/usr/bin/env python3
"""Part C Pareto plot: mAP50-95 vs. latency for every measured INT8/FP16 configuration.

Latency is shown relative to the all-INT8 (forced, minmax) engine measured in the same
benchmark session (mean of the reference runs right before and after), so sessions with a
few µs of drift are comparable. Absolute values are in the CSVs.

Inputs : results/mixed/{eval,bench,selection}.csv, results/modelopt/{eval,bench}.csv,
         results/coco_eval.csv (FP16, TensorRT-chosen minmax mAP).
Outputs: results/mixed/pareto.csv (one row per measured config, predicted vs. measured),
         results/mixed/pareto.png
"""
from __future__ import annotations

import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
METHOD_COLORS = {"B sensitivity": "#2a78d6", "C cost": "#eb6834", "D ILP": "#1baf7a"}


def rel_latency(path: Path, ref_variant: str) -> dict[str, tuple[float, float]]:
    """variant -> (median µs, µs vs. mean of the nearest all-INT8 reference runs before/after)."""
    rows = list(csv.DictReader(path.open()))
    out = {}
    for i, r in enumerate(rows):
        if r["variant"] == ref_variant:
            continue
        before = [float(x["median_ms"]) for x in rows[:i] if x["variant"] == ref_variant][-1:]
        after = [float(x["median_ms"]) for x in rows[i + 1:] if x["variant"] == ref_variant][:1]
        refs = before + after
        lat = 1000 * float(r["median_ms"])
        out[r["variant"]] = (lat, lat - 1000 * sum(refs) / len(refs))
    return out


def main() -> None:
    mx = {r["variant"]: float(r["mAP50_95"]) for r in csv.DictReader((R / "mixed/eval.csv").open())}
    lx = rel_latency(R / "mixed/bench.csv", "mix_ref_all-INT8")
    me = {r["variant"].removeprefix("trt_"): float(r["mAP50_95"]) for r in csv.DictReader((R / "modelopt/eval.csv").open())}
    ref_v = "yolo11n_640_int8_minmax_loo_ref_all-INT8_rtx4090"
    lm = rel_latency(R / "modelopt/bench.csv", ref_v)
    cc = {r["variant"]: float(r["mAP50_95"]) for r in csv.DictReader((R / "coco_eval.csv").open())}
    full = {r["variant"]: float(r["mAP50_95"]) for r in csv.DictReader((R / "sensitivity_loo/eval_full.csv").open())}
    m_int8 = full["trt_" + ref_v]

    refs = [  # name, mAP, µs vs. all-INT8, absolute µs
        ("FP16", cc["trt_yolo11n_640_fp16_rtx4090"], *lm["yolo11n_640_fp16_rtx4090"][::-1]),
        ("all-INT8 forced (A)", m_int8, 0.0, None),
        ("TensorRT-chosen INT8/FP16", cc["trt_yolo11n_640_int8_minmax_rtx4090"], *lm["yolo11n_640_int8_minmax_rtx4090"][::-1]),
        ("ModelOpt max", me["yolo11n_640_mo_max_int8_qdq_rtx4090"], *lm["yolo11n_640_mo_max_int8_qdq_rtx4090"][::-1]),
        ("ModelOpt entropy", me["yolo11n_640_mo_entropy_int8_qdq_rtx4090"], *lm["yolo11n_640_mo_entropy_int8_qdq_rtx4090"][::-1]),
    ]
    m_fp16 = refs[0][1]

    sel = list(csv.DictReader((R / "mixed/selection.csv").open()))
    rows = []
    for s in sel:
        if s["feasible"] != "True":
            continue
        v = "mix_" + "+".join(s["fp16_groups"].split())
        if v not in mx or v not in lx:
            print(f"not measured yet: {v}")
            continue
        rows.append({"method": s["method"], "budget_drop_points": s["budget_drop_points"], "variant": v,
                     "n_groups": s["n_groups"], "pred_mAP50_95": s["pred_mAP50_95"], "mAP50_95": f"{mx[v]:.4f}",
                     "drop_vs_fp16_points": f"{100 * (m_fp16 - mx[v]):.2f}",
                     "within_budget": 100 * (m_fp16 - mx[v]) <= float(s["budget_drop_points"]) + 1e-9,
                     "pred_cost_us": s["pred_cost_us"], "d_latency_us": f"{lx[v][1]:.1f}",
                     "median_us": f"{lx[v][0]:.1f}"})
    with (R / "mixed/pareto.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(10, 6.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.axhline(m_fp16 - 0.01, color=INK2, lw=0.8, ls="--")
    ax.text(ax.get_xlim()[0], m_fp16 - 0.01, "  FP16 − 1 point (target)", fontsize=7, color=INK2, va="bottom")

    # measured configs (dedupe: one marker per variant, colored by the methods that chose it)
    seen = {}
    for r in rows:
        seen.setdefault(r["variant"], []).append(r)
    for v, rs in seen.items():
        x, y = float(rs[0]["d_latency_us"]), float(rs[0]["mAP50_95"])
        for k, r in enumerate(rs):
            ax.scatter(x + 0.9 * k, y, s=46, color=METHOD_COLORS[r["method"]], edgecolor=SURFACE, linewidth=0.8,
                       zorder=3)
            # predicted (additive) position, hollow, linked to the measured one
            px, py = float(r["pred_cost_us"]), float(r["pred_mAP50_95"])
            ax.scatter(px, py, s=40, facecolor="none", edgecolor=METHOD_COLORS[r["method"]], linewidth=1, zorder=2)
            ax.plot([px, x], [py, y], color=METHOD_COLORS[r["method"]], lw=0.6, alpha=0.6, zorder=1)
        ax.annotate(" + ".join(g for g in v.removeprefix("mix_").split("+"))
                    if len(v.split("+")) <= 5 else f"{len(v.split('+'))} groups", (x, y),
                    xytext=(6, -3), textcoords="offset points", fontsize=6.5, color=INK2)
    for name, y, x, _ in refs:
        ax.scatter(x, y, s=60, marker="D", color=INK, zorder=4)
        ax.annotate(name, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=7.5, color=INK)
    for m, col in METHOD_COLORS.items():
        ax.scatter([], [], s=46, color=col, label=f"{m}: measured")
    ax.scatter([], [], s=40, facecolor="none", edgecolor=INK2, label="additive prediction (hollow)")
    ax.scatter([], [], s=60, marker="D", color=INK, label="reference engines")
    ax.legend(loc="lower right", fontsize=7.5, frameon=False)
    ax.set_xlabel("latency vs. all-INT8 forced engine, same benchmark session (µs; batch 1, run_benchmark median)")
    ax.set_ylabel("COCO val2017 mAP50-95 (all 5000 images)")
    ax.set_title("Mixed precision on RTX 4090: which groups to keep in FP16 (everything else INT8)",
                 loc="left", fontsize=10, color=INK)
    fig.text(0.01, 0.005, "Sources: results/mixed/pareto.csv, results/modelopt/*.csv, results/coco_eval.csv",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(R / "mixed/pareto.png", dpi=140, facecolor=SURFACE)
    print("wrote results/mixed/pareto.csv, pareto.png")
    for r in rows:
        print(f"{r['method']:<14s} b={r['budget_drop_points']:<5s} pred {r['pred_mAP50_95']} / meas {r['mAP50_95']} "
              f"(drop {r['drop_vs_fp16_points']}, ok={r['within_budget']})  pred +{r['pred_cost_us']} / meas "
              f"+{r['d_latency_us']} µs  {r['variant']}")


if __name__ == "__main__":
    main()
