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
METHOD_COLORS = {"B sensitivity": "#257de0", "C cost": "#f47230", "D ILP": "#00b894"}  # validated, all-pairs
MIX, TARGET = "#52514e", "#ec4647"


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

    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans"})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.6), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.45, 1]})
    for a in (ax, bx):
        a.set_facecolor(SURFACE)
        a.grid(color=GRID, linewidth=0.7)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.tick_params(length=0)

    # ---- left: every measured engine, zoomed to the INT8 region --------------------------------------------
    XMAX, YMIN, YMAX = 45.0, 0.3705, 0.3860
    short = lambda v: " · ".join(g.replace("m23_rest", "23rest").replace("m23_box", "23box").lstrip("m").lstrip("0")
                                 for g in v.removeprefix("mix_").split("+"))
    pts = [(float(r["d_latency_us"]), float(r["mAP50_95"]), short(v), "mix")
           for v, r in {r["variant"]: r for r in rows}.items()]
    pts += [(x, y, n, "ref") for n, y, x, _ in refs]
    inside = [p for p in pts if p[0] <= XMAX]
    outside = [p for p in pts if p[0] > XMAX]

    front, best = [], -1.0  # Pareto front over all measured engines: faster and more accurate wins
    for x, y, *_ in sorted(pts):
        if y > best:
            front.append((x, y))
            best = y
    fx = [p[0] for p in front if p[0] <= XMAX] + [XMAX]
    fy = [p[1] for p in front if p[0] <= XMAX]
    fy += [fy[-1]]
    ax.step(fx, fy, where="post", color="#b9b7b1", lw=1.4, zorder=1, label="Pareto front (measured)")

    target = m_fp16 - 0.01
    ax.axhline(target, color=TARGET, lw=1.2, zorder=1)
    ax.text(-14.5, target + 0.0002, f"target: FP16 − 1 point ({target:.3f})", fontsize=7.5, color=INK2, va="bottom")

    for x, y, n, kind in inside:
        if kind == "ref":
            ax.scatter(x, y, s=58, marker="D", color=INK, edgecolor=SURFACE, linewidth=1.5, zorder=4)
        else:
            on = (x, y) in front
            ax.scatter(x, y, s=60, color=MIX if on else SURFACE, edgecolor=MIX, linewidth=1.6, zorder=4)
    # labels: try a few offsets, keep the first that does not collide with earlier labels or markers
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    boxes = [ax.transData.transform((x, y)) for x, y, *_ in inside]
    boxes = [matplotlib.transforms.Bbox.from_bounds(px - 6, py - 6, 12, 12) for px, py in boxes]
    cands = [(8, -4, "left"), (-8, -4, "right"), (8, 7, "left"), (8, -14, "left"), (-8, 7, "right"),
             (-8, -14, "right"), (0, 10, "center"), (0, -17, "center")]
    for x, y, n, kind in sorted(inside, key=lambda p: (p[3] != "ref", p[0])):
        for dx, dy, ha in cands:
            t = ax.annotate(n, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.5,
                            color=INK if kind == "ref" else INK2, fontweight="bold" if kind == "ref" else "normal",
                            bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE, ec="none", alpha=0.9), zorder=5)
            bb = t.get_window_extent(rend).expanded(1.04, 1.15)
            if not any(bb.overlaps(b) for b in boxes):
                boxes.append(bb)
                break
            t.remove()
    for k, (x, y, n, kind) in enumerate(sorted(outside, key=lambda p: -p[1])):
        lab = "FP16" if kind == "ref" else f"{len(n.split('·'))} groups FP16 (C, budget 1.0)"
        ax.annotate(f"off chart →  {lab}: {y:.4f} at +{x:.0f} µs", (XMAX, 0.3772 - 0.0007 * k), ha="right",
                    va="top", fontsize=7.5, color=INK2)
    ax.set_xlim(-15, XMAX)
    ax.set_ylim(YMIN, YMAX)
    ax.set_xlabel("latency added vs. all-INT8 forced engine, same session (µs, batch 1, median)")
    ax.set_ylabel("COCO val2017 mAP50-95 (5000 images)")
    ax.set_title("All measured engines", loc="left", fontsize=10, color=INK, pad=10)
    ax.scatter([], [], s=58, marker="D", color=INK, label="reference engine")
    ax.scatter([], [], s=60, color=MIX, label="mixed config (FP16 groups listed), on front")
    ax.scatter([], [], s=60, color=SURFACE, edgecolor=MIX, linewidth=1.6, label="mixed config, dominated")
    ax.legend(loc="lower right", fontsize=7.5, frameon=False)

    # ---- right: what each method picks per budget --------------------------------------------------------
    budgets = sorted({float(r["budget_drop_points"]) for r in rows}, reverse=True)
    meths = list(METHOD_COLORS)
    for bi, b in enumerate(budgets):
        for mi, m in enumerate(meths):
            r = next((r for r in rows if r["method"] == m and float(r["budget_drop_points"]) == b), None)
            if r is None:
                continue
            y = bi + (mi - 1) * 0.22
            x = float(r["d_latency_us"])
            ok = r["within_budget"]
            bx.plot([0, x], [y, y], color=GRID, lw=1, zorder=1)
            bx.scatter(x, y, s=62, color=METHOD_COLORS[m] if ok else SURFACE, edgecolor=METHOD_COLORS[m],
                       linewidth=1.8, zorder=3)
            d = float(r["drop_vs_fp16_points"])
            slow = "  (slower than FP16)" if x > refs[0][2] else ""
            bx.annotate(f"{m[0]}  {d:.2f} {'≤' if ok else '>'} {b:g} {'✓' if ok else '✗'}{slow}", (x, y),
                        xytext=(7, 0), textcoords="offset points", va="center", fontsize=7, color=INK2)
        fp16_x = refs[0][2]  # FP16 latency vs. all-INT8 in its session
        if not any(r["within_budget"] and float(r["d_latency_us"]) < fp16_x
                   for r in rows if float(r["budget_drop_points"]) == b):
            bx.text(-3, bi + 0.45, "no method meets this budget\nand stays faster than FP16",
                    fontsize=7, color=INK2, style="italic", va="center")
    bx.set_yticks(range(len(budgets)), [f"budget\n≤ {b:g} point drop" for b in budgets], fontsize=8)
    bx.axvline(refs[0][2], color=INK, lw=1.2, ls=(0, (4, 3)), zorder=2)
    bx.text(refs[0][2] - 1, -0.45, f"FP16 (+{refs[0][2]:.0f} µs)", fontsize=7.5, color=INK, va="top", ha="right")
    bx.set_ylim(-0.5, len(budgets) - 0.4)
    bx.invert_yaxis()
    bx.set_xlim(-5, 140)
    bx.grid(axis="y", visible=False)
    bx.set_xlabel("latency added vs. all-INT8 (µs)")
    bx.set_title("Each method per budget (label: measured mAP drop vs. FP16)", loc="left", fontsize=10, color=INK, pad=10)
    for m, col in METHOD_COLORS.items():
        bx.scatter([], [], s=62, color=col, label=m)
    bx.scatter([], [], s=62, color=SURFACE, edgecolor=INK2, linewidth=1.8, label="hollow = missed (✗)")
    bx.legend(loc="upper right", fontsize=7.5, frameon=False)

    fig.suptitle("Mixed INT8/FP16 on RTX 4090: keep which YOLO11n groups in FP16?", x=0.01, ha="left",
                 fontsize=11.5, color=INK)
    fig.text(0.01, 0.01, "Additive prediction vs. measured (≤ 5 groups): mAP within 0.2 points, latency within 6 µs; "
             "see results/mixed/pareto.csv.  Sources: results/mixed/*.csv, results/modelopt/*.csv, results/coco_eval.csv",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(R / "mixed/pareto.png", dpi=150, facecolor=SURFACE)
    print("wrote results/mixed/pareto.csv, pareto.png")
    for r in rows:
        print(f"{r['method']:<14s} b={r['budget_drop_points']:<5s} pred {r['pred_mAP50_95']} / meas {r['mAP50_95']} "
              f"(drop {r['drop_vs_fp16_points']}, ok={r['within_budget']})  pred +{r['pred_cost_us']} / meas "
              f"+{r['d_latency_us']} µs  {r['variant']}")


if __name__ == "__main__":
    main()
