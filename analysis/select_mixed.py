#!/usr/bin/env python3
"""Part C: choose which groups to keep in FP16 (all else INT8) for a set of mAP-drop budgets.

Inputs (per group, measured from the all-INT8 end, results/sensitivity_loo/sensitivity.csv):
    recovery r_g = full-val mAP gained by reverting only group g to FP16 (points)
    cost     c_g = latency added by that revert (µs)
Need for a budget b (max drop vs. FP16, points): sum of r_g over kept groups >= (FP16 - all-INT8) - b.

Methods (additive prediction; every chosen config is then built and measured by measure_mixed.py):
    B sensitivity : add groups by largest recovery until the need is met
    C cost        : add groups by smallest cost until the need is met (recovery only stops it)
    D ILP         : min sum c_g x_g  s.t.  sum r_g x_g >= need, x binary  (scipy.optimize.milp)
(A = all-INT8, the reference.)

Writes results/mixed/selection.csv and prints the distinct configs as measure_mixed.py --config args.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

REPO = Path(__file__).resolve().parents[1]


def greedy(order: list[int], r: np.ndarray, need: float) -> list[int] | None:
    kept, s = [], 0.0
    for i in order:
        if s >= need - 1e-9:
            break
        kept.append(i)
        s += r[i]
    return kept if s >= need - 1e-9 else None


def ilp(r: np.ndarray, c: np.ndarray, need: float) -> list[int] | None:
    n = len(r)
    res = milp(c, constraints=LinearConstraint(r[None, :], lb=need, ub=np.inf),
               integrality=np.ones(n), bounds=Bounds(0, 1))
    return [i for i in range(n) if res.x[i] > 0.5] if res.success else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--budgets", type=float, nargs="+", default=[1.75, 1.5, 1.25, 1.0],
                    help="max mAP50-95 drop vs. FP16, points")
    args = ap.parse_args()

    D = REPO / "results/sensitivity_loo"
    rows = [r for r in csv.DictReader((D / "sensitivity.csv").open()) if not r["variant"].startswith("loo_ref")]
    full = {r["variant"]: float(r["mAP50_95"]) for r in csv.DictReader((D / "eval_full.csv").open())}
    m_int8 = full["trt_yolo11n_640_int8_minmax_loo_ref_all-INT8_rtx4090"]
    m_fp16 = full["trt_yolo11n_640_fp16_rtx4090"]
    gap = 100 * (m_fp16 - m_int8)
    slugs = [r["variant"].removeprefix("loo_") for r in rows]
    r = np.array([float(x["d_mAP_full_points"]) for x in rows])
    c = np.array([float(x["d_latency_us"]) for x in rows])
    print(f"FP16 {m_fp16:.4f}, all-INT8 {m_int8:.4f}, gap {gap:.2f} points; sum of positive recoveries "
          f"{r[r > 0].sum():.2f}")

    out, configs = [], []
    for b in args.budgets:
        need = gap - b
        picks = {"B sensitivity": greedy(list(np.argsort(-r, kind="stable")), r, need),
                 "C cost": greedy(list(np.argsort(c, kind="stable")), r, need),
                 "D ILP": ilp(r, c, need)}
        for m, kept in picks.items():
            row = {"method": m, "budget_drop_points": b, "need_recovery_points": round(need, 2),
                   "feasible": kept is not None}
            if kept is not None:
                kept = sorted(kept, key=lambda i: -r[i])  # stable naming: largest recovery first
                row |= {"fp16_groups": " ".join(slugs[i] for i in kept), "n_groups": len(kept),
                        "pred_recovery_points": round(float(r[kept].sum()), 2),
                        "pred_mAP50_95": round(m_int8 + float(r[kept].sum()) / 100, 4),
                        "pred_cost_us": round(float(c[kept].sum()), 1)}
                cfg = ",".join(slugs[i] for i in kept)
                if cfg not in configs:
                    configs.append(cfg)
            out.append(row)
            print(f"budget {b:4.2f}  {m:<14s} " + (f"{row['pred_recovery_points']:+.2f} pts  "
                  f"+{row['pred_cost_us']:5.1f} µs  {row['fp16_groups']}" if kept is not None else "infeasible"))
    fields = ["method", "budget_drop_points", "need_recovery_points", "feasible", "fp16_groups", "n_groups",
              "pred_recovery_points", "pred_mAP50_95", "pred_cost_us"]
    (REPO / "results/mixed").mkdir(parents=True, exist_ok=True)
    with (REPO / "results/mixed/selection.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    print("wrote results/mixed/selection.csv\nconfigs:\n" + " ".join(f"--config {x}" for x in configs))


if __name__ == "__main__":
    main()
