#!/usr/bin/env python3
"""Analytical latency model for a TensorRT engine, built up term by term and checked against measurements.

Per fused layer i (structure from the batch-1 engine: results/layers/<engine>.csv for shapes and
datatypes, results/nsys/<engine>_kernels.csv for kernels per layer and measured thread blocks):
    F_i  FLOPs, A_i activation bytes, W_i weight bytes   (analytical, analysis/roofline.py layer_cost)
    at batch B: F_i*B, A_i*B, W_i; thread blocks ctas_i*B (implicit-GEMM grids grow with N*H*W)
Models (each adds one term to the previous one):
    M0 roofline (DRAM)  t_i = max(F_i / P_dtype, (A_i + W_i) / BW_dram)
    M1 + L2             memory term uses BW_L2 when the layer's working set fits in L2
    M2 + waves          both terms divided by the SM fill u_i = ctas / (ceil(ctas / SMs) * SMs)
                        (assumes one resident block per SM: tensor-core tiles are large)
    M3 + fixed cost     + c * kernels_i, c = per-kernel floor from a microbenchmark
Latency = sum over layers. All hardware parameters come from microbenchmarks (results/ceilings.csv)
or whitepaper tables (SM count, L2 size); nothing is fitted to the YOLO latency.

Writes results/perf_model/predictions.csv, results/perf_model/layers_<engine>_b1.csv and
results/perf_model/perf_model.png (predicted vs. measured).

Example:
    python analysis/perf_model.py
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from roofline import dtype_bytes, layer_cost, prod, shape

REPO = Path(__file__).resolve().parents[1]
# Whitepaper tables (Ada Appendix A Table 2; GA102 v2 Table 9): SMs, L2 size.
HW_TABLE = {"NVIDIA GeForce RTX 4090": {"sms": 128, "l2_mb": 72},
            "NVIDIA GeForce RTX 3090": {"sms": 82, "l2_mb": 6}}
MODELS = ["M0 roofline (DRAM)", "M1 + L2", "M2 + waves", "M3 + fixed cost"]


def hw_params(gpu: str) -> dict:
    """Latest measured ceilings for `gpu` + whitepaper SM count / L2 size."""
    ceil = {}
    for r in csv.DictReader((REPO / "results/ceilings.csv").open()):
        if r["gpu"] == gpu:
            ceil[r["metric"]] = float(r["measured"])
    if not ceil:
        raise SystemExit(f"no measured ceilings for {gpu} in results/ceilings.csv")
    hw = dict(HW_TABLE[gpu])
    hw.update(gpu=gpu, bw_dram=ceil["dram_read_bandwidth"] * 1e9, bw_l2=ceil["l2_copy_bandwidth"] * 1e9,
              peak={"int8": ceil["int8_tensor_tops"] * 1e12, "half": ceil["fp16_tensor_fp16acc_tflops"] * 1e12,
                    "float": ceil["fp32_tflops"] * 1e12},
              c_kernel=ceil["kernel_overhead_graph_us"] * 1e-6)
    return hw


def load_layers(engine: str) -> list[dict]:
    """Layers with F, A, W, dtype, kernels and max measured thread blocks (batch-1 engine)."""
    kern = defaultdict(list)
    for k in csv.DictReader((REPO / f"results/nsys/{engine}_kernels.csv").open()):
        kern[k["layer"]].append(int(k["ctas"]))
    layers = []
    for r in csv.DictReader((REPO / f"results/layers/{engine}.csv").open()):
        if r["type"] in ("NoOp", "Constant") or r["name"] not in kern:
            continue  # no kernel launched for this layer
        flops, nbytes, mdt, kind = layer_cost(r)
        w = int(r["weights_count"]) * dtype_bytes(r["weights_dtype"] or "half") if r["weights_count"] else 0
        layers.append({"name": r["name"], "type": r["type"], "kind": kind, "flops": flops, "act": nbytes - w,
                       "w": w, "dtype": mdt, "kernels": len(kern[r["name"]]), "ctas": max(kern[r["name"]])})
    missing = set(kern) - {l["name"] for l in layers}
    if missing:
        print(f"  note: {len(missing)} nsys layer names not in the layer table (e.g. {sorted(missing)[:2]})")
    return layers


def predict(layers: list[dict], hw: dict, batch: int) -> tuple[dict, list[dict]]:
    tot = dict.fromkeys(MODELS, 0.0)
    per = []
    l2 = hw["l2_mb"] * 2**20
    for L in layers:
        F, A, W = L["flops"] * batch, L["act"] * batch, L["w"]
        P = next((v for k, v in hw["peak"].items() if k in L["dtype"]), hw["peak"]["half"])
        t_math = F / P
        t0 = max(t_math, (A + W) / hw["bw_dram"])
        bw = hw["bw_l2"] if A + W <= l2 else hw["bw_dram"]
        t1 = max(t_math, (A + W) / bw)
        ctas = L["ctas"] * batch
        u = ctas / (math.ceil(ctas / hw["sms"]) * hw["sms"])
        t2 = t1 / u
        t3 = t2 + hw["c_kernel"] * L["kernels"]
        for m, t in zip(MODELS, (t0, t1, t2, t3)):
            tot[m] += t
        per.append({"name": L["name"], "type": L["type"], "kernels": L["kernels"], "ctas": ctas,
                    "sm_fill": f"{u:.3f}", "in_l2": A + W <= l2, "t_math_us": f"{t_math * 1e6:.3f}",
                    **{m.split()[0] + "_us": f"{t * 1e6:.3f}" for m, t in zip(MODELS, (t0, t1, t2, t3))}})
    return {m: v * 1e6 for m, v in tot.items()}, per


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", default="NVIDIA GeForce RTX 4090")
    args = ap.parse_args()
    hw = hw_params(args.gpu)
    meas = {}
    for r in csv.DictReader((REPO / "results/batch/bench.csv").open()):
        b, p = int(r["batch"]), r["variant"].split("_", 1)[1]
        meas[(b, p)] = (1000 * float(r["median_ms"]), r["commit"])
    out_dir = REPO / "results/perf_model"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for prec in ("fp16", "int8_minmax"):
        engine = f"yolo11n_640_{prec}_rtx4090"
        layers = load_layers(engine)
        for b in sorted({b for b, _ in meas}):
            pred, per = predict(layers, hw, b)
            if b == 1:
                with (out_dir / f"layers_{engine}_b1.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(per[0]))
                    w.writeheader()
                    w.writerows(per)
            m_us, m_commit = meas[(b, prec)]
            for m, p in pred.items():
                rows.append({"gpu": args.gpu, "engine_structure": engine, "precision": prec, "batch": b,
                             "model": m, "predicted_us": f"{p:.1f}", "measured_us": f"{m_us:.1f}",
                             "error_pct": f"{100 * (p - m_us) / m_us:+.1f}", "layers": len(layers),
                             "kernels": sum(l["kernels"] for l in layers), "measured_commit": m_commit})
    with (out_dir / "predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['precision']:<12s} b{r['batch']:<3d} {r['model']:<20s} pred {r['predicted_us']:>8s} µs  "
              f"meas {r['measured_us']:>8s} µs  err {r['error_pct']:>7s}%")


if __name__ == "__main__":
    main()
