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
    M3 + fixed cost     + c * kernels_i, c = empty-kernel launch floor (CUDA graph microbenchmark)
    M4 latency + work   (Hockney form) t_i = alpha * kernels_i + M2 term, alpha = time per op of a
                        tiny real tensor-core kernel (64^3 FP16 GEMM chained in a CUDA graph)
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
MODELS = ["M0 roofline (DRAM)", "M1 + L2", "M2 + waves", "M3 + fixed cost", "M4 latency + work"]


def hw_params(gpu: str) -> dict:
    """Latest measured ceilings for `gpu` + whitepaper SM count / L2 size."""
    ceil = {}
    for r in csv.DictReader((REPO / "results/ceilings.csv").open()):
        if r["gpu"] == gpu:
            ceil[r["metric"]] = float(r["measured"])
    if not ceil:
        raise SystemExit(f"no measured ceilings for {gpu} in results/ceilings.csv")
    hw = dict(HW_TABLE[gpu])
    # L2 bandwidth is never below DRAM's: on a small L2 (RTX 3090, 6 MiB) the copy test can only use
    # 1 MiB buffers and measures launch latency, not bandwidth.
    hw.update(gpu=gpu, bw_dram=ceil["dram_read_bandwidth"] * 1e9,
              bw_l2=max(ceil["l2_copy_bandwidth"], ceil["dram_read_bandwidth"]) * 1e9,
              peak={"int8": ceil["int8_tensor_tops"] * 1e12, "half": ceil["fp16_tensor_fp16acc_tflops"] * 1e12,
                    "float": ceil["fp32_tflops"] * 1e12},
              c_kernel=ceil["kernel_overhead_graph_us"] * 1e-6, alpha=ceil["kernel_floor_gemm_us"] * 1e-6)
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
        t4 = t2 + hw["alpha"] * L["kernels"]
        for m, t in zip(MODELS, (t0, t1, t2, t3, t4)):
            tot[m] += t
        per.append({"name": L["name"], "type": L["type"], "kernels": L["kernels"], "ctas": ctas,
                    "sm_fill": f"{u:.3f}", "in_l2": A + W <= l2, "t_math_us": f"{t_math * 1e6:.3f}",
                    **{m.split()[0] + "_us": f"{t * 1e6:.3f}" for m, t in zip(MODELS, (t0, t1, t2, t3, t4))}})
    return {m: v * 1e6 for m, v in tot.items()}, per


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", default="NVIDIA GeForce RTX 4090")
    ap.add_argument("--structure", default="rtx4090", help="GPU tag of the engines whose layer table / nsys "
                    "trace give the network structure (kernels, thread blocks)")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 32])
    args = ap.parse_args()
    hw = hw_params(args.gpu)
    tag = args.gpu.lower().replace("nvidia", "").replace("geforce", "").replace(" ", "")
    # Measured network latency, C++ runtime, same session (results/graph/bench.csv): "graph" matches the
    # model's assumption (its per-kernel floor was measured inside a CUDA graph); "stream" is the plain launch.
    meas = {}
    for r in csv.DictReader((REPO / "results/graph/bench.csv").open()):
        if r["gpu"] == args.gpu:
            meas[(int(r["batch"]), r["precision"], r["mode"])] = (float(r["median_us"]), r["commit"])
    if not meas:
        print(f"no measurement for {args.gpu} yet: writing a prediction only")
    out_dir = REPO / "results/perf_model"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for prec in ("fp16", "int8_minmax"):
        engine = f"yolo11n_640_{prec}_{args.structure}"
        layers = load_layers(engine)
        for b in args.batches:
            pred, per = predict(layers, hw, b)
            if b == 1 and meas:
                with (out_dir / f"layers_{engine}_on_{tag}_b1.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(per[0]))
                    w.writeheader()
                    w.writerows(per)
            m_us, m_commit = meas.get((b, prec, "graph"), (None, ""))
            s_us, _ = meas.get((b, prec, "stream"), (None, ""))
            err = lambda p, ref: f"{100 * (p - ref) / ref:+.1f}" if ref else ""
            for m, p in pred.items():
                rows.append({"gpu": args.gpu, "engine_structure": engine, "precision": prec, "batch": b,
                             "model": m, "predicted_us": f"{p:.1f}",
                             "measured_us": f"{m_us:.1f}" if m_us else "", "error_pct": err(p, m_us),
                             "measured_stream_us": f"{s_us:.1f}" if s_us else "",
                             "error_vs_stream_pct": err(p, s_us),
                             "layers": len(layers), "kernels": sum(l["kernels"] for l in layers),
                             "measured_commit": m_commit})
    suffix = "" if tag == args.structure else f"_{tag}"
    if not meas:
        # Pre-registered prediction: written once, before any measurement on this GPU, never overwritten.
        path = out_dir / f"prediction_before_measuring{suffix}.csv"
        if path.exists():
            raise SystemExit(f"{path.relative_to(REPO)} exists; it is the committed pre-measurement prediction")
    else:
        path = out_dir / f"predictions{suffix}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(REPO)}")
    if meas:
        plot(rows, out_dir / f"perf_model{suffix}.png", hw)
    for r in rows:
        print(f"{r['precision']:<12s} b{r['batch']:<3d} {r['model']:<20s} pred {r['predicted_us']:>8s} µs  "
              f"meas {r['measured_us'] or '-':>8s} µs  err {r['error_pct'] or '-':>7s}%")


def plot(rows: list[dict], path: Path, hw: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
    # sequential ramp: each model adds one term, darker = more terms
    COLORS = ["#c6dbf5", "#9ec5f4", "#6da7ec", "#3987e5", "#184f95"]
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    gpu = hw["gpu"]
    fig = plt.figure(figsize=(12.5, 6.9), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, height_ratios=[4.3, 2.2], hspace=0.35)
    axes = [fig.add_subplot(gs[0, 0])]
    axes.append(fig.add_subplot(gs[0, 1], sharey=axes[0]))
    axes[1].tick_params(labelleft=False)
    for ax, prec, title in zip(axes, ("fp16", "int8_minmax"), ("FP16", "INT8 (minmax)")):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(length=0)
        sub = [r for r in rows if r["precision"] == prec]
        batches = sorted({r["batch"] for r in sub})
        w = 0.16
        for k, m in enumerate(MODELS):
            ys = [float(next(r["error_pct"] for r in sub if r["batch"] == b and r["model"] == m)) for b in batches]
            xs = [i + (k - 2) * w for i in range(len(batches))]
            ax.bar(xs, ys, width=w * 0.92, color=COLORS[k], label=m, zorder=2)
            if m == MODELS[-1]:
                for x, y in zip(xs, ys):
                    ax.text(x, y - 3, f"{y:+.0f}%", ha="center", va="top", fontsize=7, color=INK)
        ax.axhline(0, color=INK, lw=1)
        ax.set_xticks(range(len(batches)), [f"batch {b}" for b in batches])
        ax.set_title(title, loc="left", fontsize=10, color=INK)
    axes[0].set_ylabel("prediction error vs. measured, CUDA graph (%)")
    axes[0].set_ylim(-100, 40)
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.suptitle(f"Analytical latency model on {gpu.replace('NVIDIA GeForce ', '')}: each model adds one term",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.005, "Hardware parameters from microbenchmarks only (results/ceilings.csv); nothing fitted to "
             "YOLO latency. Measured: C++ runtime, CUDA graph, results/graph/bench.csv. Source: results/perf_model/predictions.csv",
             fontsize=7, color=INK2)
    # the formulas behind each bar color
    fx = fig.add_subplot(gs[1, :])
    fx.axis("off")
    c_us, a_us = hw["c_kernel"] * 1e6, hw["alpha"] * 1e6
    # left: the full model (M4) written out; right: what each earlier model changes
    fx.text(0.0, 0.97, "Full model (M4), per fused layer $i$:", transform=fx.transAxes, fontsize=9.5, color=INK2,
            va="top")
    fx.text(0.0, 0.70, r"$t_i \;=\; \alpha\,k_i \;+\; \frac{1}{u_i}\,"
            r"\max\left(\frac{F_i}{P_{dtype}},\ \frac{A_i + W_i}{BW_i}\right)$",
            transform=fx.transAxes, fontsize=15, color=INK, va="center")
    fx.text(0.0, 0.42, "fixed cost per kernel   +   (the slower of compute and memory), stretched when the SMs "
            "are not full", transform=fx.transAxes, fontsize=8, color=INK2, va="center")
    fx.text(0.0, 0.24, r"$BW_i = BW_{L2}$ if $A_i + W_i \leq$ L2 size, else $BW_{DRAM}$;     "
            r"$u_i = n_i \,/\, (\lceil n_i / N_{SM} \rceil \, N_{SM})$;     latency $= \sum_i t_i$",
            transform=fx.transAxes, fontsize=9, color=INK, va="center")
    fx.text(0.0, 0.06, r"$F_i$ FLOPs, $A_i$ activation bytes, $W_i$ weight bytes, $k_i$ kernels, $n_i$ thread "
            r"blocks of layer $i$ (batch $B$ scales $F_i, A_i, n_i$)", transform=fx.transAxes, fontsize=8,
            color=INK2, va="center")
    steps = [
        ("M0", r"only the max term, with $BW_{DRAM}$  (classic roofline)", 0),
        ("M1", r"$BW_{DRAM} \to BW_i$  (L2 when the layer fits)", 1),
        ("M2", r"divide by $u_i$  (SM fill / wave quantization)", 2),
        ("M3", rf"add $c\,k_i$,  $c$ = {c_us:.2f} µs  (empty kernel)", 3),
        ("M4", rf"$c \to \alpha$ = {a_us:.2f} µs  (tiny real GEMM kernel)", 4),
    ]
    fx.text(0.64, 0.97, "How the models build up (each changes the previous one):", transform=fx.transAxes,
            fontsize=9, color=INK2, va="top")
    for j, (name, txt, ci) in enumerate(steps):
        y = 0.76 - j * 0.17
        fx.add_patch(plt.Rectangle((0.64, y - 0.06), 0.01, 0.12, color=COLORS[ci], transform=fx.transAxes))
        fx.text(0.655, y, f"{name}  " + txt, transform=fx.transAxes, fontsize=8.5, color=INK, va="center")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.9, bottom=0.05, wspace=0.05)
    fig.savefig(path, dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()
