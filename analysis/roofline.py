#!/usr/bin/env python3
"""Per-layer roofline for one TensorRT engine (analytical FLOPs / bytes + profiled time).

Inputs (all committed CSVs, no GPU needed):
    results/layers/<engine>.csv     layer table from scripts/profile_layers.py
    results/layers/summary.csv      GPU name and end-to-end latency of that profile
    results/ceilings.csv            measured ceilings for that GPU (latest run)

Per layer:
    flops       conv: 2*N*Cout*Hout*Wout*(Cin/groups)*Kh*Kw; matmul: 2*M*N*K (batched);
                pooling: out_elems*Kh*Kw; other element-wise layers: out_elems (approximate, flagged)
    bytes       compulsory: all inputs + outputs + weights, each at its own datatype size
    peak        math ceiling for the layer's datatype (INT8 / FP16 with FP16 accumulate / FP32)
    t_dram, t_l2  roofline time max(flops/peak, bytes/BW) with the DRAM or L2 bandwidth ceiling
    ctas, waves  thread blocks from the tactic's tile size (tilesizeMxNxK, implicit GEMM:
                M = N*Hout*Wout, N = Cout) and ctas / number of SMs; empty when the tactic name
                has no tile size

Profiled times include TensorRT's per-layer sync overhead, so attained throughput is a lower bound.

Writes results/roofline/<engine>_roofline.csv, <engine>_roofline.png and appends a summary row
to results/roofline/summary.csv.

Example:
    python analysis/roofline.py --engine yolo11n_640_int8_minmax_rtx4090
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DTYPE_BYTES = {"int8": 1, "half": 2, "fp16": 2, "float": 4, "fp32": 4, "int32": 4, "bool": 1}
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
# Sequential blue ramp (light -> dark) for SM fill; categorical slot 2 for "no tile info".
RAMP = ["#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
NO_TILE = "#eb6834"
NON_CONV = "#8a8984"  # neutral: matmul / pooling / element-wise


def dtype_bytes(s: str) -> int:
    s = s.lower()
    for k, v in DTYPE_BYTES.items():
        if k in s:
            return v
    return 2


def shape(s: str) -> list[int]:
    return [int(x) for x in s.split("x")] if s else []


def prod(xs) -> int:
    return math.prod(xs) if xs else 0


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
        # Tracked changes or untracked files in code dirs (results/ excluded: scripts append to it).
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", ".", ":!results"],
                                              cwd=REPO, text=True).strip())
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def layer_cost(r: dict) -> tuple[float, float, str, str]:
    """(flops, bytes, math_dtype, flops_kind) for one layer row."""
    ins = [shape(x) for x in r["in_shapes"].split(";")] if r["in_shapes"] else []
    outs = [shape(x) for x in r["out_shapes"].split(";")] if r["out_shapes"] else []
    in_dt = r["in_dtypes"].split(";") if r["in_dtypes"] else []
    out_dt = r["out_dtypes"].split(";") if r["out_dtypes"] else []
    nbytes = sum(prod(s) * dtype_bytes(d) for s, d in zip(ins, in_dt))
    nbytes += sum(prod(s) * dtype_bytes(d) for s, d in zip(outs, out_dt))
    if r["weights_count"]:
        nbytes += int(r["weights_count"]) * dtype_bytes(r["weights_dtype"] or (in_dt[0] if in_dt else "half"))
    t = r["type"]
    out0 = outs[0] if outs else []
    math_dt = (r["weights_dtype"] or (in_dt[0] if in_dt else "")).lower()
    if "Conv" in t and r["kernel"] and ins and len(out0) == 4:
        kh, kw = shape(r["kernel"])
        cin = ins[0][1]
        groups = int(r["groups"] or 1)
        flops = 2 * prod(out0) * (cin / groups) * kh * kw
        return flops, nbytes, math_dt, "conv"
    if t in ("gemm", "CaskGemmMatrixMultiply") and len(ins) >= 2 and len(ins[0]) >= 2:
        a, b = ins[0], ins[1]
        m, k = a[-2], a[-1]
        n = b[-1] if b[-2] == k else b[-2]
        batch = prod(out0[:-2]) if len(out0) > 2 else 1
        return 2 * batch * m * n * k, nbytes, (in_dt[0] if in_dt else "").lower(), "matmul"
    if t == "CaskPooling":
        kh, kw = shape(r["kernel"]) if r["kernel"] else (1, 1)
        return prod(out0) * kh * kw, nbytes, (in_dt[0] if in_dt else "").lower(), "pool"
    if t in ("Reformat", "NoOp", "Constant", "Shuffle"):
        return 0.0, nbytes, "", "none"
    return float(prod(out0)), nbytes, (in_dt[0] if in_dt else "").lower(), "approx"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", required=True, help="engine stem, e.g. yolo11n_640_fp16_rtx4090")
    args = ap.parse_args()

    summ = [r for r in csv.DictReader((REPO / "results/layers/summary.csv").open()) if r["engine"] == args.engine][-1]
    gpu = summ["gpu"]
    ceil = {}
    for r in csv.DictReader((REPO / "results/ceilings.csv").open()):
        if r["gpu"] == gpu:
            ceil[r["metric"]] = float(r["measured"])
    sms = {"NVIDIA GeForce RTX 4090": 128, "NVIDIA GeForce RTX 3090": 82}[gpu]  # whitepaper tables
    bw_dram = ceil["dram_read_bandwidth"] * 1e9
    bw_l2 = ceil["l2_copy_bandwidth"] * 1e9
    peak = {"int8": ceil["int8_tensor_tops"] * 1e12, "half": ceil["fp16_tensor_fp16acc_tflops"] * 1e12,
            "float": ceil["fp32_tflops"] * 1e12}

    rows = []
    for r in csv.DictReader((REPO / f"results/layers/{args.engine}.csv").open()):
        if r["type"] in ("NoOp", "Constant"):
            continue
        flops, nbytes, mdt, kind = layer_cost(r)
        p = next((v for k, v in peak.items() if k in mdt), peak["half"])
        t_meas = float(r["median_ms"]) * 1e-3
        t_math = flops / p
        t_dram = max(t_math, nbytes / bw_dram)
        t_l2 = max(t_math, nbytes / bw_l2)
        m = re.search(r"tilesize(\d+)x(\d+)x(\d+)", r["tactic"])
        ctas = waves = ""
        if m and kind == "conv":
            out0 = shape(r["out_shapes"].split(";")[0])
            gm, gn = out0[0] * out0[2] * out0[3], out0[1]
            ctas = math.ceil(gm / int(m.group(1))) * math.ceil(gn / int(m.group(2)))
            waves = ctas / sms
        rows.append({
            "idx": r["idx"], "name": r["name"], "type": r["type"], "block": r["block"], "flops_kind": kind,
            "math_dtype": mdt, "flops": f"{flops:.0f}", "bytes": nbytes,
            "intensity": f"{flops / nbytes:.3f}" if nbytes else "",
            "measured_us": f"{t_meas * 1e6:.3f}",
            "attained_tops": f"{flops / t_meas / 1e12:.4f}" if t_meas > 0 else "",
            "t_math_us": f"{t_math * 1e6:.4f}", "t_roof_dram_us": f"{t_dram * 1e6:.4f}",
            "t_roof_l2_us": f"{t_l2 * 1e6:.4f}",
            "roof_dram_over_measured": f"{t_dram / t_meas:.4f}" if t_meas > 0 else "",
            "bound_dram": ("math" if t_math >= nbytes / bw_dram else "memory") if flops else "memory (no math)",
            "ctas": ctas, "waves": f"{waves:.3f}" if waves != "" else "",
        })

    out_dir = REPO / "results/roofline"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{args.engine}_roofline.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    tot_meas = sum(float(r["measured_us"]) for r in rows)
    tot_dram = sum(float(r["t_roof_dram_us"]) for r in rows)
    tot_l2 = sum(float(r["t_roof_l2_us"]) for r in rows)
    tot_math = sum(float(r["t_math_us"]) for r in rows)
    conv = [r for r in rows if r["flops_kind"] == "conv"]
    with_tiles = [r for r in conv if r["waves"]]
    under = [r for r in with_tiles if float(r["waves"]) < 1]
    e2e_us = float(summ["e2e_median_ms"]) * 1000
    stats = {
        "date": dt.date.today().isoformat(), "commit": git_commit(), "engine": args.engine, "gpu": gpu,
        "layers": len(rows), "sum_measured_us": f"{tot_meas:.1f}", "e2e_median_us": f"{e2e_us:.1f}",
        "sum_roof_dram_us": f"{tot_dram:.1f}", "sum_roof_l2_us": f"{tot_l2:.1f}", "sum_math_only_us": f"{tot_math:.1f}",
        "conv_layers": len(conv), "conv_with_tile_info": len(with_tiles),
        "conv_under_one_wave": len(under),
        "time_share_under_one_wave_pct": f"{100 * sum(float(r['measured_us']) for r in under) / tot_meas:.1f}",
        "bw_dram_gbs": ceil["dram_read_bandwidth"], "bw_l2_gbs": ceil["l2_copy_bandwidth"],
    }
    summ_path = out_dir / "summary.csv"
    new = not summ_path.exists()
    with summ_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats))
        if new:
            w.writeheader()
        w.writerow(stats)
    for k in ["layers", "sum_measured_us", "e2e_median_us", "sum_roof_dram_us", "sum_roof_l2_us", "sum_math_only_us",
              "conv_layers", "conv_with_tile_info", "conv_under_one_wave", "time_share_under_one_wave_pct"]:
        print(f"  {k:<32s} {stats[k]}")

    # ---------------- plot ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(8.6, 5.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_xscale("log")
    ax.set_yscale("log")
    xs = [10 ** (i / 20) for i in range(-40, 81)]  # 0.01 .. 1e4 FLOP/B
    main_dt = max(("int8", "half", "float"), key=lambda d: sum(1 for r in conv if d in r["math_dtype"]))
    pk = peak[main_dt] / 1e12
    for bw, lab, ls in [(bw_dram, f"DRAM {ceil['dram_read_bandwidth']:.0f} GB/s", "-"),
                        (bw_l2, f"L2 {ceil['l2_copy_bandwidth']:.0f} GB/s (lower bound)", "--")]:
        ax.plot(xs, [min(pk, x * bw / 1e12) for x in xs], color=INK2, lw=1.2, ls=ls)
        x_knee = pk * 1e12 / bw
        ax.text(0.012, 0.012 * bw / 1e12 * 1.25, lab, rotation=0, fontsize=7.5, color=INK2)
        ax.plot([x_knee], [pk], marker="|", color=INK2, ms=8)
    name_pk = {"int8": "INT8 tensor", "half": "FP16 tensor (FP16 acc)", "float": "FP32"}[main_dt]
    ax.text(1e4, pk * 1.12, f"{name_pk} {pk:.0f} T(FL)OPS (measured)", ha="right", fontsize=7.5, color=INK2)

    def color_of(r):
        if r["flops_kind"] != "conv":
            return NON_CONV
        if not r["waves"]:
            return NO_TILE
        wv = float(r["waves"])
        edges = [0.25, 0.5, 1, 2, 4]
        return RAMP[sum(wv >= e for e in edges)]

    pts = [r for r in rows if float(r["flops"]) > 0 and r["attained_tops"] and float(r["attained_tops"]) > 0]
    for r in pts:
        marker = "o" if r["flops_kind"] == "conv" else ("s" if r["flops_kind"] in ("matmul", "pool") else "^")
        size = 14 + 120 * float(r["measured_us"]) / max(float(p["measured_us"]) for p in pts)
        ax.scatter(float(r["intensity"]), float(r["attained_tops"]), s=size, marker=marker, c=color_of(r),
                   edgecolors=SURFACE, linewidths=1.2, zorder=3)
    ax.set_xlim(0.01, 1e4)
    ax.set_ylim(3e-3, pk * 3)
    ax.set_xlabel("arithmetic intensity (FLOP or OP per byte, compulsory bytes)")
    ax.set_ylabel("attained throughput (TFLOPS / TOPS, profiler time)")
    ax.grid(color=GRID, linewidth=0.7, which="major")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    labels = ["< 0.25", "0.25–0.5", "0.5–1", "1–2", "2–4", "≥ 4"]
    handles = [Line2D([], [], marker="o", ls="", color=c, ms=7, label=f"{l} waves") for c, l in zip(RAMP, labels)]
    handles += [Line2D([], [], marker="o", ls="", color=NO_TILE, ms=7, label="conv, tile size unknown"),
                Line2D([], [], marker="s", ls="", color=NON_CONV, ms=6, label="matmul / pooling"),
                Line2D([], [], marker="^", ls="", color=NON_CONV, ms=6, label="element-wise (FLOPs approx.)")]
    ax.legend(handles=handles, title="thread blocks / SMs  (marker area ∝ layer time)", title_fontsize=7.5,
              fontsize=7.2, frameon=False, loc="upper left", ncol=2)
    ax.set_title(f"{args.engine}: per-layer roofline on {gpu.replace('NVIDIA GeForce ', '')}", loc="left",
                 fontsize=10, color=INK)
    fig.text(0.01, 0.01, f"Sum of measured layer times {tot_meas:.0f} µs (profiler, incl. sync overhead; e2e {e2e_us:.0f} µs) "
             f"vs. sum of roofline times {tot_dram:.0f} µs (DRAM) / {tot_l2:.0f} µs (L2). "
             f"Reformat and other zero-FLOP layers not plotted. Source: results/roofline/{args.engine}_roofline.csv",
             fontsize=6.6, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_dir / f"{args.engine}_roofline.png", dpi=130, facecolor=SURFACE)
    print(f"wrote results/roofline/{args.engine}_roofline.csv, .png")


if __name__ == "__main__":
    main()
