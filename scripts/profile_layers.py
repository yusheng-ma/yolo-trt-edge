#!/usr/bin/env python3
"""Per-layer table for one TensorRT engine: engine-inspector info + TensorRT profiler times.

For every fused TensorRT layer: type, original ONNX nodes, YOLO block (model.N), input/output
shapes and datatypes, conv parameters, tactic, and median/mean time from the TensorRT
profiler over `--runs` inferences.

Note: with a profiler attached TensorRT synchronizes after every layer, so the sum of layer
times is larger than the normal end-to-end latency. Both are reported.

Writes results/layers/<engine>.csv, results/layers/<engine>_by_block.png, appends a summary
row to results/layers/summary.csv, and saves the raw inspector JSON to $EDGE_YOLO_DATA/layers/.

Example:
    CUDA_VISIBLE_DEVICES=0 python scripts/profile_layers.py --engine engines/yolo11n_640_fp16_rtx4090.engine
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import numpy as np
import pynvml

import common as C

FIELDS = ["idx", "name", "type", "block", "onnx_nodes", "n_onnx_nodes", "in_shapes", "in_dtypes",
          "out_shapes", "out_dtypes", "kernel", "stride", "groups", "out_maps", "weights_count",
          "weights_dtype", "activation", "tactic", "median_ms", "mean_ms", "share_pct"]


def onnx_nodes(meta: str) -> list[str]:
    return re.findall(r"\[ONNX Layer: ([^\]]+)\]", meta or "")


def block_of(nodes: list[str], name: str) -> str:
    for s in nodes + [name]:
        m = re.search(r"/model\.(\d+)/", s)
        if m:
            return f"model.{int(m.group(1)):02d}"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", type=Path, required=True)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--dry-run", action="store_true", help="allowed on a busy GPU; writes nothing")
    args = ap.parse_args()

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not vis.isdigit():
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to exactly one GPU index (shared server policy).")
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(int(vis))
    busy = [p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h)]
    if busy and not args.dry_run:
        raise SystemExit(f"GPU {vis} is busy (pids {busy}); timings would be invalid. Aborting.")

    import tensorrt as trt
    import torch

    runner = C.TrtRunner(args.engine)
    runner.input.uniform_(0, 1)
    gpu = torch.cuda.get_device_name(0)

    info = json.loads(runner.engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    layers = info["Layers"]

    class Prof(trt.IProfiler):
        def __init__(self):
            super().__init__()
            self.times = defaultdict(list)
            self.on = False

        def report_layer_time(self, layer_name, ms):
            if self.on:
                self.times[layer_name].append(ms)

    # 1) End-to-end latency without profiler (CUDA events), for comparison.
    stream = runner.stream
    with torch.cuda.stream(stream):
        for _ in range(args.warmup):
            runner.execute(stream)
        stream.synchronize()
        e2e = []
        for _ in range(args.runs):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(stream)
            runner.execute(stream)
            e.record(stream)
            e.synchronize()
            e2e.append(s.elapsed_time(e))

    # 2) Per-layer times with the TensorRT profiler.
    prof = Prof()
    runner.context.profiler = prof
    prog = C.Progress(f"profile_layers {args.engine.stem}", total=args.warmup + args.runs)
    with torch.cuda.stream(stream):
        for i in range(args.warmup + args.runs):
            prof.on = i >= args.warmup
            runner.execute(stream)
            stream.synchronize()
            prog.update(i + 1)
    prog.close()

    rows, by_block = [], defaultdict(float)
    total = sum(float(np.median(v)) for v in prof.times.values())
    unmatched = set(prof.times) - {l["Name"] for l in layers}
    for i, l in enumerate(layers):
        nodes = onnx_nodes(l.get("Metadata", ""))
        t = prof.times.get(l["Name"], [])
        med = float(np.median(t)) if t else 0.0
        blk = block_of(nodes, l["Name"])
        by_block[blk] += med
        ins, outs = l.get("Inputs", []), l.get("Outputs", [])
        w = l.get("Weights", {}) or {}
        rows.append({
            "idx": i, "name": l["Name"], "type": l.get("LayerType", ""), "block": blk,
            "onnx_nodes": ";".join(nodes), "n_onnx_nodes": len(nodes),
            "in_shapes": ";".join("x".join(map(str, x["Dimensions"])) for x in ins),
            "in_dtypes": ";".join(x.get("Format/Datatype", "") for x in ins),
            "out_shapes": ";".join("x".join(map(str, x["Dimensions"])) for x in outs),
            "out_dtypes": ";".join(x.get("Format/Datatype", "") for x in outs),
            "kernel": "x".join(map(str, l["Kernel"])) if "Kernel" in l else "",
            "stride": "x".join(map(str, l["Stride"])) if "Stride" in l else "",
            "groups": l.get("Groups", ""), "out_maps": l.get("OutMaps", ""),
            "weights_count": w.get("Count", ""), "weights_dtype": w.get("Type", ""),
            "activation": l.get("Activation", ""), "tactic": l.get("TacticName", ""),
            "median_ms": f"{med:.5f}", "mean_ms": f"{float(np.mean(t)) if t else 0.0:.5f}",
            "share_pct": f"{100 * med / total:.2f}" if total else "",
        })

    e2e_med = float(np.median(e2e))
    print(f"{args.engine.name} on {gpu}: {len(layers)} layers")
    print(f"  end-to-end median (no profiler): {e2e_med:.4f} ms")
    print(f"  sum of per-layer medians (profiler): {total:.4f} ms ({total / e2e_med:.2f}x)")
    if unmatched:
        print(f"  WARNING: {len(unmatched)} profiler names not in inspector, e.g. {sorted(unmatched)[:3]}")
    top = sorted(rows, key=lambda r: -float(r["median_ms"]))[:8]
    for r in top:
        print(f"  {float(r['median_ms']):.4f} ms {r['share_pct']:>6}%  {r['type']:<20} {r['name'][:70]}")
    if args.dry_run:
        print("dry run: nothing written")
        return

    out_dir = C.REPO / "results/layers"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.engine.stem
    with (out_dir / f"{stem}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    raw = C.DATA / "layers"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / f"{stem}_inspector.json").write_text(json.dumps(info, indent=1))

    summ = out_dir / "summary.csv"
    new = not summ.exists()
    with summ.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "commit", "engine", "gpu", "n_layers", "warmup", "runs",
                                          "e2e_median_ms", "sum_layer_median_ms", "profiler_overhead_x",
                                          "n_reformat", "reformat_ms", "tensorrt"])
        if new:
            w.writeheader()
        ref = [r for r in rows if r["type"] == "Reformat"]
        w.writerow({"date": dt.date.today().isoformat(), "commit": C.git_commit(), "engine": stem, "gpu": gpu,
                    "n_layers": len(layers), "warmup": args.warmup, "runs": args.runs,
                    "e2e_median_ms": f"{e2e_med:.4f}", "sum_layer_median_ms": f"{total:.4f}",
                    "profiler_overhead_x": f"{total / e2e_med:.2f}", "n_reformat": len(ref),
                    "reformat_ms": f"{sum(float(r['median_ms']) for r in ref):.4f}", "tensorrt": trt.__version__})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blocks = sorted(by_block)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.bar(blocks, [by_block[b] * 1000 for b in blocks], color="#4C72B0")
    ax.set_ylabel("time (µs, profiler median)")
    ax.set_title(f"{stem}: per-block time (sum {total:.3f} ms with profiler; e2e {e2e_med:.3f} ms)", fontsize=9)
    ax.tick_params(axis="x", rotation=70, labelsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}_by_block.png", dpi=120)
    print(f"wrote results/layers/{stem}.csv, {stem}_by_block.png")


if __name__ == "__main__":
    main()
