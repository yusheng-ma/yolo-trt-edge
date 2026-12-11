#!/usr/bin/env python3
"""Headline benchmark table (RTX 4090, batch 1): precision x mAP x latency x throughput x GPU memory.

Every cell is read from a committed CSV row (file + variant + commit are listed per row), nothing is typed in.
Network-only latency from run_benchmark (Python, plain launches); the C++ CUDA-graph latency is a separate
column where it was measured. mAP: COCO val2017, all 5000 images, pycocotools.

Writes results/summary.csv and results/summary.md (the Markdown table used in the README).
"""
from __future__ import annotations

import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"

# name, (mAP file, variant, commit), (benchmark file, variant, commit), (graph-latency precision or None)
ROWS = [
    ("PyTorch FP32", ("coco_eval.csv", "pytorch_fp32", "9a1e585"), ("benchmark.csv", "pytorch_fp32", "2663296"), None),
    ("PyTorch FP16", None, ("benchmark.csv", "pytorch_fp16", "2663296"), None),
    ("TensorRT FP32", ("coco_eval.csv", "trt_yolo11n_640_fp32_rtx4090", "2663296"),
     ("benchmark.csv", "trt_fp32", "2663296"), None),
    ("TensorRT FP16", ("coco_eval.csv", "trt_yolo11n_640_fp16_rtx4090", "2663296"),
     ("benchmark.csv", "trt_fp16", "2663296"), "fp16"),
    ("TensorRT INT8, entropy calibration", ("coco_eval.csv", "trt_yolo11n_640_int8_entropy_rtx4090", "2663296"),
     ("benchmark.csv", "trt_int8_entropy", "2663296"), None),
    ("TensorRT INT8, minmax calibration", ("coco_eval.csv", "trt_yolo11n_640_int8_minmax_rtx4090", "2663296"),
     ("benchmark.csv", "trt_int8_minmax", "2663296"), "int8_minmax"),
    ("INT8, ModelOpt entropy (explicit Q/DQ)", ("modelopt/eval.csv", "trt_yolo11n_640_mo_entropy_int8_qdq_rtx4090", "d861a5c"),
     ("modelopt/bench.csv", "yolo11n_640_mo_entropy_int8_qdq_rtx4090", "d861a5c"), None),
    ("Mixed INT8/FP16, ILP choice (3 groups FP16)", ("mixed/eval.csv", "mix_m23_rest+m10+m09", "407c742"),
     ("mixed/bench.csv", "mix_m23_rest+m10+m09", "407c742"), None),
]


def find(file: str, variant: str, commit: str) -> dict:
    for r in csv.DictReader((R / file).open()):
        # mAP does not depend on the GPU (the PyTorch baseline mAP was measured on the RTX 3090); latency rows must be 4090
        if r["variant"] == variant and r["commit"] == commit and ("4090" in r.get("gpu", "4090")):
            return r
    raise SystemExit(f"no row {variant} @ {commit} in results/{file}")


def main() -> None:
    graph = {r["precision"]: float(r["median_us"]) for r in csv.DictReader((R / "graph/bench.csv").open())
             if "4090" in r["gpu"] and r["mode"] == "graph" and r["batch"] == "1"}
    out = []
    for name, m, b, g in ROWS:
        mr = find(*m) if m else None
        br = find(*b)
        out.append({"variant": name, "mAP50_95": mr["mAP50_95"] if mr else "",
                    "latency_ms": f"{float(br['median_ms']):.3f}", "p90_ms": f"{float(br['p90_ms']):.3f}",
                    "graph_latency_ms": f"{graph[g] / 1000:.3f}" if g else "",
                    "throughput_ips": f"{float(br['throughput_ips']):.0f}", "gpu_mem_mb": br["gpu_mem_mb"],
                    "map_source": f"results/{m[0]} @ {m[2]}" if m else "",
                    "bench_source": f"results/{b[0]} @ {b[2]}"})
    with (R / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    lines = ["| Variant | mAP50-95 | Latency (ms) | C++ + CUDA graph (ms) | Throughput (img/s) | GPU mem (MB) |",
             "|---|---|---|---|---|---|"]
    for r in out:
        lines.append(f"| {r['variant']} | {r['mAP50_95'] or '—'} | {r['latency_ms']} | {r['graph_latency_ms'] or '—'} "
                     f"| {r['throughput_ips']} | {r['gpu_mem_mb']} |")
    (R / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
