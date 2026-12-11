#!/usr/bin/env python3
"""Build and measure mixed-precision configs: every conv/matmul INT8 except the listed groups (FP16).

Each config is built (minmax calibration cache reused), evaluated on all 5000 val2017 images
and benchmarked (run_benchmark, batch 1). The all-INT8 reference is benchmarked again at the
start and end of every run to track drift. Groups are the ones of sweep_sensitivity.py, named
by slug: m00..m22, m23_box, m23_cls, m23_rest.

Results: results/mixed/eval.csv, results/mixed/bench.csv, results/mixed/configs.csv.
Finished configs are skipped, so the script can be re-run after a stop.

Example (cumulative greedy-style prefixes):
    CUDA_VISIBLE_DEVICES=0 python scripts/measure_mixed.py \\
        --calib-cache engines/yolo11n_640_int8_minmax_rtx4090.calib.cache \\
        --config m23_rest --config m23_rest,m10 --config m23_rest,m10,m09
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import common as C
from sweep_sensitivity import done_variants, groups, require_idle, run

PY = sys.executable
OUT = C.REPO / "results/mixed"
S = ["scripts/" + n for n in ("build_engine.py", "eval_coco.py", "run_benchmark.py")]


def slug(gname: str) -> str:
    s = gname.split(" ")[0].replace("model.", "m")
    return s if " " not in gname else s + "_" + gname.split(" ")[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--calib-cache", type=Path, required=True)
    ap.add_argument("--config", action="append", required=True,
                    help="comma-separated group slugs kept in FP16 (repeatable)")
    ap.add_argument("--ref-engine", type=Path, help="all-INT8 reference engine "
                    "(default engines/yolo11n_640_int8_minmax_loo_ref_all-INT8_<gpu>.engine)")
    ap.add_argument("--note", default="mixed-precision configs")
    args = ap.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit():
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to exactly one GPU index (shared server policy).")

    import torch

    gtag = C.gpu_tag(torch.cuda.get_device_name(0))
    G = {slug(g): r for g, r in groups()}
    ref = args.ref_engine or C.ENGINES / f"yolo11n_640_int8_minmax_loo_ref_all-INT8_{gtag}.engine"
    OUT.mkdir(parents=True, exist_ok=True)
    eval_csv, bench_csv, cfg_csv = OUT / "eval.csv", OUT / "bench.csv", OUT / "configs.csv"

    def bench(engine: Path, variant: str, note: str) -> str:
        require_idle()
        out = run([PY, S[2], "--backend", "trt", "--model", str(engine), "--variant", variant, "--no-plot",
                   "--csv", str(bench_csv), "--note", note])
        return " ".join(l.split()[-1] for l in out.splitlines() if "median_ms" in l)

    print("ref all-INT8 (drift, start):", bench(ref, "mix_ref_all-INT8", f"{args.note}; reference, start"), flush=True)
    rows = list(csv.DictReader(cfg_csv.open())) if cfg_csv.exists() else []
    done_e, done_b = done_variants(eval_csv), done_variants(bench_csv)
    for k, cfg in enumerate(args.config):
        keys = cfg.split(",")
        if unknown := [s for s in keys if s not in G]:
            raise SystemExit(f"unknown group slug(s) {unknown}; known: {sorted(G)}")
        variant = "mix_" + "+".join(keys)
        # every layer except the kept groups; group regexes start with '^'
        regex = "^(?!(?:" + "|".join(G[s][1:] for s in keys) + "))"
        engine = C.ENGINES / f"yolo11n_640_int8_minmax_{variant}_{gtag}.engine"
        if not engine.exists():
            require_idle()
            run([PY, S[0], "--precision", "int8", "--calib", "minmax", "--calib-cache", str(args.calib_cache),
                 "--int8-layers", regex, "--name", variant])
        info = json.loads(engine.with_suffix(".json").read_text())
        if variant not in {r["variant"] for r in rows}:
            rows.append({"variant": variant, "fp16_groups": " ".join(keys), "regex": regex,
                         "int8_layers_forced": info.get("int8_layers_forced", ""),
                         "fp16_layers_pinned": info.get("fp16_layers_pinned", ""),
                         "precision_constraints": info.get("precision_constraints", ""),
                         "conv_kernels_int8_out": info.get("conv_kernels_int8_out", ""),
                         "build_commit": info.get("commit", "")})
            with cfg_csv.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        if variant not in done_e:
            require_idle()
            run([PY, S[1], "--backend", "trt", "--model", str(engine), "--csv", str(eval_csv),
                 "--variant", variant, "--precision", "mixed", "--note", args.note])
        lat = bench(engine, variant, args.note) if variant not in done_b else "(bench done)"
        print(f"[{k + 1}/{len(args.config)}] {variant:<36s} {lat}", flush=True)
    print("ref all-INT8 (drift, end):", bench(ref, "mix_ref_all-INT8", f"{args.note}; reference, end"), flush=True)
    print("measure_mixed done")


if __name__ == "__main__":
    main()
