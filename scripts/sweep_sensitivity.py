#!/usr/bin/env python3
"""Per-group INT8 sensitivity sweep.

Modes:
    one-int8 : one group INT8, everything else FP16            -> results/sensitivity/
    one-fp16 : one group FP16, every other conv/matmul INT8     -> results/sensitivity_loo/
               ("leave one group out" from all-INT8; the Part C inputs)

For each group (YOLO block model.N; the detection head split into box branch, class
branch and the rest) build an engine with `build_engine.py --int8-layers <group>`, then
    - mAP on the first --subset val2017 images (ranking only; final numbers use all 5000)
    - latency with run_benchmark (network only, batch 1)
References: plain FP16 engine and an all-INT8 engine (every layer forced to INT8), plus the
FP16 latency re-measured every --ref-every groups to track drift.

Uses the shared timing cache and the existing INT8 minmax calibration cache, so builds are short.
Results: results/sensitivity/eval_subset.csv, results/sensitivity/bench.csv,
results/sensitivity/groups.csv (group -> regex, #layers forced).

Example:
    CUDA_VISIBLE_DEVICES=0 python scripts/sweep_sensitivity.py --calib-cache engines/yolo11n_640_int8_minmax_rtx4090.calib.cache
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import common as C

PY = sys.executable
OUTS = {"one-int8": (C.REPO / "results/sensitivity", "sens"), "one-fp16": (C.REPO / "results/sensitivity_loo", "loo")}


def has_math(regex: str, onnx_path: Path) -> bool:
    """Does the group contain any Conv / MatMul node in the ONNX graph?"""
    import onnx
    import re

    pat = re.compile(regex)
    return any(n.op_type in ("Conv", "MatMul") and pat.search(n.name) for n in onnx.load(str(onnx_path)).graph.node)


def groups() -> list[tuple[str, str]]:
    g = [(f"model.{i:02d}", rf"^/model\.{i}/") for i in range(23)]
    g += [("model.23 box (cv2)", r"^/model\.23/cv2\."),
          ("model.23 cls (cv3)", r"^/model\.23/cv3\."),
          ("model.23 rest (dfl, decode)", r"^/model\.23/(?!cv2\.|cv3\.)")]
    return g


def require_idle() -> None:
    vis = os.environ["CUDA_VISIBLE_DEVICES"]
    n = subprocess.check_output(["nvidia-smi", "-i", vis, "--query-compute-apps=pid", "--format=csv,noheader"],
                                text=True).strip()
    if n:
        raise SystemExit(f"GPU busy (pids {n.split()}); stopping the sweep. Re-run to continue (finished groups "
                         "are skipped).")


def run(cmd: list[str], ok_codes=(0,)) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode == 4 and 4 in ok_codes:
        return "NOTHING_TO_QUANTIZE"
    if p.returncode != 0:
        print(p.stdout[-2000:], p.stderr[-2000:])
        raise SystemExit(f"failed: {' '.join(cmd[:4])} ...")
    return p.stdout


def done_variants(path: Path) -> set[str]:
    return {r["variant"] for r in csv.DictReader(path.open())} if path.exists() else set()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=list(OUTS), default="one-int8")
    ap.add_argument("--calib-cache", type=Path, required=True)
    ap.add_argument("--fp16-engine", type=Path, help="reference FP16 engine (default engines/yolo11n_640_fp16_<gpu>)")
    ap.add_argument("--subset", type=int, default=500)
    ap.add_argument("--ref-every", type=int, default=6)
    ap.add_argument("--note", default="sensitivity sweep")
    args = ap.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit():
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to exactly one GPU index (shared server policy).")

    import torch

    gtag = C.gpu_tag(torch.cuda.get_device_name(0))
    fp16 = args.fp16_engine or C.ENGINES / f"yolo11n_640_fp16_{gtag}.engine"
    OUT, prefix = OUTS[args.mode]
    OUT.mkdir(parents=True, exist_ok=True)
    onnx_path = C.MODELS / "yolo11n_640.onnx"
    eval_csv, bench_csv = OUT / "eval_subset.csv", OUT / "bench.csv"
    S = ["scripts/" + n for n in ("build_engine.py", "eval_coco.py", "run_benchmark.py")]

    if args.mode == "one-int8":
        plan = [("ref all-FP16", None)] + groups() + [("ref all-INT8", ".")]
        drift_engine, drift_name = fp16, f"{prefix}_ref_fp16_repeat"
    else:
        # group regexes start with '^'; "everything except the group" = negative lookahead
        plan = [("ref all-INT8", ".")] + [(g, "^(?!" + r[1:] + ")") for g, r in groups()] + [("ref all-FP16", None)]
        drift_engine, drift_name = None, f"{prefix}_ref_int8_repeat"  # set after the all-INT8 build
    meta_rows = []
    prog = C.Progress("sensitivity sweep", total=len(plan))
    done_e, done_b = done_variants(eval_csv), done_variants(bench_csv)
    for k, (gname, regex) in enumerate(plan):
        slug = gname.split(" ")[0].replace("model.", "m") + ("" if " " not in gname else "_" + gname.split(" ")[1])
        variant = f"{prefix}_{slug}"
        group_regex = dict(groups()).get(gname)
        if group_regex and not has_math(group_regex, onnx_path):
            meta_rows.append({"group": gname, "variant": variant, "regex": regex, "int8_layers_forced": 0,
                              "fp16_layers_pinned": "", "precision_constraints": "skipped: no conv/matmul",
                              "conv_kernels_int8_out": 0, "build_seconds": "", "build_commit": C.git_commit()})
            print(f"[{k + 1}/{len(plan)}] {gname:<28s} skipped (no conv/matmul)", flush=True)
            prog.update(k + 1)
            continue
        if regex is None:
            engine = fp16
        else:
            engine = C.ENGINES / f"yolo11n_640_int8_minmax_{variant}_{gtag}.engine"
            if not engine.exists():
                require_idle()
                out = run([PY, S[0], "--precision", "int8", "--calib", "minmax", "--calib-cache",
                           str(args.calib_cache), "--int8-layers", regex, "--name", variant], ok_codes=(0, 4))
                if out == "NOTHING_TO_QUANTIZE":
                    meta_rows.append({"group": gname, "variant": variant, "regex": regex, "int8_layers_forced": 0,
                                      "fp16_layers_pinned": "", "precision_constraints": "skipped: no conv/matmul",
                                      "conv_kernels_int8_out": 0, "build_seconds": "", "build_commit": C.git_commit()})
                    print(f"[{k + 1}/{len(plan)}] {gname:<28s} skipped (no conv/matmul)", flush=True)
                    prog.update(k + 1)
                    continue
        info = json.loads(engine.with_suffix(".json").read_text()) if engine.with_suffix(".json").exists() else {}
        meta_rows.append({"group": gname, "variant": variant, "regex": regex or "",
                          "int8_layers_forced": info.get("int8_layers_forced", 0),
                          "fp16_layers_pinned": info.get("fp16_layers_pinned", ""),
                          "precision_constraints": info.get("precision_constraints", ""),
                          "conv_kernels_int8_out": info.get("conv_kernels_int8_out", ""),
                          "build_seconds": info.get("build_seconds", ""), "build_commit": info.get("commit", "")})
        with (OUT / "groups.csv").open("w", newline="") as f:  # rewritten after every group (survives a stop)
            w = csv.DictWriter(f, fieldnames=list(meta_rows[0]))
            w.writeheader()
            w.writerows(meta_rows)
        if variant not in done_e:
            require_idle()
            run([PY, S[1], "--backend", "trt", "--model", str(engine), "--limit", str(args.subset),
                 "--csv", str(eval_csv), "--variant", variant, "--precision", "mixed", "--note", args.note])
        if drift_engine is None and gname == "ref all-INT8":
            drift_engine = engine
        if variant not in done_b:
            out = run([PY, S[2], "--backend", "trt", "--model", str(engine), "--variant", variant, "--no-plot",
                       "--csv", str(bench_csv), "--note", args.note])
            print(f"[{k + 1}/{len(plan)}] {gname:<28s} " + " ".join(l.split()[-1] for l in out.splitlines()
                                                                     if "median_ms" in l), flush=True)
        if not gname.startswith("ref") and (k % args.ref_every == 0 or k == len(plan) - 2):
            run([PY, S[2], "--backend", "trt", "--model", str(drift_engine), "--variant", drift_name,
                 "--no-plot", "--csv", str(bench_csv), "--note", f"{args.note}; reference drift check after {gname}"])
        prog.update(k + 1)
    prog.close()
    print("sweep done")


if __name__ == "__main__":
    main()
