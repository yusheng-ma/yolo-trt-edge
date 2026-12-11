# Edge YOLO — Roofline-guided TensorRT INT8 + C++/CUDA runtime + performance model

Portfolio project on edge computer-vision inference: make YOLO11n fast on an NVIDIA GPU with TensorRT (FP32/FP16/INT8 + mixed precision), write the C++/CUDA runtime, and explain the speed with a per-layer roofline and an analytical performance model.

Goal: MVP done by mid-December 2026, with real measured numbers.

@machines.local.md

`machines.local.md` is private (git-ignored): machines, accounts, paths and personal context. Read it before running anything. Never copy its contents into committed files (README, DEVLOG, code, comments, commit messages).

## Communication

- Talk to me in **Traditional Chinese (繁體中文)**.
- Code, comments, commit messages, README and DEVLOG entries: **English**.
- I review every diff. Keep changes small and say *why* in one or two lines.
- Before a multi-step change, show the plan first and wait for my OK.

## Environment constraints

- No root, no Docker. Install everything into one conda env named `edge-yolo`, defined in `env/environment.yml`.
- Keep CUDA versions aligned: the `cuda-toolkit` (nvcc, headers) must match the CUDA major/minor that TensorRT and PyTorch are built for (CUDA 12.x). Write the chosen versions in DEVLOG.
- **GPU hardware counters are not available** (profiling is admin-only). Do not plan on Nsight Compute metrics. Per-layer FLOPs/bytes are computed **analytically** from layer shapes. Per-layer latency comes from the TensorRT profiler, and timelines from Nsight Systems (no counters needed).
- Large files (datasets, ONNX models, TensorRT engines, raw profiler reports) live outside the repo on local disk, symlinked as `data/` and `engines/` (both git-ignored). Paths are in `machines.local.md`.

## Rules for numbers

- Every number must come from an actual run. Never estimate, extrapolate or invent a number and present it as measured.
- Every number in DEVLOG or README must point to a file in `results/` and the commit that produced it.
- Benchmarks run only on an idle GPU (no other process on it), otherwise the numbers are invalid.
- Benchmark protocol (record all of it with each result): warmup iterations, timed iterations, median and p90 latency, batch size, input resolution, precision, GPU name, driver/CUDA/TensorRT versions, and the GPU state during the run (SM/memory clock, temperature, power from `nvidia-smi`). Clocks cannot be locked (no root); say so in the results.
- Time GPU work with CUDA events (or the TensorRT profiler), not wall-clock around async calls.
- Accuracy is COCO val2017 mAP50-95 computed with `pycocotools`, the same script for every variant.

## Engineering rules

- Make it work end to end first, then optimize. Commit at every working step (small commits).
- Profiling and benchmark scripts always write **CSV (+ PNG plots)** to `results/`. Do not depend on any GUI to read results.
- Core tools are CLIs callable from scripts (and later from an agent):
  - `build_engine` (ONNX → TensorRT engine for a given precision/config)
  - `run_benchmark` (engine → latency/throughput CSV)
  - `eval_coco` (engine or model → mAP CSV)
- Pin versions in `env/environment.yml`. Note any install workaround in DEVLOG.
- Never commit secrets, private hostnames, usernames or absolute home paths.

## DEVLOG.md

After each finished step, add an entry at the **top** of `DEVLOG.md`:

```
## YYYY-MM-DD — <short title>
- Done: ...
- Numbers: ... (results/<file>.csv, commit <sha>)
- Problems / surprises: ...
- Next: ...
```

A weekly summary is synced from this file, so keep it accurate and concise.

## Scope

**A. Inference pipeline**
- Baseline: PyTorch YOLO11n on COCO val2017 (5k images): mAP50-95 and latency.
- ONNX → TensorRT engines: FP32, FP16, INT8 (PTQ with entropy/minmax calibration).
- C++ inference runtime (TensorRT C++ API) with a hand-written fused CUDA preprocessing kernel (letterbox + normalize + HWC→CHW), and CPU decode/NMS. Measure NMS time at the eval threshold (conf 0.001) and a deployment threshold (conf 0.25); if it is on the critical path, overlap it with the next frame's inference (CPU/GPU pipelining) instead of porting it to the GPU (on edge SoCs, branchy post-processing usually runs on the Arm cores next to the accelerator). Write the trade-off down; NMS-free detectors (e.g. YOLOv10) as related work.
- Nsight Systems: end-to-end pre/infer/post time breakdown.

**B. Architecture analysis**
- Per-layer roofline: TensorRT profiler latency per layer; analytical FLOPs and compulsory bytes per fused layer (via the engine inspector); one roofline per precision.
- Analytical performance model: latency ≈ max(FLOPs / peak compute, bytes / bandwidth) + overhead. Report predicted vs. measured error.
- What-if studies: half the bandwidth, double the INT8 throughput, another GPU's specs.

**C. Tie them together**
- Cost-aware mixed precision: choose which layers stay FP16 using both quantization sensitivity and the real INT8 gain (memory-bound layers gain little). Target: < 1 point mAP drop.
  - Measured from the all-INT8 end (W2-4 showed that one INT8 group inside an FP16 network is always slower — reformats at its boundaries — and that per-group effects measured that way are not additive). Per group (YOLO block; head split into box / cls / rest), with every other conv/matmul INT8 and only that group FP16: **recovery** = mAP gained vs. all-INT8; **cost** = latency added vs. all-INT8 (includes the reformats it creates). Explained, and predicted for other GPUs, by the roofline / performance model.
  - Compare four selection methods on one mAP-vs-latency Pareto plot:
    - A. All INT8 (reference).
    - B. Sensitivity only: keep the top-k groups with the largest recovery in FP16 (common practice).
    - C. Cost only: keep the groups that are cheapest to revert in FP16.
    - D. Cost-aware (ours): ILP (`scipy.optimize.milp`) minimizing added latency subject to the mAP-drop budget, using both inputs. Related work to cite: HAQ (hardware-aware mixed precision), HAWQ-V3 (Hessian sensitivity + ILP).
  - Additivity is an assumption, not a fact: every selected configuration is built and measured (full 5000-image mAP + run_benchmark); predicted vs. measured is reported. If it does not hold, add boundary (reformat) terms between neighboring groups to the ILP.
  - Known risk: TensorRT fuses layers and picks precisions itself; per-layer precision needs `OBEY_PRECISION_CONSTRAINTS`, and fused layers are not 1:1 with ONNX nodes. Resolve the layer mapping first in W2.
- Outputs: benchmark table (precision × mAP × latency × throughput × GPU memory), Pareto plot, per-layer roofline plots, reproducible scripts.

**Stretch (only if time allows):** interactive visualization page, multi-frame CUDA-streams pipeline, SASS check of the fused kernel, CUDA vs. OpenCV CPU preprocessing, an agent that automates part of the search, with measured gains vs. a baseline.

Model: **YOLO11n** (Ultralytics, AGPL-3.0 → this repo is AGPL-3.0 too).

## Schedule

| Week | Dates | Work |
|---|---|---|
| W1 | 11/24–11/30 | Env, PyTorch baseline, ONNX, TensorRT FP32/FP16/INT8, COCO eval |
| W2 | 12/1–12/7 | Per-layer profiling, roofline, sensitivity, cost-aware mixed precision |
| W3 | 12/8–12/14 | C++ runtime, fused CUDA preprocessing, Nsight Systems, perf-model validation + what-if |
| W4 | 12/15–12/21 | Visualization, README, write-up |
| Buffer | 12/22–1/3 | Polish |

If time is short, cut visualization and stretch items first; keep the MVP and the performance model.

## Suggested layout

```
edge-yolo/
  CLAUDE.md  DEVLOG.md  README.md  LICENSE  .gitignore
  machines.local.md            # private, git-ignored
  env/environment.yml
  scripts/      # Python CLIs: build_engine, run_benchmark, eval_coco, export_onnx
  cpp/          # C++ runtime, CUDA kernels, CMakeLists.txt
  analysis/     # roofline, performance model, plotting
  results/      # CSV + PNG (committed)
  data/ -> local disk          # git-ignored symlink
  engines/ -> local disk       # git-ignored symlink
```
