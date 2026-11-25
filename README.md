# Edge YOLO

Roofline-guided TensorRT INT8 for YOLO11n, a C++/CUDA inference runtime, and an analytical performance model that explains the measured speed.

> **Status: work in progress (week 1).** No benchmark numbers yet. Every number that appears here will link to a CSV in `results/` and the commit that produced it.

## What this project does

1. **Inference pipeline** — PyTorch YOLO11n baseline → ONNX → TensorRT engines (FP32 / FP16 / INT8 PTQ, mixed precision), evaluated on COCO val2017 (mAP50-95 with `pycocotools`).
2. **C++/CUDA runtime** — TensorRT C++ API, a fused CUDA preprocessing kernel (letterbox + normalize + HWC→CHW), GPU decode/NMS; end-to-end timing breakdown with Nsight Systems.
3. **Architecture analysis** — per-layer roofline (TensorRT profiler latency + analytical FLOPs/bytes), an analytical latency model (`max(FLOPs/peak, bytes/BW) + overhead`) with predicted-vs-measured error, and what-if studies (bandwidth, INT8 throughput, other GPUs).
4. **Cost-aware mixed precision** — pick which layers stay FP16 using both quantization sensitivity and the real INT8 speedup per layer.

## Hardware

- Main benchmark GPU: NVIDIA GeForce RTX 4090 (Ada, sm_89).
- Second GPU for development and cross-GPU model validation: NVIDIA GeForce RTX 3090 (Ampere, sm_86).
- GPU clocks cannot be locked (no root); clock/temperature/power are recorded with every result instead.

## Setup

```bash
conda env create -f env/environment.yml
conda activate edge-yolo
```

Large files (COCO, ONNX models, TensorRT engines, raw profiler reports) live on local disk and are symlinked as `data/` and `engines/` (git-ignored). Scripts read `EDGE_YOLO_DATA` / `EDGE_YOLO_ENGINES` to override these locations per machine.

Expected data layout:

```
data/coco/val2017/                         # 5000 images
data/coco/annotations/instances_val2017.json
```

## Layout

```
env/        conda environment
scripts/    Python CLIs: export_onnx, build_engine, run_benchmark, eval_coco
cpp/        C++ runtime, CUDA kernels
analysis/   roofline, performance model, plots
results/    CSV + PNG (committed)
```

## License

AGPL-3.0 (same as Ultralytics YOLO11). See [LICENSE](LICENSE).
