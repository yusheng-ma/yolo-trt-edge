# Making YOLO11n fast on a GPU, and explaining why it is (not) faster

TensorRT FP32/FP16/INT8 and mixed precision for YOLO11n, a C++/CUDA runtime, and an analytical latency model that
predicted a second GPU before it was measured. RTX 4090 unless noted; batch 1, 640×640. Every number links to a CSV
in [`results/`](results/) and the commit that produced it; [`DEVLOG.md`](DEVLOG.md) has the full log.

## Overview

**Network only** (input already on the GPU, median of 1000 runs):

| # | Step | Latency | vs. PyTorch | mAP50-95 |
|---|---|---|---|---|
| 0 | PyTorch FP32 | 1721 µs | 1.0× | 0.3930 |
| 1 | TensorRT FP32 | 906 µs | 1.9× | 0.3930 |
| 2 | TensorRT FP16 | 547 µs | 3.1× | 0.3930 |
| 3 | + CUDA graph (C++) | 424 µs | 4.1× | 0.3930 |
| 4 | INT8 (PTQ, minmax) | 346 µs | 5.0× | 0.3790 |

**Whole pipeline, per frame** (raw frames as a camera delivers them; letterbox, network, decode + NMS at conf 0.25):

| # | Step | Per frame | Frames/s | vs. Python | mAP50-95 |
|---|---|---|---|---|---|
| 0 | Python: OpenCV → TensorRT FP16 → torch NMS | 2179 µs\* | 459 | 1.0× | 0.3930 |
| 1 | C++: fused CUDA letterbox + CUDA graph, CPU NMS | 908 µs | 1102 | 2.4× | 0.3931 |
| 2 | + threshold on the GPU, download only candidates | **554 µs** | **1804** | **3.9×** | **0.3931** |
| 3 | INT8 network | 482 µs | 2077 | 4.5× | 0.3790 |
| 3b | mixed INT8/FP16 (ILP) instead of INT8 | 491 µs | 2038 | 4.4× | 0.3800 |
| 4 | INT8 + overlap CPU/GPU across frames | 426 µs† | 2347 | 5.1× | 0.3790 |

Step 2 is the best point without losing accuracy. \* Sum of stage means; other rows wall-clock over 500 frames.
† Time between frames; per-frame latency 851 µs. mAP on all 5000 COCO val2017 images (conf 0.001), speed at conf 0.25.
Sources: [`benchmark.csv`](results/benchmark.csv) @ 2663296, [`graph/bench.csv`](results/graph/bench.csv) @ 16ffca6,
[`e2e/stages.csv`](results/e2e/stages.csv) @ 5554bd9, [`pipeline/pipeline_post.csv`](results/pipeline/pipeline_post.csv)
@ 18e2186 / b8af200, mAP [`coco_eval.csv`](results/coco_eval.csv), [`cpp/eval.csv`](results/cpp/eval.csv).

**Findings**

1. **INT8 is only 1.18× faster than FP16 at batch 1** (vs. a measured 2.13× math ratio): the time goes to ~170 small
   kernels with a fixed cost each, not to math. The gain grows to 1.54× at batch 32.
2. **A latency model from microbenchmarks alone** is within 12–13% on the 4090 at batch 1 and **predicted the RTX 3090
   within 5–15% before it was measured**. What-if: −40% from halving per-kernel cost, ≤4% from 2× INT8 throughput.
3. **Mixed precision by ILP** never missed its accuracy budget; post-training quantization of this model plateaus at
   about −1.2 mAP however it is calibrated.
4. **Outside the network**, fusing preprocessing (8.8× vs. OpenCV) and reducing the 2.8 MB output on the GPU gave
   the largest end-to-end wins.

---

## 1. TensorRT and INT8 calibration

- Calibration matters most: entropy calibration loses **6.55** mAP points (0.3275), minmax **1.40** (0.3790).
- Keeping the whole detection head in FP16 recovers only 0.17 points: the loss is spread over the network.
- Full table with throughput and GPU memory: [`results/summary.csv`](results/summary.csv).

## 2. Why INT8 is only 1.18× faster at batch 1

- **The GPU is mostly not doing math**: 176 kernels, median 2.5 µs each, 117 µs idle between them (Nsight Systems,
  [`nsys/summary.csv`](results/nsys/summary.csv)).
- **Layers cannot fill the GPU**: 75 of 85 FP16 convolutions launch less than one wave of thread blocks.
- **The classic roofline explains only 31% (FP16) / 24% (INT8)** of the latency ([`roofline/`](results/roofline/)).
- **Batch size is what unlocks INT8**: 1.18× → 1.24× → 1.42× → 1.54× at batch 1/4/16/32 ([`batch/batch.csv`](results/batch/batch.csv)).

![batch sweep](results/batch/batch.png)

## 3. CUDA graph

Replaying the TensorRT enqueue from a CUDA graph removes the CPU launch of each kernel: **−23%** (FP16 547 → 424 µs,
INT8 459 → 346 µs). The saving is ~113–153 µs at every batch size, a fixed cost per kernel. It cannot remove each
kernel's own GPU-side cost, which the model below captures.

## 4. Latency model, checked on a second GPU

Per fused layer *i* (FLOPs *F*, activation bytes *A*, weight bytes *W*, *k* kernels, *n* thread blocks), with every
hardware parameter measured by a microbenchmark ([`ceilings.csv`](results/ceilings.csv)) and nothing fitted to YOLO:

```
t_i = α·k_i + max(F_i / P_dtype, (A_i + W_i) / BW_i) / u_i      latency = Σ t_i
BW_i: L2 if the layer fits, else DRAM;  u_i = SM fill;  α = 1.58 µs (tiny real kernel)
```

- Error at batch 1: classic roofline −57% / −69%, this model **−12% / −13%** (FP16 / INT8); batch 4–32: −19% to −37%.
- **RTX 3090, predicted first** (prediction committed in c821f26, then measured): −5% / −15% at batch 1; the
  3090/4090 slowdown within 8% at batch 1 and 32 ([`cross_gpu.csv`](results/perf_model/cross_gpu.csv)).
- **What-if**: for batch-1 edge inference, fewer or cheaper kernels is the lever, not TOPS; bandwidth matters at large batch.

![what-if vs. measurement](results/perf_model/what_if_vs_measured.png)

## 5. Mixed precision

Per YOLO block, measured from the all-INT8 end: **recovery** (mAP regained) and **cost** (latency added, including
INT8↔FP16 conversions) when only that block is FP16. An ILP (`scipy.optimize.milp`) minimizes latency under an mAP
budget; every chosen configuration was built and measured ([`mixed/pareto.csv`](results/mixed/pareto.csv)).

- At a 1.25-point budget: ILP −1.20 at +10 µs; "largest recovery first" −1.31 at +20 µs (misses the budget).
- The additive model holds up to 5 groups (within 0.2 points / 6 µs) and breaks at 19, where boundaries dominate.
- **PTQ plateaus at ~−1.2 mAP**: best mixed config 0.3810, NVIDIA ModelOpt 0.3805, FP16 head 0.3807. The < 1 point
  target would need quantization-aware training. TensorRT's own precision choice is already on the Pareto front.

![mixed precision Pareto](results/mixed/pareto.png)

## 6. The C++ pipeline

- **Fused preprocessing** (letterbox + /255 + HWC→CHW in one kernel on the raw uint8 image): 63 µs including upload
  vs. 557 µs in OpenCV; the kernel itself is 9.7 µs ([`cpp/preprocess.csv`](results/cpp/preprocess.csv)).
- **Post-processing placement**: the head outputs 8400 × 80 scores (2.8 MB). Downloading and scanning them on the CPU
  cost 320–410 µs (113 µs download + 205–297 µs scan) for ~5 final boxes. A GPU kernel keeps only scores above the threshold (download ~32 KB); NMS stays on
  the CPU, as on an edge SoC's Arm cores. Same detections, same mAP.
- **Overlap vs. latency**: running the CPU part of frame *i* during the GPU part of frame *i+1* gives +52% when the
  CPU work is large, but after the GPU filter only +10–13% fps at ~2× latency. For one real-time camera,
  serial + GPU filter is the better point.

![pipeline throughput](results/pipeline/pipeline_post.png)

## Reproduce

```bash
conda env create -f env/environment.yml && conda activate edge-yolo
export CUDA_VISIBLE_DEVICES=0 EDGE_YOLO_DATA=/path/to/data EDGE_YOLO_ENGINES=/path/to/engines
python scripts/export_onnx.py && python scripts/build_engine.py --precision fp16      # fp32 | int8 --calib minmax
python scripts/eval_coco.py --backend trt --model $EDGE_YOLO_ENGINES/<engine> --precision fp16
python scripts/run_benchmark.py --backend trt --model $EDGE_YOLO_ENGINES/<engine>
cpp/fetch_deps.sh && cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build
```

Analysis and benchmark scripts are in [`analysis/`](analysis/) and [`scripts/`](scripts/), each with a docstring.
Every benchmark refuses to run if another process is on the GPU and records clocks, temperature and power
(clocks cannot be locked without root).

## Limitations

- The model under-predicts at batch ≥ 4 and uses the 4090's engine structure for the 3090.
- INT8 uses TensorRT's implicit-quantization calibrators (deprecated in TensorRT 10; compared once with ModelOpt Q/DQ).
- JPEG decode (stb_image) is 1.4× slower than OpenCV; it only matters for JPEG input, not camera frames.

## Related work

Roofline (Williams et al., CACM 2009) · Integer quantization for inference (Wu et al., 2020) · HAQ (Wang et al.,
CVPR 2019) · HAWQ-V3 (Yao et al., ICML 2021) · Hockney latency + work model (1994) · YOLOv10, NMS-free (Wang et al., 2024).

## License

AGPL-3.0, same as Ultralytics YOLO11. See [LICENSE](LICENSE).
