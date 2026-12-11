# Making YOLO11n fast on a GPU, and explaining why it is (not) faster

TensorRT FP32/FP16/INT8 and mixed precision for YOLO11n, a C++/CUDA inference runtime, and an analytical
latency model that predicted a second GPU before it was measured.

Every number below comes from a run on an idle GPU and links to a CSV in [`results/`](results/) and the commit
that produced it ([`DEVLOG.md`](DEVLOG.md) has the full log). Main GPU: NVIDIA GeForce RTX 4090 (Ada, sm_89);
second GPU for the cross-GPU check: RTX 3090 (Ampere, sm_86). TensorRT 10.16.1, CUDA 12.9, driver 580.159.04.
GPU clocks cannot be locked (no root), so SM/memory clock, temperature and power are recorded with every result.
Accuracy is COCO val2017 mAP50-95 on all 5000 images (`pycocotools`, one script for every variant).

## Overview

**Table 1: the network alone** (batch 1, 640×640, input already on the GPU, median of 1000 runs).

| # | Step | Latency | vs. previous | vs. PyTorch | mAP50-95 |
|---|---|---|---|---|---|
| 0 | PyTorch FP32 (eager) | 1721 µs | — | 1.0× | 0.3930 |
| 1 | TensorRT FP32 | 906 µs | 1.90× | 1.9× | 0.3930 |
| 2 | TensorRT FP16 | 547 µs | 1.66× | 3.1× | 0.3930 |
| 3 | + CUDA graph (C++ runtime) | 424 µs | 1.29× | 4.1× | 0.3930 |
| 4 | INT8 (post-training quantization, minmax) | 346 µs | 1.23× | 5.0× | 0.3790 |

Sources: rows 0–2 [`results/benchmark.csv`](results/benchmark.csv) @ 2663296; rows 3–4
[`results/graph/bench.csv`](results/graph/bench.csv) @ 16ffca6; mAP [`results/coco_eval.csv`](results/coco_eval.csv) @ 2663296.
Ratios are computed from those rows.

**Table 2: the whole pipeline, per frame** (raw RGB frames as a camera ISP would deliver them, so no JPEG decode;
resize/letterbox, network, decode + NMS at a deployment confidence threshold of 0.25; batch 1).

| # | Step | Time per frame | Frames/s | vs. Python | mAP50-95 |
|---|---|---|---|---|---|
| 0 | Python pipeline: OpenCV letterbox → TensorRT FP16 → torch decode + NMS | 2179 µs\* | 459 | 1.0× | 0.3930 |
| 1 | C++ runtime: fused CUDA letterbox, network in a CUDA graph, CPU decode + NMS | 908 µs | 1102 | 2.4× | 0.3931 |
| 2 | + threshold on the GPU, download only the candidates (NMS stays on the CPU) | 554 µs | 1804 | 3.9× | 0.3931 |
| 3 | INT8 network (trades 1.4 mAP points for speed) | 482 µs | 2077 | 4.5× | 0.3790 |
| 4 | + overlap CPU and GPU work across frames (throughput mode) | 426 µs† | 2347 | 5.1× | 0.3790 |

Without giving up accuracy, the best end-to-end point is step 2 (FP16): **3.9× the Python pipeline, 1804 frames/s
at 554 µs per frame, same mAP**. Steps 3–4 trade 1.4 points for another 15–30%.

\* Sum of per-stage means ([`results/e2e/stages.csv`](results/e2e/stages.csv) @ 5554bd9); rows 1–4 are wall-clock
over 500 frames ([`results/pipeline/pipeline_post.csv`](results/pipeline/pipeline_post.csv) @ 18e2186).
† Time between frames; each frame's latency grows to 851 µs (step 3: 482 µs). mAP is evaluated at the usual
evaluation threshold (conf 0.001) on all 5000 val2017 images: row 0 [`results/coco_eval.csv`](results/coco_eval.csv) @ 2663296,
rows 1–4 through the C++ runtime [`results/cpp/eval.csv`](results/cpp/eval.csv) @ 14be384 / 18e2186 (GPU filter); speed is at the
deployment threshold 0.25.

**What the project found**

- At batch 1, INT8 is only **1.18×** faster than FP16, against a measured **2.13×** math-throughput ratio. The time
  goes to ~170 small kernels, each with a fixed cost, not to math. The INT8 gain grows to **1.54×** at batch 32.
- An analytical latency model built only from microbenchmarks predicts the 4090 within **12–13%** at batch 1, and
  predicted an **RTX 3090 within 5–15% before it was measured**. What-if: halving the per-kernel cost (more fusion)
  saves ~40% at batch 1; doubling INT8 throughput saves ≤4%.
- Mixed precision chosen by an ILP over measured per-group accuracy and latency never misses its accuracy budget;
  post-training quantization of this model plateaus at about **−1.2 mAP** no matter how it is calibrated.
- In the full pipeline the biggest wins were outside the network: fusing preprocessing (**8.8×** vs. OpenCV) and
  shrinking the 2.8 MB output on the GPU before the download.

---

## 1. TensorRT engines and INT8 calibration

`build_engine.py` turns the ONNX export into FP32 / FP16 / INT8 engines; INT8 uses post-training quantization
(PTQ) calibrated on 512 COCO *train2017* images.

| Variant | mAP50-95 | Latency | Throughput | GPU memory |
|---|---|---|---|---|
| PyTorch FP32 | 0.3930 | 1.721 ms | 588 img/s | 614 MB |
| TensorRT FP32 | 0.3930 | 0.906 ms | 1107 img/s | 482 MB |
| TensorRT FP16 | 0.3930 | 0.547 ms | 1858 img/s | 534 MB |
| TensorRT INT8, entropy calibration | 0.3275 | 0.459 ms | 2192 img/s | 472 MB |
| TensorRT INT8, minmax calibration | 0.3790 | 0.456 ms | 2205 img/s | 472 MB |

[`results/summary.csv`](results/summary.csv) (each row names its source CSV and commit).

- The calibration method matters more than anything else: entropy (KL) calibration clips outliers this model needs
  and loses 6.55 points; minmax loses 1.40.
- Keeping the whole detection head in FP16 recovers only 0.17 of those 1.40 points (0.3807) and costs ~9% latency
  ([`results/coco_eval.csv`](results/coco_eval.csv) @ e78db40). The loss is spread over the network.

## 2. Why INT8 is only 1.18× faster at batch 1

The per-layer table (TensorRT profiler + engine inspector) and an Nsight Systems kernel trace (no hardware counters
needed) show where the time goes:

- **The GPU is mostly not doing math.** FP16 runs 176 kernels with a median of 2.5 µs each, and the GPU sits idle
  117 µs between them (80.7% busy, [`results/nsys/summary.csv`](results/nsys/summary.csv) @ 37bbdc4).
- **Most layers cannot fill the GPU.** 75 of 85 FP16 convolutions launch fewer thread blocks than the 4090 has
  SMs (128), i.e. less than one wave.
- **INT8 convolutions are only ~10% faster than FP16 ones** in total (414 vs. 458 µs); about a quarter of all layer
  time is reformatting between layouts and precisions ([`results/layers/layer_types.csv`](results/layers/layer_types.csv) @ 67c2030).
- **The classic roofline explains 31% (FP16) / 24% (INT8)** of the measured latency: almost every layer sits one to
  two orders of magnitude below both the memory and the compute roof
  ([`results/roofline/summary.csv`](results/roofline/summary.csv) @ d652ac3).

![per-layer roofline, FP16](results/roofline/yolo11n_640_fp16_rtx4090_roofline.png)

Ceilings used everywhere are measured, not taken from the datasheet ([`results/ceilings.csv`](results/ceilings.csv)):
DRAM 956 GB/s (95% of spec), FP16 tensor 284–289 TFLOPS, INT8 tensor 604–625 TOPS, an empty kernel 0.77 µs and a
tiny real GEMM kernel 1.58 µs when replayed back to back in a CUDA graph.

### When does INT8 pay off? Batch size

![batch sweep](results/batch/batch.png)

| Batch | FP16 img/s | INT8 img/s | INT8 / FP16 |
|---|---|---|---|
| 1 | 1854 | 2193 | 1.18× |
| 4 | 4844 | 6029 | 1.24× |
| 16 | 7240 | 10287 | 1.42× |
| 32 | 6857 | 10527 | 1.54× |

[`results/batch/batch.csv`](results/batch/batch.csv) @ e5646e8. As the batch grows, kernels fill the SMs and fixed
costs are shared by more images; batch 32 reaches 72% of the 2.13× math ratio.

## 3. CUDA graph: removing the CPU from the launch path

Without a graph, the CPU launches each of the ~170 kernels and the GPU waits in between. Capturing the TensorRT
`enqueueV3` once into a CUDA graph and replaying it removes that cost.

| | Plain launches | CUDA graph | Saved |
|---|---|---|---|
| FP16, batch 1 | 547 µs | 424 µs | 123 µs (−23%) |
| INT8, batch 1 | 459 µs | 346 µs | 113 µs (−25%) |
| FP16, batch 32 | 4661 µs | 4509 µs | 153 µs |

[`results/graph/bench.csv`](results/graph/bench.csv) @ 16ffca6. The saving is about the same at every batch size:
a fixed ~0.7–0.9 µs per kernel, matching the idle gaps in the Nsight trace. What a graph cannot remove is each
kernel's own GPU-side cost, which section 4 models.

## 4. A latency model that predicts another GPU

Built term by term from the roofline, using only microbenchmarks of the GPU (nothing fitted to YOLO latency). Per
fused layer *i*, with FLOPs *F*, activation bytes *A*, weight bytes *W*, *k* kernels and *n* thread blocks:

```
t_i = α·k_i + max( F_i / P_dtype , (A_i + W_i) / BW_i ) / u_i        latency = Σ t_i
BW_i = L2 bandwidth if the layer's working set fits in L2, else DRAM
u_i  = n_i / (ceil(n_i / N_SM) · N_SM)                                (SM fill, wave quantization)
α    = 1.58 µs, per-kernel latency of a tiny real kernel in a CUDA graph
```

![model ablation](results/perf_model/perf_model.png)

| Model (each adds one term) | FP16 b1 error | INT8 b1 error |
|---|---|---|
| M0: roofline, DRAM | −57% | −69% |
| M4: + L2, SM fill, per-kernel latency | **−12%** | **−13%** |

Errors vs. the CUDA-graph measurement ([`results/perf_model/predictions.csv`](results/perf_model/predictions.csv)).
At batch 4–32 the model still under-predicts by 19–37%: the work term is too optimistic for real convolution
tactics.

**RTX 3090, predicted before measuring.** The 3090's ceilings were measured, the model's prediction was committed
(c821f26, [`prediction_before_measuring_rtx3090.csv`](results/perf_model/prediction_before_measuring_rtx3090.csv)),
and only then were 3090 engines built and timed. Batch-1 error: **−5% (FP16) / −15% (INT8)**. The question a
what-if answers, "how much slower is the 3090?", came out within 8% at batch 1 and 32:

| | Predicted 3090 / 4090 | Measured | Error |
|---|---|---|---|
| FP16, batch 1 | 1.61× | 1.49× | +8% |
| INT8, batch 1 | 1.49× | 1.52× | −2% |
| FP16, batch 32 | 1.83× | 1.86× | −2% |
| INT8, batch 32 | 1.83× | 1.93× | −5% |

[`results/perf_model/cross_gpu.csv`](results/perf_model/cross_gpu.csv); batch 4/16 are off by up to 16%.

**What-if: one hardware parameter at a time.**

![what-if vs. measurement](results/perf_model/what_if_vs_measured.png)

For batch-1 edge inference the lever is fewer or cheaper kernels (−37% / −42% when the per-kernel cost halves), not
more TOPS (2× INT8 throughput: ≤4%). Bandwidth only matters once the batch is large (half bandwidth: +80% at batch 32).
These rows are predictions; the RTX 3090 row is the one that could be checked.

## 5. Mixed precision: which layers stay FP16?

Reverting part of an all-INT8 network to FP16 recovers accuracy but adds format conversions at every
INT8↔FP16 boundary. Measured from the all-INT8 end, per YOLO block (head split into box / class / rest):
**recovery** = mAP regained and **cost** = latency added when only that group is FP16. Four ways to choose:
A all-INT8, B largest recovery first, C cheapest first, D an ILP (`scipy.optimize.milp`) minimizing added latency
under an accuracy budget. Every chosen configuration was built and measured.

![mixed precision Pareto](results/mixed/pareto.png)

| Budget (max drop vs. FP16) | B: sensitivity only | C: cost only | D: ILP |
|---|---|---|---|
| 1.25 points | 1.31 drop, +19.9 µs ✗ | 1.17, +14.0 µs ✓ | **1.20, +10.2 µs ✓** |
| 1.0 points | 1.13 ✗ | 0.12 ✓, but slower than FP16 | 1.07 ✗ |

[`results/mixed/pareto.csv`](results/mixed/pareto.csv).

- The ILP never missed a budget and always had the smallest latency cost among methods that met it.
- The additive prediction it relies on held for up to 5 groups (mAP within 0.2 points, latency within 6 µs) and
  broke at 19 groups, where boundary costs dominate.
- **PTQ plateaus at about −1.2 mAP**: the best mixed config (0.3810), NVIDIA ModelOpt entropy PTQ (0.3805) and the
  FP16 head (0.3807) land in the same place. The < 1 point target needs quantization-aware training or a much larger
  FP16 share.
- Letting TensorRT pick precisions itself (0.3790 at 456 µs) stays on the Pareto front at low latency.

## 6. The C++ pipeline

The runtime (`cpp/`) uses the TensorRT C++ API, stb_image for JPEG, and two small CUDA kernels.

**Fused preprocessing.** One kernel does the bilinear letterbox, padding, /255 and HWC→CHW, reading the raw uint8
image (¼ of the bytes of a float tensor) and writing straight into the engine input.

![preprocessing](results/cpp/preprocess.png)

OpenCV (1 thread) 557 µs vs. **63 µs** for upload + kernel (8.8×); the kernel itself is 9.7 µs and the upload is 86%
of the GPU path ([`results/cpp/preprocess.csv`](results/cpp/preprocess.csv) @ 63a32cb).

**Where the time goes end to end.**

![end-to-end breakdown](results/e2e/e2e_fp16.png)

With the network at 453 µs, post-processing was the next largest cost: the head outputs 8400 boxes × 80 class
scores (2.8 MB), downloaded (113 µs) and scanned on the CPU (297 µs) even when only ~5 boxes survive.

**Post-processing placement.** NMS is branchy, sequential work that belongs on a CPU (on an edge SoC, the Arm
cores next to the accelerator). What does not belong there is scanning 672k scores. A GPU kernel keeps only
scores above the threshold, so the download drops from 2.8 MB to ~32 KB; the CPU runs NMS on the candidates.
Detections are identical to the CPU path (same mAP, sorted by score, class, anchor).

![pipeline throughput](results/pipeline/pipeline_post.png)

| Raw frames, conf 0.25 | Serial: fps (latency) | Overlapped: fps (latency) |
|---|---|---|
| FP16, CPU scan | 1102 (908 µs) | 1673 (1194 µs) |
| FP16, GPU filter | 1804 (554 µs) | 1993 (1002 µs) |
| INT8, GPU filter | 2077 (482 µs) | 2347 (851 µs) |

Overlapping CPU and GPU work across frames helps a lot when the CPU work is large (+52%), but after the GPU filter
it adds only ~10% throughput while nearly doubling latency. For one real-time camera, serial + GPU filter is the
better operating point; for many streams, batching frames is the bigger lever (section 2).

With JPEG decoding in the loop, decode (~2 ms on one core) dominates everything (338–468 fps); a camera delivers
raw frames, so the tables use those.

## Reproduce

```bash
conda env create -f env/environment.yml && conda activate edge-yolo
export CUDA_VISIBLE_DEVICES=0 EDGE_YOLO_DATA=/path/to/data EDGE_YOLO_ENGINES=/path/to/engines

python scripts/export_onnx.py                                   # ONNX (batch 1; --batch N for the sweep)
python scripts/build_engine.py --precision fp16                 # also fp32 / int8 --calib minmax|entropy
python scripts/eval_coco.py --backend trt --model $EDGE_YOLO_ENGINES/<engine> --precision fp16
python scripts/run_benchmark.py --backend trt --model $EDGE_YOLO_ENGINES/<engine>
scripts/sweep_batch.sh                                          # batch sweep

python scripts/profile_layers.py ...; python scripts/trace_kernels.py ...   # per-layer table, Nsight trace
python analysis/ceilings.py                                     # GPU microbenchmarks
python analysis/roofline.py --engine <engine>
python analysis/perf_model.py [--gpu "NVIDIA GeForce RTX 3090"]; python analysis/what_if.py

python scripts/sweep_sensitivity.py --mode one-fp16 --calib-cache <cache>   # Part C inputs
python analysis/select_mixed.py && python scripts/measure_mixed.py --calib-cache <cache> --config ...

cpp/fetch_deps.sh && cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build
scripts/eval_cpp.sh <engine> <out.csv> "<note>"                 # C++ mAP (EDGE_INFER_ARGS="--post gpu")
python scripts/bench_graph.py; python scripts/bench_preprocess.py
python scripts/bench_e2e.py; python scripts/bench_pipeline.py
```

Every benchmark refuses to run if another process is on the GPU and records clocks, temperature and power.
Large files (COCO, ONNX, engines, raw traces) stay outside the repo; `env/modelopt.yml` is a separate,
offline-only environment for the ModelOpt comparison.

## Limitations

- Clocks are not locked; results are medians with the GPU state recorded, and reference runs are repeated in the
  same session to track drift.
- The latency model under-predicts at batch ≥ 4 (19–37%), and it uses the RTX 4090's engine structure for the 3090.
- Mixed-precision groups are YOLO blocks, not single layers; INT8 uses TensorRT's implicit-quantization calibrators,
  which are deprecated in TensorRT 10 in favor of explicit Q/DQ (compared once with ModelOpt).
- JPEG decode uses stb_image, 1.4× slower than OpenCV's libjpeg-turbo; it matters only with JPEG input.

## Related work

- S. Williams, A. Waterman, D. Patterson, *Roofline: An Insightful Visual Performance Model for Multicore
  Architectures*, CACM 2009.
- H. Wu et al., *Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation*, 2020.
- K. Wang et al., *HAQ: Hardware-Aware Automated Quantization with Mixed Precision*, CVPR 2019.
- Z. Yao et al., *HAWQ-V3: Dyadic Neural Network Quantization*, ICML 2021 (ILP over per-layer precision).
- R. Hockney, *The communication challenge for MPP*, Parallel Computing 1994 (latency + work model form).
- A. Wang et al., *YOLOv10: Real-Time End-to-End Object Detection*, 2024 (NMS-free detection).

## License

AGPL-3.0, same as Ultralytics YOLO11. See [LICENSE](LICENSE).
