# YOLO11n end to end: 17.2× faster with no accuracy loss, 21.5× with INT8, and why INT8 needed batching

A C++/CUDA TensorRT pipeline for YOLO11n on an RTX 4090, built step by step from a naive PyTorch pipeline, with
every step measured end to end and checked on all 5000 COCO val2017 images:

- **Sped up YOLO11n end to end 17.2× over a naive PyTorch pipeline with no accuracy loss (273 → 4,690 FPS on an
  RTX 4090)** via a C++/CUDA TensorRT runtime (fused preprocessing kernel, CUDA graphs, on-GPU output filtering) and
  16-stream batching.
- **Reached 21.5× (5,875 FPS) with INT8 post-training quantization at −1.4 mAP**, choosing min-max over entropy
  calibration (−6.6 mAP); yet at batch 1, INT8 ran only 1.20× faster than FP16, 55% of the measured 2.17× math ratio.
- **Raised that to 71% (1.54×) by batching**: a per-layer roofline showed layers running 4–6× above their bound at
  batch 1, and Nsight Systems traces showed why: convolutions kept only about half of the 128 SMs busy; batching to 32
  filled 90%, at 3 ms latency per batch.

Every number links to a CSV in [`results/`](results/) and the commit that produced it; [`DEVLOG.md`](DEVLOG.md) has
the full log.

![end-to-end ladder](results/e2e/ladder.png)

| # | Step | Per frame | Frames/s | Frame latency | vs. naive | mAP50-95 |
|---|---|---|---|---|---|---|
| 0 | Naive: Python + PyTorch FP32 (OpenCV letterbox, torch NMS) | 3,663 µs | 273 | 3.7 ms | 1.0× | 0.3930 |
| 1 | TensorRT FP16 engine, same Python pipeline | 2,179 µs | 459 | 2.2 ms | 1.7× | 0.3930 |
| 2 | C++ runtime: fused CUDA letterbox, CUDA graph, CPU NMS | 908 µs | 1,101 | 0.9 ms | 4.0× | 0.3931 |
| 3 | + threshold on the GPU, download only candidates | 562 µs | 1,778 | 0.6 ms | 6.5× | 0.3931 |
| 4 | + batch 16 camera streams per run | 283 µs | 3,539 | 4.5 ms | 13.0× | 0.3932 |
| 5 | + overlap CPU and GPU across batches | 213 µs | 4,690 | 6.8 ms | **17.2×** | 0.3932 |
| 6 | INT8 network (post-training quantization, minmax) | 170 µs | 5,875 | 5.4 ms | **21.5×** | 0.3789 |

Raw frames as a camera delivers them (no JPEG decode); letterbox, network and decode + NMS at conf 0.25; RTX 4090,
TensorRT 10.16, clocks not lockable (state recorded per run). Rows 0–1: sums of per-stage means; rows 2–6: wall-clock
over 1024 frames. Frame latency is the batch's latency. mAP on all 5000 val2017 images (conf 0.001).
Source: [`results/e2e/ladder.csv`](results/e2e/ladder.csv).

## What each step removed

- **TensorRT FP16** (1): fused, tuned kernels instead of PyTorch eager. Network 2087 → 648 µs inside the same Python
  pipeline ([`e2e/stages.csv`](results/e2e/stages.csv)).
- **C++ runtime** (2): one CUDA kernel does letterbox, padding, /255 and HWC→CHW on the raw uint8 frame
  (63 µs with upload vs. 557 µs in OpenCV, [`cpp/preprocess.csv`](results/cpp/preprocess.csv)); the network is
  replayed from a CUDA graph, which removes the CPU launch of each of its ~170 kernels (−23% network latency,
  [`graph/bench.csv`](results/graph/bench.csv)).
- **On-GPU output filtering** (3): the head outputs 8400 boxes × 80 scores (2.8 MB) per frame, yet ~5 boxes survive.
  A GPU kernel keeps scores above the threshold, so the download drops to ~32 KB; NMS stays on the CPU, as on an edge
  SoC's Arm cores. Same detections.
- **Batching streams** (4): 16 camera frames per network run fill the GPU (next section).
- **Overlap** (5): the CPU post-processes batch *i* and prepares *i+1* while the GPU runs; more throughput, more latency.
- **INT8** (6): 1.4 mAP points for the last 25% (next section). Without accuracy loss the pipeline reaches 4,690
  frames/s (17.2×).

## INT8 post-training quantization: the calibrator decides the cost

The INT8 engine is calibrated on 512 train2017 images (TensorRT implicit quantization, per-layer precision chosen by
TensorRT). The calibrator matters more than anything else here: entropy (KL) calibration loses 6.55 mAP points,
min-max 1.40 ([`coco_eval.csv`](results/coco_eval.csv)).

INT8 tensor cores do about twice the math of FP16 (measured INT8 / FP16 GEMM ratio: 2.17×,
[`ceilings.csv`](results/ceilings.csv)). Yet at batch 1 the INT8 network is only **1.20×** faster than FP16:
**55%** of that ratio.

A per-layer roofline (batch 1, TensorRT profiler times summed over layers; bound per layer = max(FLOPs / peak,
DRAM bytes / bandwidth)) shows the layers run far above their bounds, so lowering the bounds barely moves them:

| | Measured | Roofline bound | Math only |
|---|---|---|---|
| FP16 | 771 µs | 181 µs | 23 µs |
| INT8 | 661 µs | 108 µs | 11 µs |

Source: [`roofline/summary.csv`](results/roofline/summary.csv),
[INT8 roofline plot](results/roofline/yolo11n_640_int8_minmax_rtx4090_roofline.png).

## Batching: from 55% to 71% of the INT8 math ratio

Nsight Systems kernel traces (thread blocks per kernel, no hardware counters) show why: YOLO11n's convolutions are too
small to fill the 4090's 128 SMs, and the GPU idles between kernels. Faster math does not help kernels that leave half
the GPU empty. Batching fills it:

![SM fill vs. batch](results/nsys/sm_fill.png)

| Batch | SMs with work during convs (FP16 / INT8) | GPU busy | INT8 / FP16 (network) | Share of 2.17× | Batch latency, INT8 |
|---|---|---|---|---|---|
| 1 | 48% / 54% | 80% | 1.20× | 55% | 0.46 ms |
| 4 | 73% / 78% | 85–87% | 1.24× | 57% | 0.67 ms |
| 16 | 86% / 85% | 93–95% | 1.42× | 66% | 1.56 ms |
| 32 | 92% / 90% | 97% | **1.54×** | **71%** | 3.04 ms |

Sources: [`nsys/sm_fill.csv`](results/nsys/sm_fill.csv), [`batch/bench.csv`](results/batch/bench.csv).
The price is latency: a frame waits for its batch. End to end the INT8 gain is smaller (1.18× → 1.28×, batch 1 → 32)
because pre- and post-processing do not get faster with INT8; beyond batch 16 the per-frame upload and post-processing,
not the network, bound the pipeline (batch 32 is slower than 16 end to end).

## Further reading

**Mixed precision.** Keeping some blocks in FP16, chosen by an ILP (`scipy.optimize.milp`) over measured per-block
accuracy recovery and latency cost, gets to −1.20 points (0.3810; 0.3800 through the C++ runtime) at the lowest
latency of the methods compared, but that is only 0.2 points better than TensorRT's own INT8 choice. Post-training
quantization of this model plateaus at about −1.2 (NVIDIA ModelOpt explicit Q/DQ: 0.3805); the only measured
configuration under 1 point kept 19 of the 20 candidate blocks in FP16 and was slower than FP16
([`mixed/pareto.png`](results/mixed/pareto.png)). Below 1 point needs quantization-aware training.

**A latency model that predicted another GPU.** An analytical model, `t = α·kernels + max(FLOPs / peak, bytes / bandwidth) / SM fill` per layer with every hardware
parameter from a microbenchmark, is within 12–13% of the 4090 at batch 1, and predicted an RTX 3090 within 5–15%
before it was measured (prediction committed first, c821f26). What-if studies with it: halving the per-kernel cost
saves ~40% at batch 1, doubling INT8 throughput ≤4% ([`perf_model/`](results/perf_model/),
[`what_if_vs_measured.png`](results/perf_model/what_if_vs_measured.png)).

## Reproduce

```bash
conda env create -f env/environment.yml && conda activate edge-yolo
export CUDA_VISIBLE_DEVICES=0 EDGE_YOLO_DATA=/path/to/data EDGE_YOLO_ENGINES=/path/to/engines
python scripts/export_onnx.py [--batch 16] && python scripts/build_engine.py --precision fp16   # int8 --calib minmax
cpp/fetch_deps.sh && cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build
EDGE_INFER_ARGS="--post gpu" scripts/eval_cpp.sh <engine> <out.csv> "<note>"   # mAP through the C++ runtime
python scripts/bench_e2e.py --naive && python scripts/bench_pipeline.py --batches 1 4 16 32
python analysis/plot_e2e_ladder.py && python analysis/plot_sm_fill.py
```

Every benchmark refuses to run if another process is on the GPU and records clocks, temperature and power. Other
tools ([`scripts/`](scripts/), [`analysis/`](analysis/)) have docstrings.

## Limitations

- One GPU family for the main results (RTX 4090); clocks cannot be locked without root.
- "Camera streams" are COCO images replayed from memory; a frame's wait for its batch to fill is not modeled.
- INT8 uses TensorRT's implicit-quantization calibrators (deprecated in TensorRT 10; compared once with ModelOpt Q/DQ).

## Related work

Roofline (Williams et al., CACM 2009) · Integer quantization for inference (Wu et al., 2020) · HAQ (Wang et al.,
CVPR 2019) · HAWQ-V3 (Yao et al., ICML 2021) · YOLOv10, NMS-free detection (Wang et al., 2024).

## License

AGPL-3.0, same as Ultralytics YOLO11. See [LICENSE](LICENSE).
