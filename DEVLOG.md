# DEVLOG

## 2026-12-11 — Write-up: final framing, repo public
- Done: README reordered into three progressive points: (1) C++/CUDA runtime + 16-stream batching, 273 → 4,690 frames/s (17.2×) with no accuracy loss; (2) INT8 PTQ, min-max vs. entropy calibration, +25% (5,875 frames/s, 21.5×) at −1.4 mAP but only 1.20× over FP16 at batch 1 (55% of the 2.17× math ratio); (3) Nsight Systems SM fill, batching to 32 raises it to 71% (1.54×). ILP mixed precision and the latency model moved to "Further reading". Repo renamed and made public.
- Numbers: none new; all from results/e2e/ladder.csv (a97a44c), results/nsys/sm_fill.csv, results/batch/bench.csv, results/coco_eval.csv, results/mixed/pareto.csv.
- Problems / surprises: ILP mixed precision is only +0.2 mAP over TensorRT's own INT8 choice (0.3810 vs. 0.3790), and the same mixed engine scores 0.3810 in Python but 0.3800 through the C++ runtime (letterbox / NMS differences), so it is not a headline result. PTQ plateaus at about −1.2 (ModelOpt Q/DQ 0.3805); under 1 point would need QAT.
- Next: portfolio page (ladder figure as teaser, SM fill figure for point 3).

## 2026-12-11 — Batched multi-stream C++ pipeline; end-to-end ladder
- Done: `edge_infer` runs batch-B engines (B images per inference, per-image post-processing) for mAP; `bench_pipeline` treats a batch-B engine as B camera streams per run (per-slot upload + letterbox, one network run, per-frame GPU filter and CPU NMS, serial or overlapped across batches). `analysis/plot_e2e_ladder.py`: end-to-end ladder from the naive PyTorch pipeline (results/e2e/ladder.csv, ladder.md, ladder.png, figure commit a97a44c).
- Numbers (RTX 4090, raw frames, conf 0.25, 1024 frames after warmup; results/pipeline/pipeline_batch.csv @ 8500340):
  - mAP is unchanged by batching (results/cpp/eval.csv @ f582aef / 8500340): FP16 0.3931 (b1) / 0.3933 / 0.3932 / 0.3932 (b4/16/32); INT8 0.3790 / 0.3788 / 0.3789 / 0.3792.
  - GPU filter, overlapped: FP16 1997 / 3861 / 4691 / 4404 fps, INT8 2364 / 4562 / 5876 / 5649 fps at batch 1/4/16/32; batch latency INT8 b16 5.4 ms, b32 11.1 ms.
  - Ladder (per frame, no JPEG decode): naive Python + PyTorch FP32 3663 µs (273 fps) → TensorRT FP16 in Python 2179 → C++ 908 → + GPU filter 562 → + 16 streams 283 → + overlap 213 µs (4690 fps, 17.2x, mAP 0.3932) → INT8 170 µs (5875 fps, 21.5x, mAP 0.3789, frame latency 5.4 ms).
  - End-to-end INT8/FP16 (GPU filter, overlapped): 1.18x (b1) → 1.25x (b16) → 1.28x (b32), below the network-only 1.54x at b32: the rest of the pipeline does not speed up with INT8.
- Problems / surprises:
  - Batch 32 is slower than 16 end to end (both precisions). Candidate, not measured: the per-frame raw upload (~0.9 MB, ~52 µs at batch 1, results/e2e/stages.csv) and per-frame post-processing now bound the pipeline, not the network.
- Next: README around the two stories (end-to-end speedup with batching; INT8 vs. theory via SM fill), CV bullets with these numbers.

## 2026-12-11 — Naive end-to-end baseline; SM fill vs. batch (Nsight Systems)
- Done: `bench_e2e.py --naive`: the same Python pipeline with PyTorch FP32 eager (TF32 off) instead of TensorRT, as the end-to-end starting point. `trace_kernels.py` on FP16 / INT8 minmax engines at batch 1/4/16/32; `analysis/plot_sm_fill.py`: per batch, the time-weighted share of SMs with a thread block during conv kernels (one resident block per SM assumed) and GPU busy %, next to the INT8/FP16 speedup.
- Numbers (RTX 4090):
  - Naive baseline, per frame, 500 images (results/e2e/stages.csv, commit f751cf0): JPEG decode 1519, letterbox 796, upload 399, PyTorch FP32 network 2087, decode + NMS at conf 0.25 382 µs (mean). Without decode: 3663 µs per frame (sum of means, 273 frames/s by division). mAP of the PyTorch FP32 model: 0.3930 (results/coco_eval.csv @ 9a1e585).
  - SM fill (results/nsys/sm_fill.csv, sm_fill.png; traces results/nsys/*_kernels.csv @ f751cf0; figure 4687d88): FP16 / INT8 48% / 54% at batch 1 → 73 / 78% (b4) → 86 / 85% (b16) → 92 / 90% (b32); conv kernels with at least one full wave 14% / 8% → 67% / 70%; GPU busy 80% → 97%. INT8/FP16 speedup (results/batch/bench.csv, latency ratio) 1.20 → 1.24 → 1.42 → 1.54x = 55% → 57% → 66% → 71% of the measured INT8/FP16 GEMM ratio (2.17x, latest results/ceilings.csv run; 2.13x in the first run).
- Problems / surprises:
  - The batch-1 traces were re-run and overwrote results/nsys/yolo11n_640_{fp16,int8_minmax}_rtx4090_kernels.csv (same kernel count; perf-model outputs already committed used the earlier traces @ 37bbdc4).
- Next: batched C++ pipeline (N camera streams per batch) for the end-to-end table.

## 2026-12-11 — ILP mixed precision end to end; README condensed
- Done: ran the ILP-chosen mixed engine ({23 rest, 10, 9} in FP16, rest INT8) through the C++ runtime (mAP with the GPU filter, `bench_pipeline.py`). README: mAP column in the end-to-end table, mixed row added, whole README condensed to overview tables + findings + one short section per technique.
- Numbers (RTX 4090; commit b8af200): C++ mAP 0.3800 (results/cpp/eval.csv; the Python path measured 0.3810 for the same engine, results/mixed/eval.csv @ 407c742); raw frames, GPU filter, serial 2038 fps at 490.6 µs, overlapped 2290 fps at 872 µs latency (results/pipeline/pipeline_post.csv).
- Problems / surprises:
  - The mixed engine is +0.10 mAP over INT8 minmax with TensorRT's own precision choice (0.3790) at 1.9% lower fps: the ILP recovered 0.8 points relative to forced all-INT8 (0.3727), but TensorRT's default INT8 build is already close to that point.
  - C++ vs. Python mAP differs by 0.0010 for this engine (0.0000–0.0002 for FP16 / INT8 minmax): JPEG decoder difference (stb_image vs. libjpeg-turbo).
- Next: README review; repository visibility.

## 2026-12-11 — W4: README rewritten as the project write-up; summary table; privacy check
- Done: README rewritten (blog style: two overview tables of cumulative speedups, then one section per technique with its figure, numbers, sources and commits; reproduce, limitations, related work). `analysis/summary_table.py` builds the headline RTX 4090 table from named CSV rows (results/summary.csv, summary.md). Privacy scan of all tracked files, PNG metadata, commit messages and history: one machine name in a DEVLOG line (fixed in a60c688); it remains in local, unpushed history by decision (rewriting would invalidate every recorded commit hash). Interactive visualization skipped (stretch).
- Numbers: none new; all README numbers are links to existing results/ rows (paths and commits checked by script).
- Next: review README; decide when to make the repository public.

## 2026-12-11 — W3-6 (part 2): RTX 3090 predicted before measuring; what-if studies
- Done: measured RTX 3090 ceilings (`analysis/ceilings.py` on the 3090 node), then committed the model's 3090 prediction (results/perf_model/prediction_before_measuring_rtx3090.csv, commit c821f26) before any CUDA-graph YOLO run on that GPU. Model inputs: 3090 microbenchmarks + the RTX 4090 engine structure; no YOLO latency. (A W1 plain-launch 3090 number existed: 800.8 µs FP16 batch 1, results/benchmark.csv, 5b70fec.) Then built 3090 engines (FP16 / INT8 minmax with the same calibration cache, batch 1/4/16/32) and ran `bench_graph.py`. `analysis/what_if.py`: one hardware parameter at a time with M4.
- Numbers:
  - 3090 ceilings (results/ceilings.csv, 94e8506): DRAM read 887 GB/s, FP16 tensor (FP16 acc) 141 TFLOPS, INT8 273 TOPS, tiny real GEMM kernel 1.77 µs (4090: 1.58), empty kernel 0.96 µs (4090: 0.77). The 6 MiB L2 copy test measures launch latency (581 GB/s < DRAM), so the model floors L2 bandwidth at DRAM's.
  - 3090 measured, CUDA graph (results/graph/bench.csv, rows of 24f15ee): FP16 630.8 / 1358.8 / 4385.8 / 8409.1 µs, INT8 526.0 / 1039.4 / 3026.9 / 5601.3 µs at batch 1/4/16/32. CUDA graph saves 159–270 µs vs. plain launches.
  - Pre-registered M4 error (results/perf_model/predictions_rtx3090.csv, 456e2e8): FP16 −5.0% / −14.6% / −19.3% / −19.9%, INT8 −14.7% / −24.0% / −26.6% / −26.2%. Classic roofline M0: −68% / −77% at batch 1.
  - 3090-over-4090 slowdown, measured vs. predicted (ratios of the CSV values above): FP16 1.49 vs. 1.61 (b1), 1.87 vs. 1.83 (b32); INT8 1.52 vs. 1.49 (b1), 1.93 vs. 1.83 (b32). The cross-GPU ratio is predicted within 8% at batch 1 and 32 (b4/b16: up to 16%). Figure: results/perf_model/cross_gpu.png, cross_gpu.csv (commit b9f9de4): predicted vs. measured on both GPUs, and the what-if "RTX 3090" ratio vs. the measured one.
  - What-if, M4 on the 4090 (results/perf_model/what_if.csv, what_if.png, 24f15ee): half per-kernel cost (fusion) −37% FP16 / −42% INT8 at batch 1, −4% / −6% at batch 32; half bandwidth +15% / +12% at batch 1, +81% / +80% at batch 32; 2x INT8 math −2% (batch 1) / −4% (batch 32) for INT8; 2x all math ≤ −6%.
- Problems / surprises:
  - The model transfers to another GPU about as well as it fits the one it was built on (batch-1 error −5% / −15% on the 3090 vs. −12% / −13% on the 4090), with the 4090 engine structure as a stand-in for the 3090's own kernels.
  - Same systematic under-prediction at larger batch on both GPUs: the work term is too optimistic (conv tactics below GEMM peak, L2 behaviour); not separated yet.
  - What-if: for batch-1 edge inference the lever is fewer / cheaper kernels, not more TOPS; bandwidth only matters once the batch is large.
- Next: W3 is done; W4 (README, visualization, write-up).

## 2026-12-11 — GPU filter: threshold on the GPU, download only the candidates
- Done: `cpp/src/gpu_filter.cu`: after the network, one thread per score of the class-major head output keeps (anchor, class) pairs above the threshold in a compact list (atomic counter, double-buffered per frame slot); the host downloads the count plus up to 1024 candidates (32 KB) with every frame and the rest only if there are more. NMS stays on the CPU (`nms_candidates`); candidates are sorted by (score, class, anchor) on both paths, so CPU scan and GPU filter give identical detections. `edge_infer --post gpu`, `bench_pipeline --post cpu|gpu`, `eval_cpp.sh` takes `EDGE_INFER_ARGS`.
- Numbers (RTX 4090; commit 18e2186):
  - Full val2017 mAP with the GPU filter: FP16 0.3931, INT8 0.3790, identical to the CPU scan (results/cpp/eval.csv, variants *_postgpu).
  - Throughput at conf 0.25, batch 1, 500 images (results/pipeline/pipeline_post.csv, pipeline_post.png):
    | raw frames | serial fps (latency µs) | overlapped fps (latency µs) |
    |---|---|---|
    | FP16, CPU scan | 1102 (908) | 1673 (1194) |
    | FP16, GPU filter | **1804 (554)** | **1993** (1002) |
    | INT8, CPU scan | 1209 (827) | 1914 (1044) |
    | INT8, GPU filter | **2077 (482)** | **2347** (851) |
  - With JPEG decode in the loop: 338–345 fps (CPU scan, serial) → 467–468 fps (GPU filter, overlapped); decode bounds it.
- Problems / surprises:
  - Moving the data reduction to the producer side changes the trade-off: with the GPU filter, serial mode already gives 1.6x / 1.7x the CPU-scan serial fps at the lowest latency; overlap adds only +10% / +13% fps but doubles the per-frame latency. For a latency-bound camera, serial + GPU filter is the better operating point.
  - The overflow path (more than 1024 candidates) synchronizes the stream; it was not hit at conf 0.25 (overflow_frames = 0).
- Next: RTX 3090 measurement against the pre-registered prediction (c821f26); what-if studies.

## 2026-12-11 — Post-processing off the critical path: contiguous score scan + CPU/GPU overlap
- Done: `postprocess.cpp` scans the class-major head output one class row at a time (contiguous reads; the old anchor-major loop strided 33.6 KB per read). `cpp/tools/bench_pipeline` + `scripts/bench_pipeline.py`: frames/s of the C++ pipeline, serial vs. overlapped (double-buffered pinned input/output; the CPU post-processes frame i-1 and prepares frame i+1 while the GPU runs frame i), for raw frames (decoded before timing, like ISP frames) and with JPEG decode in the loop. Conf 0.25, batch 1, network in a CUDA graph.
- Numbers (RTX 4090; commit 19d17e3):
  - Full val2017 mAP unchanged with the new scan: FP16 0.3931, INT8 0.3790 (results/cpp/eval.csv).
  - Post-processing at conf 0.25: 297 → 205 µs mean; at conf 0.001: 635 → 567 µs (results/e2e/stages.csv, rows of 5554bd9 vs. 19d17e3). The remaining 205 µs is one core reading the 2.8 MB output (~14 GB/s).
  - Throughput (results/pipeline/pipeline.csv, pipeline.png; 500 images after 20 warmup):
    | | serial fps | overlapped fps | µs/frame overlapped | mean latency overlapped |
    |---|---|---|---|---|
    | FP16, raw frames | 1104 | **1673** (+52%) | 597.7 | 1194 µs (serial 906) |
    | INT8, raw frames | 1195 | **1923** (+61%) | 520.1 | 1039 µs (serial 837) |
    | FP16, JPEG in loop | 340 | 419 | 2384.7 | 4764 µs |
    | INT8, JPEG in loop | 349 | 418 | 2390.4 | 4775 µs |
- Problems / surprises:
  - With overlap the raw-frame pipeline is GPU-bound: 597.7 µs/frame ≈ upload 52 + letterbox 9 + network 454 + output download 113 µs (results/e2e/stages.csv). Post-processing is fully hidden, so the faster scan no longer changes throughput; the 113 µs download of the full 84 × 8400 head output is now the largest non-network cost.
  - Overlap trades latency for throughput (+29% / +24% per-frame latency with raw frames).
  - With JPEG decode the CPU decode (~2.1 ms) bounds both modes.
- Next: RTX 3090 prediction and what-if studies (W3-6). Option, not decided: reduce the head output on the GPU (per-anchor max score + threshold) to shrink the download, keeping NMS on the CPU.

## 2026-12-11 — W3-4 (part 2): end-to-end per-image breakdown, C++ vs. Python
- Done: `cpp/tools/bench_e2e` times each stage of the C++ pipeline back to back per image (stb decode → uint8 upload → fused letterbox → network from a CUDA graph → raw output download → CPU decode + NMS at conf 0.001 and 0.25); `scripts/bench_e2e.py` times the same stages of the Python eval path (cv2.imread → OpenCV letterbox, 1 thread → float upload → network with plain launches → torch/torchvision decode + NMS on the GPU) and records the GPU state.
- Numbers (RTX 4090, batch 1, 500 val2017 images after 20 warmup; mean µs per image; results/e2e/stages.csv, e2e_fp16.png, e2e_int8_minmax.png; commit 5554bd9):
  | Stage | C++ FP16 | Python FP16 | C++ INT8 | Python INT8 |
  |---|---|---|---|---|
  | JPEG decode (CPU) | 2074 | 1474 | 2074 | 1475 |
  | preprocess | 9 | 750 | 10 | 751 |
  | upload | 52 | 400 | 53 | 409 |
  | network | 453 | 648 | 371 | 551 |
  | output download | 113 | (in post) | 114 | (in post) |
  | decode + NMS, conf 0.25 | 297 | 381 | 308 | 380 |
  | **total without JPEG decode** | **925** | **2179** | **855** | **2090** |
  | total with decode | 2999 | 3653 | 2930 | 3565 |
  - Without JPEG decode (a camera gets raw frames from the ISP), the C++ pipeline is 2.36x (FP16) / 2.44x (INT8) faster than the Python path. With decode only 1.22x: stb_image decodes 1.4x slower than OpenCV's libjpeg-turbo and decode is 69% of the C++ total.
  - NMS: conf 0.001 (eval) 635 / 703 µs mean, ~170 detections per image; conf 0.25 (deployment) 297 / 308 µs, 5.4 detections. At 0.25 the time is the CPU scan over 8400 × 80 scores, not NMS itself; with the 113 µs output download, post-processing is 44% of the C++ time without decode — on the critical path.
- Problems / surprises:
  - Network time inside the pipeline (453 µs FP16) is higher than graph-only back to back (423.9 µs, results/graph/bench.csv): the GPU idles ~2 ms per image during decode; clock ramp-up is a candidate, not measured.
- Next: per the scope, take post-processing off the critical path by overlapping it with the next frame's inference (and a cheaper score scan); then the RTX 3090 prediction and what-if studies.

## 2026-12-11 — W3-4 (part 1): CUDA graph in the C++ runtime; the model's prediction checked
- Done: `cpp/tools/bench_infer` times network-only latency (input already on the GPU, same scope as run_benchmark) with plain `enqueueV3` launches and with the enqueue captured once into a CUDA graph (176 graph nodes at FP16 batch 1 = the 176 kernels in the nsys trace). `scripts/bench_graph.py` records the GPU state. `perf_model.py` now compares with the CUDA-graph measurement, which matches its assumption (per-kernel floor measured inside a graph); the error vs. plain launches stays as a column.
- Numbers (RTX 4090; results/graph/bench.csv, commit 16ffca6; 200 warmup / 1000 iters per mode, clocks not locked):
  | | FP16 stream | FP16 graph | INT8 stream | INT8 graph |
  |---|---|---|---|---|
  | batch 1 | 547.1 | **423.9** | 458.8 | **346.1** |
  | batch 4 | 844.8 | 711.7 | 670.7 | 546.8 |
  | batch 16 | 2228.1 | 2087.7 | 1556.8 | 1423.1 |
  | batch 32 | 4661.3 | 4508.7 | 3046.4 | 2900.0 |
  - CUDA graph saves 113–153 µs at every batch size (−23% / −25% at batch 1): a fixed per-inference launch cost, ~0.7–0.9 µs per kernel × 176 kernels.
  - Plain-stream C++ latency matches the Python run_benchmark (FP16 batch 1: 547.1 vs. 548.8 µs, results/batch/bench.csv).
  - Model M4 vs. graph measurement (results/perf_model/predictions.csv, commit a0130d6): batch 1 −12.0% FP16 / −13.0% INT8 (was −32% / −34% vs. plain launches); batch 4–32 −19% to −37%.
- Problems / surprises:
  - The launch gaps explain most of the batch-1 error; the remaining under-prediction grows with batch, where the work term dominates: candidates are conv tactics below GEMM peak on these shapes, and the L2 rule (not measured yet).
- Next: W3-4 part 2: end-to-end pre / infer / post breakdown in the C++ runtime, NMS time at conf 0.001 and 0.25; then the RTX 3090 prediction.

## 2026-12-11 — W3-6 (part 1): analytical latency model, built term by term
- Done: `analysis/perf_model.py`: per fused layer, analytical FLOPs / activation bytes / weight bytes (roofline.py), kernels per layer and thread blocks from the nsys trace (batch-1 engine structure; batch B scales FLOPs, activations and blocks by B). Models add one term each: M0 roofline (DRAM), M1 + L2 when the layer's working set fits, M2 + wave quantization (SM fill), M3 + empty-kernel launch floor, M4 Hockney form (alpha per kernel + work). `analysis/ceilings.py` now also measures the latency floor of a tiny real kernel (64^3 FP16 GEMM chained in a CUDA graph). All hardware parameters from microbenchmarks; nothing fitted to YOLO latency.
- Numbers (RTX 4090; results/perf_model/predictions.csv, perf_model.png, commit ce261b7; ceilings results/ceilings.csv run 228d782; measured latency results/batch/bench.csv, e5646e8):
  - New ceilings: empty kernel 0.77 µs, tiny real GEMM 1.58 µs per kernel (tiny cuDNN conv 6.30 µs per op, several kernels per op, not used).
  - M4 error: FP16 −32% (b1), −37% (b4), −27% (b16), −21% (b32); INT8 −34%, −41%, −42%, −26%. Classic roofline M0: −67% / −76% at batch 1.
  - Batch 1: the per-kernel latency term is the largest single correction (FP16 M2 → M4: −83% → −32%).
- Problems / surprises:
  - Every model with the L2 rule under-predicts by 21–42%. Candidates, not measured yet: (1) the measurement is not in CUDA-graph mode, the model's alpha is — nsys showed 117 µs of inter-kernel gaps at FP16 batch 1 (results/nsys/summary.csv); (2) real conv tactics reach well below GEMM peak on small shapes; (3) L2 bandwidth for small kernels is latency-, not bandwidth-limited.
  - M0 (DRAM only) is closest at batch 16/32 (+9..+27%) by accident: it over-charges memory and misses the fixed costs.
- Next: test candidate (1) with CUDA-graph latency in the C++ runtime (W3-4) — a prediction the model makes before the measurement; then the RTX 3090 prediction.

## 2026-12-11 — W3-5: batch sweep, FP16 vs. INT8 (network only)
- Done: `export_onnx.py --batch`, `run_benchmark.py` takes the batch from the engine (throughput in images/s), `build_engine.py` reuses the batch-1 minmax calibration cache for batch > 1 (scales are per tensor name; INT8 conv kernels 79–82 of 88 at batch 4–32 vs. 80 at batch 1). `scripts/sweep_batch.sh` (batch 1/4/16/32 × FP16/INT8 minmax), `analysis/plot_batch.py`.
- Numbers (RTX 4090; results/batch/bench.csv, batch.csv, batch.png; commit e5646e8; 200 warmup / 1000 iters, clocks not locked):
  | batch | FP16 img/s | INT8 img/s | INT8 / FP16 | FP16 µs/img | INT8 µs/img |
  |---|---|---|---|---|---|
  | 1 | 1854 | 2193 | 1.18x | 548.8 | 458.7 |
  | 4 | 4844 | 6029 | 1.24x | 208.4 | 167.6 |
  | 16 | 7240 | 10287 | 1.42x | 138.6 | 97.3 |
  | 32 | 6857 | 10527 | 1.54x | 145.9 | 94.9 |
  - Measured GEMM ceiling ratio INT8 / FP16 (FP16 accumulate) is 2.13x (results/ceilings.csv, 140a2f6): batch 32 reaches 72% of it.
- Problems / surprises:
  - The INT8 gain grows with batch, as expected when SMs fill up and fixed per-kernel costs are shared by more images; batch 1 is far from the math-bound regime.
  - FP16 throughput drops from batch 16 to 32 (7240 → 6857 img/s) while INT8 still rises a little: not explained yet (candidate: activation working set exceeding L2 at FP16 — to check with the performance model, not a measured cause).
  - run_benchmark had the same relative `--csv` path crash as eval_coco (fixed, eacd86f).
- Next: W3-6 performance model (per-kernel time = max(math, memory) with wave quantization + fixed overhead), validated on these batch points and on the RTX 3090.

## 2026-12-11 — W3-2: fused CUDA preprocessing kernel
- Done: `cpp/src/preprocess.cu`: one thread per output pixel does bilinear resize (same rules as the CPU reference), pad 114, /255 and HWC→CHW, writing straight into the engine's input buffer; input is the raw uint8 RGB image (1/4 of the bytes of a float tensor). `edge_infer --preprocess gpu` is now the default. `cpp/tools/bench_preprocess` + `scripts/bench_preprocess.py` time it against the CPU paths (decode excluded) and compare outputs.
- Numbers (RTX 4090; 500 val2017 images after 20 warmup; results/cpp/preprocess.csv, preprocess.png, commit 63a32cb):
  | Method | median µs | p90 µs |
  |---|---|---|
  | Python OpenCV letterbox (1 thread; the eval_coco path) | 556.8 | 813.5 |
  | C++ CPU reference (1 thread, naive loop, for correctness only) | 3214.3 | 3501.5 |
  | GPU H2D upload, uint8 RGB from pinned memory | 54.6 | 61.9 |
  | GPU fused kernel | 9.7 | 12.5 |
  | GPU H2D + kernel | 63.2 | 73.5 |
  - GPU vs. OpenCV CPU: 8.8x including the upload, 58x kernel only. The upload is 86% of the GPU path.
  - Full val2017 with GPU preprocessing (results/cpp/eval.csv, commit 14be384): FP16 0.3931 (Python 0.3930), INT8 minmax 0.3790 (Python 0.3790).
- Problems / surprises:
  - GPU output differs from the CPU reference by at most 1/255 in 54 of 500 images (rounding at .5: float + FMA on the GPU vs. double on the CPU). No effect on mAP.
  - The fair CPU baseline is OpenCV (SIMD, fixed-point), not our C++ reference, which is a straightforward per-pixel loop kept only as the correctness oracle.
- Next: W3-5 batch sweep (FP16 vs. INT8 speedup vs. batch), then the performance model.

## 2026-12-11 — W3-1: C++ TensorRT runtime, mAP identical to the Python path
- Done: `cpp/` (CMake + Ninja): `TrtEngine` (deserialize, static I/O buffers, `enqueueV3`), stb_image JPEG decode, CPU reference letterbox (float bilinear, half-pixel centers), CPU decode + class-aware greedy NMS (same rules as `common.postprocess`), CLI `edge_infer` (image list → detections CSV, `--dump-inputs` for debugging). `scripts/eval_cpp.sh` runs it and scores with `eval_coco.py --backend dets-csv` (same pycocotools script as every variant).
- Toolchain: TensorRT C++ headers from the NVIDIA/TensorRT OSS repo at tag v10.16 (`cpp/fetch_deps.sh`; the pip wheel ships only .so files), linked against the wheel's libnvinfer 10.16.1. Header patch 10.16.0 vs. library 10.16.1, same minor (ABI-compatible).
- Numbers (RTX 4090, full val2017; results/cpp/eval.csv, commit 0af0513), C++ vs. Python (results/coco_eval.csv, 2663296):
  - FP16: 0.3930 vs. 0.3930 (mAP50 0.5511 vs. 0.5512). INT8 minmax: 0.3792 vs. 0.3790.
- Problems / surprises:
  - First binary (built on the main node) failed on Rocky 9 with `GLIBC_2.38 not found`: the conda sysroot had drifted to 2.39 although the env comment said 2.28. Pinned `sysroot_linux-64=2.28` in env/environment.yml; binaries now need at most GLIBC_2.27.
  - Preprocessed inputs differ from Python by at most 3/255 (mean ~0.01/255) even for images without resize: stb_image's JPEG decoder vs. libjpeg-turbo (OpenCV and PIL agree with each other exactly). Effect on full-val mAP ≤ 0.0002.
- Next: W3-2 fused CUDA preprocessing kernel (validated against this CPU reference), then batch sweep and the performance model.

## 2026-12-11 — Part C: method comparison (B sensitivity / C cost / D ILP), every choice measured
- Done: `analysis/select_mixed.py` picks the FP16 groups (rest INT8) for drop budgets 1.75 / 1.5 / 1.25 / 1.0 points vs. FP16, from the full-val leave-one-FP16 recovery and latency cost: B = largest recovery first, C = cheapest first, D = ILP (`scipy.optimize.milp`, min added latency s.t. recovery ≥ need). All 9 distinct configs built and measured (`measure_mixed.py`: full val2017 + run_benchmark). `analysis/plot_pareto.py`: mAP vs. latency relative to the all-INT8 engine of the same benchmark session, predicted (additive) vs. measured. scipy 1.17.1 added to the env.
- Numbers (RTX 4090; results/mixed/selection.csv, pareto.csv, pareto.png, eval.csv, bench.csv; commit 8067b4f, earlier configs 407c742; FP16 0.3930):
  - Additive prediction holds for ≤ 5 groups: mAP error −0.20..+0.02 points, latency error −5.5..+2.2 µs (8 configs).
  - D (ILP) is never worse than B or C at the same budget: 1.25 → {23 rest, 10, 9} 0.3810 at +10.2 µs (B: 0.3799 at +19.9, misses the budget; C: 0.3813 at +14.0).
  - Budget 1.0 (< 1 point) is missed by every PTQ selection that keeps INT8 worthwhile: ILP {23 rest, 10, 4, 9, 16} 0.3823 (−1.07) at +30.4 µs; B 0.3817 at +35.5 µs. C keeps 19 groups FP16: 0.3918 but +91.8 µs, slower than plain FP16 (+80 µs).
  - {10, 9} in FP16 is faster than all-INT8 (−2.4 µs) and +0.38 points: model.10 (attention) pays more in reformats than INT8 saves.
- Problems / surprises:
  - Additivity breaks only at the large end (19 groups: predicted +185 µs / 0.3836, measured +92 µs / 0.3918) — consistent with the earlier sweeps: boundary cost depends on how many FP16↔INT8 boundaries exist, not on a per-group sum.
  - TensorRT's own precision choice (implicit minmax) stays on the Pareto front at low latency (0.3790, −9 µs vs. all-INT8).
- Next: W3 — C++ runtime, fused preprocessing, CUDA Graph, Nsight Systems, perf-model validation.

## 2026-12-11 — Time-boxed check: ModelOpt INT8 PTQ (explicit Q/DQ)
- Done: separate env `edge-yolo-modelopt` (env/modelopt.yml; nvidia-modelopt 0.49.0, CPU torch) because ModelOpt pins onnx 1.21 and pulls onnxruntime-gpu + cupy-cuda13x, which conflict with the main env. `dump_calib.py` (same 512 train2017 images and letterbox as the TensorRT calibrators) → `quantize_modelopt.py` (Q/DQ ONNX, CPU calibration, 4 cores, ~40 s) → `build_engine.py --calib qdq` (explicit quantization) in the main env. ModelOpt 0.49 INT8 offers only `max` and `entropy` calibration (no percentile).
- Numbers (RTX 4090, full val2017, same benchmark session; results/modelopt/eval.csv, bench.csv; commit d861a5c):
  | Variant | mAP50-95 | median µs |
  |---|---|---|
  | FP16 | 0.3930 (results/coco_eval.csv, 2663296) | 549.9 |
  | TensorRT minmax, TensorRT picks precision | 0.3790 (results/coco_eval.csv, 2663296) | 460.7 |
  | all-INT8 forced (minmax) | 0.3727 | 469.0 / 471.0 (start / end) |
  | ModelOpt max | 0.3720 | 472.1 |
  | ModelOpt entropy | **0.3805** | 479.1 |
- Problems / surprises:
  - ModelOpt entropy (−1.25 points vs. FP16) lands at about the same point as the best measured mixed config {23 rest, 10, 9} (0.3810, results/mixed, commit 407c742). ModelOpt max ≈ our forced all-INT8. PTQ with either tool stops at about −1.2 points; the < 1 point target needs QAT or a larger FP16 share.
  - TensorRT's own choice (implicit minmax, no constraints) is the fastest INT8 engine (460.7 µs) at 0.3790: it leaves some layers in FP16 where INT8 does not pay. Forcing every conv/matmul to INT8 is slower and less accurate.
  - First ModelOpt env attempt pulled the CUDA 13 torch stack into $HOME; pinned CPU torch instead.
- Next: wrap up Part C (methods A–D on one Pareto plot from measured configs, boundary-aware ILP, verify 1–2 predicted points), then W3.

## 2026-12-11 — Full-val re-eval of the leave-one-FP16 sweep; first measured mixed configs
- Done: `scripts/eval_full.sh` re-evaluated the 20 leave-one-FP16 engines + all-INT8 and FP16 references on all 5000 val2017 images; `plot_sensitivity.py` now plots full-val recovery when `eval_full.csv` exists. `scripts/measure_mixed.py` builds configs with chosen groups FP16 (all else INT8), full mAP + run_benchmark, all-INT8 latency re-measured at start/end. Measured four greedy-order prefixes on an idle RTX 4090.
- Numbers (RTX 4090; full val2017):
  - References (results/sensitivity_loo/eval_full.csv, commits 99d179d / 407c742): all-INT8 0.3727, FP16 0.3930 → −2.03 points.
  - Full-val recovery per group (results/sensitivity_loo/sensitivity.csv, commit 407c742): model.23 rest +0.48, model.10 +0.23, model.4 +0.15, model.9 +0.13, model.23 box +0.11; the other 15 groups −0.07..+0.08 (subset had −0.36..+0.23). Sum of singles +1.11.
  - Mixed configs (results/mixed/eval.csv, bench.csv, configs.csv, commit 407c742; all-INT8 ref 468.0 / 467.9 µs at start / end), measured vs. sum of single-group values:
    | FP16 groups | mAP | Δ mAP meas / pred | Δ latency µs meas / pred |
    |---|---|---|---|
    | 23 rest | 0.3775 | +0.48 / +0.48 | +6.2 / +6.5 |
    | + 10 | 0.3792 | +0.65 / +0.71 | +10.3 / +8.0 |
    | + 9 | 0.3810 | +0.83 / +0.84 | +10.3 / +10.5 |
    | + 4 | 0.3807 | +0.80 / +0.99 | +19.2 / +21.1 |
- Problems / surprises:
  - Subset recovery was mostly noise: model.10 drops from +0.71 (subset) to +0.23; the large negative "recoveries" vanish.
  - For these few groups (mostly non-adjacent, from the all-INT8 end) recovery and latency are close to additive, except model.4 (predicted +0.15, measured −0.03).
  - Best so far {23 rest, 10, 9}: −1.20 points vs. FP16 at +10.3 µs over all-INT8 — the < 1 point target is not met. Remaining positive singles add only ~0.3 and are expensive (box +19.9 µs, cls +22.0 µs).
- Next: decide between more groups (23 box, 13, 16) vs. better INT8 for the costly layers (calibration method / more calibration images / per-group percentile) before the ILP comparison.

## 2026-12-10 — Reading the two sweeps; plan while the GPUs are busy
- Done: no new runs. Combined the two per-group sweeps (results/sensitivity/sensitivity.csv, commit f7eded6; results/sensitivity_loo/sensitivity.csv, commit ac72092) with a simple model per group: one-INT8 Δ ≈ e − g, one-FP16 Δ ≈ e + g (e = boundary cost of an island, g = the group's own INT8 gain).
- Numbers (derived by arithmetic from the CSVs above, not a new measurement):
  - Boundary cost of one island e = (Δ1 + Δ2)/2: 6.8 to 17.0 µs per group (head box / cls highest, 17.0).
  - Per-group INT8 gain g = (Δ2 − Δ1)/2: −6.3 to +5.3 µs, sum −7.9 µs, vs. −79 µs measured for all-INT8.
- Problems / surprises:
  - The all-INT8 gain cannot be split into per-group gains: it only appears when the whole graph is INT8 (SiLU fusion, fewer reformats, different tactics). Latency cost of a mixed-precision config is a graph-level property (number and place of FP16/INT8 boundaries), not a sum over groups.
  - Batch-1 INT8 gives 1.17x over FP16 (0.547 → 0.456 ms, results/benchmark.csv, commit 2663296) vs. ~2x math throughput. Measured causes so far: SM under-fill (< 1 wave in most convs), ~20% GPU idle between kernels, reformats (~1/4 of layer time).
  - All three 4090/3090 nodes busy (no idle GPU), so nothing was run.
- Next (when a 4090 is idle):
  - A: re-evaluate the 20 leave-one-FP16 engines on full val2017 (5000) — subset recovery noise is the same size as the signal.
  - Build and measure {model.10} and {model.10, model.23 rest} in FP16 on an all-INT8 base (full mAP + run_benchmark).
  - Then greedy measured selection (each step built and measured), with the additive ILP and a boundary-aware ILP as comparisons.
  - Batch sweep (1/4/16/32), FP16 vs INT8: INT8 speedup vs batch, to show when the math-throughput gain appears; data point for the perf model.
  - W3 levers matched to the measured waste: CUDA Graph (idle gaps), multi-stream (SM under-fill without batching), fused preprocessing.

## 2026-11-26 — W2-4b: leave-one-group-in-FP16 sweep (from all-INT8)
- Done: `sweep_sensitivity.py --mode one-fp16`: every conv/matmul INT8 except one group, which is pinned to FP16 (same build rule as the all-INT8 reference). Plot: `plot_sensitivity.py --mode one-fp16`. jobmon now shows any scripts/ or analysis/ job with its children.
- Numbers (RTX 4090; results/sensitivity_loo/*; commit ac72092; subset = first 500 val images):
  - All-INT8 reference: subset mAP 0.4050, latency 467.5 µs (5 runs, spread −3.2/+2.5 µs). All-FP16: +2.30 points, +77.0 µs.
  - Reverting one group costs +1.5 to +22.0 µs (all above the noise band). Cheapest: model.10 +1.5, model.9 +2.5, model.17 +4.2, model.23 rest +6.5. Most expensive: model.23 cls +22.0, box +19.9, model.8 +15.6.
  - Recovery: model.10 +0.71, model.23 rest (dfl conv) +0.46, model.4 +0.40, model.5 +0.23, model.23 cls +0.19; 12 groups show a small negative "recovery" (−0.02 to −0.36).
- Problems / surprises:
  - Latency is still not additive from this end: single-group costs sum to +227 µs, reverting everything costs +77 µs (each revert creates two FP16↔INT8 boundaries).
  - mAP on the 500-image subset is noisy at this scale: negative recoveries, and the single-group recoveries sum to +0.54 vs. +2.30 for all-FP16. Signals consistent across both sweeps: model.10 (−0.59 one-INT8 / +0.71 revert) and model.23 rest (−0.48 / +0.46). model.1 is not consistent (−0.77 / −0.18).
  - Promising candidates: model.10 and model.23 rest recover the most for the least latency.
- Next: decide on full-val (5000) evaluation of the sweep engines and on a selection method that does not assume additivity (see proposal).

## 2026-11-26 — W2-4: per-group INT8 sensitivity sweep (one group INT8, rest FP16)
- Done: `build_engine.py --int8-layers` (forces the group's conv/matmul layers to INT8, pins every other layer to FP16, OBEY_PRECISION_CONSTRAINTS; if a forced combination has no kernel, the group's depthwise convs are left unconstrained), `--calib-cache` (reuse minmax scales), shared timing cache (rebuild ~3 s instead of ~100 s). `scripts/sweep_sensitivity.py` runs 26 groups (model.0–22, head split into box / cls / rest) + all-FP16 and all-INT8 references; subset mAP (first 500 val images, ranking only) + run_benchmark latency; FP16 re-measured every 6 groups. Plot: `analysis/plot_sensitivity.py`.
- Numbers (RTX 4090; results/sensitivity/sensitivity.csv, groups.csv, eval_subset.csv, bench.csv, sensitivity.png; commit f7eded6):
  - All-FP16 reference: subset mAP 0.4280, latency 548.1 µs (mean of 5 runs, spread −2.3/+2.8 µs).
  - Every single group in INT8 is **slower** than all-FP16: +3.8 to +19.2 µs. Cost (subset mAP): most groups lose < 0.3 points; largest: model.1 −0.77, model.10 (attention) −0.59, model.23 rest (dfl conv) −0.48.
  - All-INT8 (83 conv/matmul forced; 7 depthwise left unconstrained): −79.1 µs, −2.30 subset points.
  - Not additive: the single-group latency changes sum to **+223 µs**, the all-INT8 change is **−79 µs**; the single-group mAP changes sum to −4.04 vs. −2.30 for all-INT8.
  - 6 groups have no conv/matmul (model.11, 12, 14, 15, 18, 21: upsample / concat) and are skipped. model.10 built with 1 depthwise conv unconstrained.
- Problems / surprises:
  - The per-group gain depends on the neighbors: an INT8 island inside FP16 pays reformats at both boundaries, which costs more than INT8 saves. The INT8 gain only appears when large connected regions are INT8. So the Part C plan "sum independent per-layer gains in an ILP" does not hold for latency.
  - Two failed attempts along the way: forcing every layer of a group to INT8 failed on Softmax (no INT8 kernel); falling back to PREFER_PRECISION_CONSTRAINTS silently quantized layers outside the group (67 INT8 convs for a 9-conv group), so it was removed. The inspector-based count `conv_kernels_int8_out` in each engine's JSON catches this.
  - TensorRT 10.12+ also deprecates per-layer precision (`layer.precision`, `set_output_type`) in favor of strong typing; 10.1+ deprecates the INT8 calibrator in favor of explicit Q/DQ. Both still work in 10.16.
- Next: redesign the Part C measurement around the all-INT8 end (leave-one-group-in-FP16), see proposal.

## 2026-11-26 — Nsight Systems kernel trace: measured thread blocks and GPU idle gaps
- Done: `scripts/trace_kernels.py` runs an engine under `nsys profile -t cuda,nvtx` (no hardware counters needed), exports SQLite and maps every kernel of one inference to its TensorRT layer (NVTX layer range ↔ launch call via correlationId). Per kernel: grid/block dims, registers, shared memory, GPU duration (no profiler sync added), idle gap before it. Plots: `analysis/plot_kernels.py`. The git dirty check now also flags untracked files in code dirs.
- Numbers (RTX 4090, last of 20 synchronous inferences after 50 warmup; results/nsys/*_kernels.csv, results/nsys/summary.csv, results/nsys/kernels_blocks.png, results/nsys/kernels_timeline.png; commit 37bbdc4):
  | Engine | kernels | GPU span µs | Σ kernel time µs | Σ idle gaps µs | GPU busy | median kernel µs |
  |---|---|---|---|---|---|---|
  | FP16 | 176 | 606.3 | 489.1 | 117.2 | 80.7% | 2.46 |
  | INT8 minmax | 161 | 512.8 | 409.3 | 103.5 | 79.8% | 2.43 |
  - Derived (tactic-name) block counts match the measured grid size for 78/79 FP16 and 80/80 INT8 conv layers. The one miss is `/model.10/m/m.0/attn/pe/conv/Conv` (a depthwise conv kernel whose tile name means something else): derived 520 blocks, measured 64.
  - Measured, all conv layers: FP16 75 of 85 and INT8 81 of 88 launch fewer than 128 blocks (< 1 wave). (Corrects the derived "71 of 79 / 8 layers ≥ 1 wave": with nsys it is 10 FP16 layers ≥ 1 wave counting the 6 depthwise convs now measured, and model.10 attn.pe is < 1 wave. results/roofline/*_waves_*.png still show the derived counts.)
- Problems / surprises:
  - The GPU is idle ~20% of each inference: ~0.6–0.7 µs between consecutive kernels (close to the 0.77 µs per-kernel floor measured with a CUDA graph in W2-2), times ~170 kernels. Fewer kernels (more fusion) or CUDA graphs are the levers, not faster math.
  - The nsys GPU span (606 µs FP16) is longer than run_benchmark's median (547 µs); tracing adds some overhead. run_benchmark stays the latency reference; nsys is used for structure (blocks, gaps, order).
- Next: W2-4 sensitivity sweep.

## 2026-11-26 — W2-3: per-layer roofline (RTX 4090)
- Done: `analysis/roofline.py`: per fused layer, analytical FLOPs (conv / matmul / pooling exact from shapes; element-wise approximated as 1 op per output element, flagged) and compulsory bytes (inputs + outputs + weights at their datatypes), math ceiling by the layer's datatype, roofline time with the DRAM and the L2 bandwidth ceiling, and thread blocks / SMs from the tactic's tile size. Sanity check: FP16 conv FLOPs sum to ~6.5 GFLOP (22.9 µs at 286 TFLOPS), matching the published 6.5 GFLOPs of YOLO11n.
- Numbers (RTX 4090; results/roofline/*_roofline.csv, *_roofline.png, summary.csv; commit d652ac3; ceilings from results/ceilings.csv run 140a2f6):
  | Engine | e2e median µs (profile run) | Σ roofline, DRAM µs | Σ roofline, L2 µs | Σ math-only µs | conv layers < 1 wave (of those with tile info) | share of profiled time in them |
  |---|---|---|---|---|---|---|
  | FP32 | 908 | 429 | 174 | 112 | 18 of 55 | 15% |
  | FP16 | 590 | 181 | 54 | 23 | 71 of 79 | 51% |
  | INT8 minmax | 458 | 109 | 31 | 11 | 74 of 80 | 52% |
- Problems / surprises:
  - Almost every layer sits one to two orders of magnitude below both the bandwidth and the math roof. The classic roofline (max of math time, DRAM time) summed over layers explains only ~31% (FP16) / ~24% (INT8) of the end-to-end latency; with the L2 ceiling it is ~9% / ~7%.
  - Most FP16/INT8 conv layers launch fewer thread blocks than the 4090 has SMs (< 1 wave), so most SMs are idle during them; these layers hold about half of the profiled time. This, plus per-kernel overhead and reformats (W2-1), is where batch-1 YOLO11n time goes — consistent with latency not changing with a 7% SM clock change. Bigger INT8 math throughput cannot help such layers.
  - Caveats: profiled times include per-layer sync overhead (attained throughput is a lower bound); the wave estimate ignores split-K and multiple blocks per SM; some tactics (depthwise convs, first-layer INT8 kernel) have no tile size in their names; the L2 ceiling is a lower bound.
  - Implication for the performance model (W3): `max(FLOPs/peak, bytes/BW)` alone will badly under-predict; it needs an SM-utilization term (waves) and a per-kernel overhead term.
  - Visualized in results/roofline/yolo11n_640_fp16_rtx4090_waves_examples.png (blocks → SMs for three layers) and *_waves_all_convs.png (`analysis/plot_waves.py`). The 8 FP16 conv layers with ≥ 1 wave are model.0, three convs in model.2, model.10 attn.pe, model.23 dfl and two model.23 cv3.0 convs; even those mostly end with a partially filled last wave (e.g. 1.56 waves).
  - Block counts are derived from tactic names (naming convention, not documented; split-K not visible). Next step to make them measured: read actual kernel grid sizes from an Nsight Systems trace (kernel trace needs no hardware counters).
- Next: W2-4 sensitivity sweep (block level first), with the timing cache and calibration cache to keep builds short.

## 2026-11-26 — W2-2: measured GPU ceilings (RTX 4090)
- Done: `analysis/ceilings.py` measures DRAM bandwidth, FP32 / FP16 (FP32 and FP16 accumulate) / INT8 GEMM throughput and per-kernel overhead with CUDA events; whitepaper specs with sources in `analysis/gpu_specs.csv` (verified against the PDFs on 2026-11-26: Ada whitepaper Appendix A Table 2 pp.29–30; GA102 whitepaper v2 Table 9 pp.44–45; dense values, not the sparsity ones).
- Numbers (RTX 4090, idle; results/ceilings.csv; commit a8263c9; SM clock median 2460 MHz, not locked):
  | Metric | Measured | Spec | Measured / spec |
  |---|---|---|---|
  | DRAM copy (read+write) | 920 GB/s | 1008 | 0.91 |
  | DRAM read | 956 GB/s | 1008 | 0.95 |
  | FP32 GEMM (no TF32) | 58.5 TFLOPS | 82.6 | 0.71 |
  | FP16 tensor, FP32 acc | 174.0 TFLOPS | 165.2 | 1.05 |
  | FP16 tensor, FP16 acc | 283.7 TFLOPS | 330.3 | 0.86 |
  | INT8 tensor | 604.3 TOPS | 660.6 | 0.91 |
  | Kernel overhead, Python launches | 2.52 µs/kernel | — | — |
  | Kernel overhead, CUDA graph replay | 0.77 µs/kernel | — | — |
  | L2-resident copy (added later, commit 140a2f6, SM clock median 2520 MHz) | 3784 GB/s | — (not in whitepaper) | ~4x DRAM |
  Plot: results/ceilings.png (`analysis/plot_ceilings.py`, latest run per metric). The second run (140a2f6) reproduced the other ceilings within ~1–2%.
- Problems / surprises:
  - FP16 with FP32 accumulate measures above the spec (174.0 vs 165.2). The spec is computed at the 2520 MHz boost clock (whitepaper footnote 1), but the median SM clock over the whole ceilings run was 2460 MHz, so "the card ran above boost" is not supported by this data; clocks were not sampled per phase. Unexplained for now. (Corrected: a first reading attributed it to a higher clock.)
  - The TensorRT FP16 conv tactics are FP16-accumulate kernels (`..._f16f16_f16f16_f16` in tactic names), so the FP16 roofline should use the FP16-accumulate ceiling.
  - Average TensorRT layer time (~4 µs, W2-1) is ~5x the 0.77 µs GPU-side floor for a trivial kernel, so per-layer overhead alone does not explain the layer times.
  - RTX 3090 ceilings not measured: the GPU was in use by another user.
  - The 4090 has a 72 MiB L2 (whitepaper Table 2: 73728 KB), likely larger than YOLO11n's batch-1 working set, so the roofline needs an L2 ceiling next to DRAM. The L2-resident copy number is a lower bound: it still rises with buffer size up to the largest size tested (16 MiB per buffer), and small copies pay launch overhead.
- Next: W2-3 analytical FLOPs/bytes per fused layer, L2-vs-DRAM placement per layer, SM fill estimate from tactic tile sizes, roofline per precision; 3090 ceilings when its GPU is free.

## 2026-11-26 — W2-1: per-layer table (engine inspector + TensorRT profiler)
- Done: `scripts/profile_layers.py`: every fused TensorRT layer mapped to its ONNX nodes and YOLO block, with shapes, dtypes, conv params, tactic and profiler time (median of 500 runs after 50 warmup). Ran on the four RTX 4090 engines.
- Numbers (RTX 4090; results/layers/*.csv, results/layers/summary.csv, results/layers/*_by_block.png; commit 67c2030). Profiler times include per-layer sync overhead (sum of layers = 1.31–1.44x end-to-end), so shares are more reliable than absolute values:
  | Engine | kernel layers | Convolution (all conv kernel types) | Reformat | PointWise |
  |---|---|---|---|---|
  | FP32 | 222 | 85 / 738 µs (62%) | 41 / 127 µs (11%) | 83 / 269 µs (22%) |
  | FP16 | 174 | 85 / 458 µs (60%) | 49 / 177 µs (23%) | 27 / 85 µs (11%) |
  | INT8 minmax | 161 | 88 / 414 µs (63%) | 48 / 155 µs (24%) | 15 / 47 µs (7%) |
  Grouping and plot: `analysis/plot_layer_types.py` → results/layers/layer_types.csv, results/layers/layer_types.png (NoOp/Constant layers excluded).
- Problems / surprises:
  - INT8 convolutions are only ~10% faster in total than FP16 convolutions (414 vs 458 µs), far from the 2x math throughput. A large part of the INT8 end-to-end gain comes from fusion (SiLU fused into the conv in INT8, separate PointWise layers in FP16: 47 vs 85 µs) and slightly fewer reformats. (Corrected: a first reading compared only the CaskConvolution type and wrongly concluded "same time".)
  - Reformat layers (layout/precision conversions, no useful math) are ~a quarter of the profiled time in every precision.
  - Layers are tiny: the largest INT8 layer is ~8 µs (1.2%); the detection head (model.23) is ~26% of the time.
  - The end-to-end latency measured inside profile_layers (no profiler attached) differs from run_benchmark by 5–8% (e.g. FP16 0.590 vs 0.547 ms); fewer iterations and no clock sampling there. run_benchmark stays the reference for latency.
- Next: W2-2 measured ceilings (memory bandwidth, FP32/FP16/INT8 GEMM throughput) next to whitepaper specs, then W2-3 analytical FLOPs/bytes and roofline.

## 2026-11-26 — INT8 with the detection head pinned to FP16
- Done: `build_engine.py --fp16-layers REGEX` pins matching layers to FP16 (OBEY_PRECISION_CONSTRAINTS). Built INT8 engines with the whole detection head (`^/model\.23/`, 88 of 392 TensorRT layers) in FP16, for both calibrators.
- Numbers (RTX 4090; results/coco_eval.csv, results/benchmark.csv; commit e78db40):
  | Variant | mAP50-95 | median ms (3 runs) |
  |---|---|---|
  | TensorRT FP16 | 0.3930 | 0.547 / 0.548 / 0.545 |
  | INT8 minmax | 0.3790 | 0.456 / 0.461 / 0.460 |
  | INT8 minmax, head FP16 | 0.3807 | 0.504 / 0.501 / 0.503 |
  | INT8 entropy | 0.3275 | 0.459 |
  | INT8 entropy, head FP16 | 0.3410 | 0.502 |
- Problems / surprises:
  - The "keep the last layers in high precision" rule of thumb barely helps here: with minmax it recovers 0.17 of the 1.40 lost points, at ~+0.04 ms (~9%) latency, about half of INT8's gain over FP16. The remaining loss sits elsewhere in the network → needs per-layer sensitivity (W2), which is exactly the case for methods B/D in Part C.
  - The first head16 benchmarks ran at a lower SM clock (2595 vs 2805 MHz), so the three variants were re-run back to back (two rounds, clocks 2595 and 2790 MHz). Latency did not change with a ~7% SM clock change, which hints that batch-1 YOLO11n is not compute-bound on the 4090 (hypothesis for the roofline, not verified).
- Next (W2): per-layer profiling with the TensorRT profiler + engine inspector layer mapping; per-layer INT8 sensitivity (minmax calibration).

## 2026-11-26 — Main RTX 4090 table; INT8 calibration: minmax vs entropy
- Done: `scripts/run_suite.sh` (build → eval → benchmark for every variant on one GPU, stops if the GPU becomes busy). Ran it on an idle RTX 4090 with the same ONNX file as on the 3090 (md5-checked).
- Numbers (RTX 4090, driver 580.159.04, CUDA 12.9, TensorRT 10.16.1.11; batch 1, 640x640, network only, warmup 200, timed 1000; clocks not locked; results/coco_eval.csv, results/benchmark.csv, results/plots/bench_*_rtx4090.png; commit 2663296):
  | Variant | mAP50-95 | median ms | p90 ms | img/s | GPU mem MB | SM clock median MHz | temp max C | power median W |
  |---|---|---|---|---|---|---|---|---|
  | PyTorch FP32 | 0.3930 (3090 run) | 1.721 | 1.789 | 587.9 | 614 | 2790 | 52 | 185.1 |
  | PyTorch FP16 | — | 2.010 | 2.030 | 499.8 | 602 | 2805 | 49 | 133.6 |
  | TensorRT FP32 | 0.3930 | 0.906 | 0.908 | 1106.8 | 482 | 2790 | 54 | 182.7 |
  | TensorRT FP16 | 0.3930 | 0.547 | 0.549 | 1858.4 | 534 | 2805 | 51 | 83.0 |
  | TensorRT INT8 entropy | 0.3275 | 0.459 | 0.460 | 2191.7 | 472 | 2805 | 50 | 79.2 |
  | TensorRT INT8 minmax | 0.3790 | 0.456 | 0.491 | 2205.0 | 472 | 2595 | 50 | 78.1 |
- Problems / surprises:
  - Calibration method explains most of the INT8 loss: on the same GPU, entropy loses 6.55 points, minmax 1.40. Entropy (KL) clipping drops outliers that matter for this model. Entropy on 4090 (0.3275) matches the 3090 engine (0.3274).
  - INT8 is only ~16% faster than FP16 (0.547 → 0.456 ms) for YOLO11n at batch 1 — the case Part C is about.
  - INT8 minmax p90 (0.491 ms) is wider than its median; the SM clock dipped to 2595 MHz during that run (min over NVML samples). Clocks cannot be locked.
  - PyTorch eager FP16 again slower than FP32 at batch 1 (same as on the 3090).
  - Node clocks differ by ~9 minutes (wall clock only; timings use CUDA events). Job monitor fixed to use each node's own clock.
- Next: INT8 with the detection head pinned to FP16 (`--fp16-layers '^/model\.23/'`), to see whether the remaining 1.4-point minmax loss sits in the head.

## 2026-11-25 — TensorRT FP32/FP16/INT8 engines, benchmark tool, first numbers (RTX 3090)
- Done:
  - `build_engine.py` (FP32 / FP16 / INT8 PTQ with entropy or minmax calibration on 512 COCO *train2017* images, seed 0; TF32 off; detailed profiling verbosity kept for the inspector), `run_benchmark.py` (CUDA events; aborts if any other process is on the GPU; NVML sampling of clocks/temp/power), TensorRT backend in `eval_coco.py`, `tools/jobmon.py` (terminal GPU/job monitor with progress + ETA).
  - All numbers below are on the **secondary GPU (RTX 3090)**, idle during the runs. The main table will be re-measured on an idle RTX 4090. Clocks not locked (no root).
- Numbers (COCO val2017 5000 images; latency = network only, batch 1, 640x640, input already on GPU, warmup 200, timed 1000; results/coco_eval.csv, results/benchmark.csv, results/plots/bench_*_rtx3090.png):
  | Variant | mAP50-95 | median ms | p90 ms | throughput img/s | SM clock median MHz | power median W |
  |---|---|---|---|---|---|---|
  | PyTorch FP32 | 0.3930 | 3.989 | 5.020 | 247.2 | 1950 | 238.6 |
  | PyTorch FP16 | (not evaluated) | 4.934 | 5.069 | 208.9 | 1800 | 153.6 |
  | TensorRT FP32 | 0.3930 | 1.438 | 1.440 | 701.6 | 1950 | 337.2 |
  | TensorRT FP16 | 0.3930 | 0.801 | 0.804 | 1276.7 | 1950 | 230.3 |
  | TensorRT INT8 (entropy) | **0.3274** | 0.685 | 0.686 | 1475.0 | 1950 | 198.1 |
  - Engines built at commit cdca570; mAP rows at cdca570 / cdca570-dirty / e770ad6-dirty; benchmark rows at 5b70fec. The two "-dirty" rows: the only uncommitted change at that moment was `.gitignore` (resp. `tools/jobmon.py`); the evaluation code was identical to the named commit. The dirty check now ignores `results/`.
- Problems / surprises:
  - **INT8 entropy PTQ loses 6.6 points mAP50-95** (0.3930 → 0.3274), far over the 1-point target, while being only ~15% faster than FP16 on this GPU (0.801 → 0.685 ms). Not yet investigated. Hypotheses to test in W2: entropy calibration clipping outliers that matter (try minmax); the output concat mixes box coordinates (0–640) with class scores (0–1) in one tensor, which a single INT8 scale cannot represent well; per-layer sensitivity will show where the loss is.
  - PyTorch eager FP16 is *slower* than FP32 at batch 1, and FP32 latency is bimodal (~3.95 ms and ~5.0 ms clusters, see plot). Likely CPU-side kernel-launch overhead dominating at batch 1 (precision does not matter then); not verified.
  - TensorRT 10.x marks the INT8 calibrator API (implicit quantization) as deprecated since 10.1 in favor of explicit Q/DQ quantization. Works in 10.16; to reconsider for per-layer precision control.
- Next: INT8 minmax engine + per-layer sensitivity to find the mAP loss; re-run the full table on an idle RTX 4090; per-layer profiling (W2).

## 2026-11-25 — COCO eval pipeline, PyTorch FP32 baseline mAP, ONNX export
- Done:
  - `scripts/common.py`: one letterbox (Ultralytics rule, fixed 640x640) + multi-label class-aware NMS (conf 0.001, IoU 0.7, max 300 det) shared by every variant.
  - `scripts/eval_coco.py` (pytorch / onnx backends; TensorRT next) appends to `results/coco_eval.csv`; `scripts/export_onnx.py` exports static 1x3x640x640, opset 17, output (1, 84, 8400), NMS not in the graph.
- Numbers (COCO val2017, 5000 images; results/coco_eval.csv, commit 9a1e585):
  - PyTorch FP32 (TF32 off, RTX 3090): mAP50-95 0.3930, mAP50 0.5512.
  - ONNX FP32 (onnxruntime CPU): mAP50-95 0.3930, mAP50 0.5512 — identical, so the export is correct.
- Problems / surprises:
  - 0.3930 vs. Ultralytics' published 39.5 for YOLO11n: expected small gap, since we use a fixed square 640x640 letterbox (needed for static TensorRT engines) instead of Ultralytics' rectangular val batches. Not separately measured.
  - No latency yet: both RTX 4090 nodes were busy; latency must be measured on an idle 4090.
- Next: `run_benchmark` (CUDA events, protocol from CLAUDE.md) for PyTorch on an idle 4090; `build_engine` for TensorRT FP32/FP16 and a TensorRT backend in `eval_coco`.

## 2026-11-25 — Environment, repo skeleton, first GPU smoke test
- Done:
  - Repo skeleton (`env/ scripts/ cpp/ analysis/ results/`), AGPL-3.0 LICENSE, README draft, `.gitignore`.
  - Conda env `edge-yolo` (`env/environment.yml`, all versions pinned). CUDA alignment, everything on **CUDA 12.9**:
    | Component | Version | CUDA it targets |
    |---|---|---|
    | PyTorch | 2.13.0+cu129 | 12.9 (`torch.version.cuda`) |
    | TensorRT (pip `tensorrt-cu12`) | 10.16.1.11 | 12.x wheel, built against 12.9 |
    | nvcc (conda-forge `cuda-nvcc`) | 12.9.86 | 12.9 |
    | Nsight Systems CLI (conda-forge `nsight-systems-cli`) | 2026.5.2.323 | n/a |
    | Python / ultralytics / onnx / onnxruntime / pycocotools | 3.11.18 / 8.4.218 / 1.23.2 / 1.32.0 (CPU) / 2.0.11 | |
    Driver 580.159 (supports up to CUDA 13.0).
  - Disk layout: `data/` and `engines/` are git-ignored symlinks to a per-node local disk. COCO val2017 (5000 images + `instances_val2017.json`) is symlinked from the cluster's shared local dataset copy, not re-downloaded. Scripts honor `EDGE_YOLO_DATA` / `EDGE_YOLO_ENGINES` so each node can point at its own local disk.
  - Smoke test `scripts/smoke_infer.py`: YOLO11n on one COCO image on GPU, 13 detections, image saved to `results/smoke_yolo11n.jpg`. Functional check only, not a benchmark.
- Numbers: none yet (no benchmarks today).
- Problems / surprises:
  - Both RTX 4090 nodes were busy today, so the GPU smoke test ran on the secondary dev GPU (RTX 3090, Ampere sm_86). Main benchmarks will stay on the RTX 4090 (Ada sm_89); the 3090 is for development and later as a second-GPU check of the performance model. Engines are built per GPU.
  - conda-forge's `libnvinfer` 10.x builds are CUDA 13 only, so TensorRT comes from the pip cu12 wheel. The wheel ships `libnvinfer.so.10` / `libnvonnxparser.so.10` / `libnvinfer_plugin.so.10` but **no C++ headers** — to be resolved before the C++ runtime (W3), see Next.
  - Nodes have different host glibc versions. C++ will be built with conda-forge `gxx` (sysroot glibc 2.28) so binaries run on every node; CUDA kernels will target both sm_86 and sm_89.
  - The env is ~17 GB (PyTorch also pulls pip CUDA 12.9 runtime libs alongside conda's nvcc). Download caches were redirected to local disk.
- Next:
  - Decide how to get TensorRT C++ headers: (a) official TAR for 10.16.1.11 / CUDA 12.9 (8.5 GB download, also gives `trtexec`), or (b) headers from the TensorRT OSS repo tag matching 10.16 + the pip `.so` files.
  - PyTorch baseline: COCO val2017 mAP50-95 (`eval_coco`) and latency, then ONNX export.
