# DEVLOG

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
