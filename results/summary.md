| Variant | mAP50-95 | Latency (ms) | C++ + CUDA graph (ms) | Throughput (img/s) | GPU mem (MB) |
|---|---|---|---|---|---|
| PyTorch FP32 | 0.3930 | 1.721 | — | 588 | 614 |
| PyTorch FP16 | — | 2.010 | — | 500 | 602 |
| TensorRT FP32 | 0.3930 | 0.906 | — | 1107 | 482 |
| TensorRT FP16 | 0.3930 | 0.547 | 0.424 | 1858 | 534 |
| TensorRT INT8, entropy calibration | 0.3275 | 0.459 | — | 2192 | 472 |
| TensorRT INT8, minmax calibration | 0.3790 | 0.456 | 0.346 | 2205 | 472 |
| INT8, ModelOpt entropy (explicit Q/DQ) | 0.3805 | 0.479 | — | 2103 | 532 |
| Mixed INT8/FP16, ILP choice (3 groups FP16) | 0.3810 | 0.478 | — | 2101 | 470 |
