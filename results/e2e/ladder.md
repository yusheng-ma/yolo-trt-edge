| # | Step | Per frame | Frames/s | Frame latency | vs. naive | mAP50-95 |
|---|---|---|---|---|---|---|
| 0 | Naive: Python + PyTorch FP32 (OpenCV letterbox, torch NMS) | 3,663 µs | 273 | 3.7 ms | 1.0× | 0.3930 |
| 1 | TensorRT FP16 engine, same Python pipeline | 2,179 µs | 459 | 2.2 ms | 1.7× | 0.3930 |
| 2 | C++ runtime: fused CUDA letterbox, CUDA graph, CPU NMS | 908 µs | 1,101 | 0.9 ms | 4.0× | 0.3931 |
| 3 | + threshold on the GPU, download only candidates | 562 µs | 1,778 | 0.6 ms | 6.5× | 0.3931 |
| 4 | + batch 16 camera streams per run | 283 µs | 3,539 | 4.5 ms | 13.0× | 0.3932 |
| 5 | + overlap CPU and GPU across batches | 213 µs | 4,690 | 6.8 ms | 17.2× | 0.3932 |
| 6 | INT8 network (PTQ, minmax) | 170 µs | 5,875 | 5.4 ms | 21.5× | 0.3789 |
