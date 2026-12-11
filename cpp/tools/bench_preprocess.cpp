// bench_preprocess: time the CPU reference letterbox vs. the fused GPU kernel per image, and check
// that both produce the same tensor.
//
//   bench_preprocess --list <images.txt> --out <per_image.csv> [--n 500] [--warmup 20] [--size 640]
//
// Per image (decode not timed): cpu_us = letterbox_cpu (1 thread, std::chrono);
// h2d_us = raw RGB uint8 upload from pinned memory, kernel_us = fused kernel (CUDA events);
// max_diff_lsb / n_diff = largest |gpu - cpu| in 1/255 steps and how many values differ.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "image.hpp"
#include "preprocess.cuh"
#include "trt_engine.hpp"  // CUDA_CHECK, fail

using namespace edge;

int main(int argc, char** argv) {
    std::string list_path, out_path;
    int n_max = 500, warmup = 20, size = 640;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) fail("missing value for " + a);
            return argv[++i];
        };
        if (a == "--list") list_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--n") n_max = std::stoi(next());
        else if (a == "--warmup") warmup = std::stoi(next());
        else if (a == "--size") size = std::stoi(next());
        else fail("unknown argument " + a);
    }
    if (list_path.empty() || out_path.empty()) fail("usage: bench_preprocess --list L --out O [--n --warmup --size]");

    const size_t out_count = 3 * static_cast<size_t>(size) * size;
    std::vector<float> cpu_out(out_count), gpu_out(out_count);
    float* d_out;
    CUDA_CHECK(cudaMalloc(&d_out, out_count * sizeof(float)));
    const size_t max_src = 4096 * 4096 * 3;  // COCO images are <= 640 px; generous bound
    uint8_t *h_src, *d_src;
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&h_src), max_src));
    CUDA_CHECK(cudaMalloc(&d_src, max_src));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t e0, e1, e2;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2));

    std::ifstream lf(list_path);
    if (!lf) fail("cannot open " + list_path);
    std::FILE* of = std::fopen(out_path.c_str(), "w");
    if (!of) fail("cannot write " + out_path);
    std::fprintf(of, "image_id,w,h,new_w,new_h,cpu_us,h2d_us,kernel_us,max_diff_lsb,n_diff\n");

    std::string line;
    int k = 0;
    while (k < n_max + warmup && std::getline(lf, line)) {
        std::istringstream ss(line);
        long id;
        std::string path;
        if (!(ss >> id >> path)) continue;
        Image img = load_rgb(path);
        if (img.rgb.size() > max_src) fail("image too large: " + path);
        Letterbox g = letterbox_geometry(img.w, img.h, size);

        auto t0 = std::chrono::steady_clock::now();
        letterbox_cpu(img, size, g, cpu_out.data());
        auto t1 = std::chrono::steady_clock::now();

        std::memcpy(h_src, img.rgb.data(), img.rgb.size());
        CUDA_CHECK(cudaEventRecord(e0, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_src, h_src, img.rgb.size(), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaEventRecord(e1, stream));
        letterbox_gpu(d_src, img.w, img.h, g, size, d_out, stream);
        CUDA_CHECK(cudaEventRecord(e2, stream));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(gpu_out.data(), d_out, out_count * sizeof(float), cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        float h2d_ms, ker_ms;
        CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, e0, e1));
        CUDA_CHECK(cudaEventElapsedTime(&ker_ms, e1, e2));

        float max_diff = 0.f;
        long n_diff = 0;
        for (size_t i = 0; i < out_count; ++i) {
            const float d = std::fabs(gpu_out[i] - cpu_out[i]);
            if (d > 0.f) ++n_diff;
            max_diff = std::max(max_diff, d);
        }
        if (k++ < warmup) continue;
        std::fprintf(of, "%ld,%d,%d,%d,%d,%.2f,%.2f,%.2f,%.0f,%ld\n", id, img.w, img.h, g.new_w, g.new_h,
                     std::chrono::duration<double, std::micro>(t1 - t0).count(), h2d_ms * 1000.0,
                     ker_ms * 1000.0, std::round(max_diff * 255.f), n_diff);
    }
    std::fclose(of);
    std::fprintf(stderr, "wrote %s (%d images after %d warmup)\n", out_path.c_str(), k - warmup, warmup);
    cudaFree(d_out);
    cudaFree(d_src);
    cudaFreeHost(h_src);
    return 0;
}
