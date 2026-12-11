// bench_e2e: per-image end-to-end time breakdown of the C++ pipeline (stages run back to back).
//
//   bench_e2e --engine <file.engine> --list <images.txt> --out <per_image.csv> [--n 500] [--warmup 20]
//
// Stages per image:
//   decode    JPEG -> RGB uint8 on the CPU (stb_image), std::chrono
//   h2d       raw RGB upload from pinned memory (CUDA events)
//   pre       fused letterbox kernel (CUDA events)
//   infer     network, replayed from a CUDA graph (CUDA events)
//   d2h       raw head output download to pinned memory (CUDA events)
//   post_*    CPU decode + class-aware NMS, at conf 0.001 (eval) and conf 0.25 (deployment), std::chrono
//   wall      std::chrono from before decode to after post at conf 0.25 (what one image costs end to end)
#include <cuda_fp16.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "image.hpp"
#include "postprocess.hpp"
#include "preprocess.cuh"
#include "trt_engine.hpp"

using namespace edge;
using clk = std::chrono::steady_clock;

static double us_since(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

int main(int argc, char** argv) {
    std::string engine_path, list_path, out_path;
    int n_max = 500, warmup = 20;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) fail("missing value for " + a);
            return argv[++i];
        };
        if (a == "--engine") engine_path = next();
        else if (a == "--list") list_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--n") n_max = std::stoi(next());
        else if (a == "--warmup") warmup = std::stoi(next());
        else fail("unknown argument " + a);
    }
    if (engine_path.empty() || list_path.empty() || out_path.empty())
        fail("usage: bench_e2e --engine E --list L --out O [--n --warmup]");

    TrtEngine eng(engine_path);
    const Tensor& in = eng.input();
    const Tensor& out = eng.output();
    const int size = static_cast<int>(in.dims.d[2]);
    const int nc = static_cast<int>(out.dims.d[1]) - 4, na = static_cast<int>(out.dims.d[2]);

    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const size_t max_src = 4096 * 4096 * 3;
    uint8_t *h_src, *d_src;
    void* h_out;
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&h_src), max_src));
    CUDA_CHECK(cudaMalloc(&d_src, max_src));
    CUDA_CHECK(cudaMallocHost(&h_out, out.bytes));
    std::vector<float> pred(out.count);
    cudaEvent_t ev[5];
    for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));

    // CUDA graph of the network: one plain enqueue first (TensorRT lazy init), then capture.
    eng.enqueue(s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    eng.enqueue(s);
    CUDA_CHECK(cudaStreamEndCapture(s, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

    PostprocessParams p_eval, p_deploy;
    p_eval.conf = 0.001f;
    p_deploy.conf = 0.25f;

    std::ifstream lf(list_path);
    if (!lf) fail("cannot open " + list_path);
    std::FILE* of = std::fopen(out_path.c_str(), "w");
    if (!of) fail("cannot write " + out_path);
    std::fprintf(of, "image_id,w,h,decode_us,h2d_us,pre_us,infer_us,d2h_us,post_c0001_us,det_c0001,"
                     "post_c025_us,det_c025,wall_us\n");
    std::string line;
    int k = 0;
    while (k < n_max + warmup && std::getline(lf, line)) {
        std::istringstream ss(line);
        long id;
        std::string path;
        if (!(ss >> id >> path)) continue;

        const auto t0 = clk::now();
        Image img = load_rgb(path);
        const auto t1 = clk::now();
        if (img.rgb.size() > max_src) fail("image too large: " + path);
        Letterbox g = letterbox_geometry(img.w, img.h, size);
        std::memcpy(h_src, img.rgb.data(), img.rgb.size());
        CUDA_CHECK(cudaEventRecord(ev[0], s));
        CUDA_CHECK(cudaMemcpyAsync(d_src, h_src, img.rgb.size(), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaEventRecord(ev[1], s));
        letterbox_gpu(d_src, img.w, img.h, g, size, static_cast<float*>(in.device), s);
        CUDA_CHECK(cudaEventRecord(ev[2], s));
        CUDA_CHECK(cudaGraphLaunch(exec, s));
        CUDA_CHECK(cudaEventRecord(ev[3], s));
        CUDA_CHECK(cudaMemcpyAsync(h_out, out.device, out.bytes, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaEventRecord(ev[4], s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        if (out.dtype == nvinfer1::DataType::kHALF) {
            const __half* hp = static_cast<const __half*>(h_out);
            for (size_t i = 0; i < out.count; ++i) pred[i] = __half2float(hp[i]);
        } else {
            std::memcpy(pred.data(), h_out, out.bytes);
        }
        const auto t2 = clk::now();
        const size_t det_eval = postprocess(pred.data(), nc, na, g, img.w, img.h, p_eval).size();
        const auto t3 = clk::now();
        const size_t det_dep = postprocess(pred.data(), nc, na, g, img.w, img.h, p_deploy).size();
        const auto t4 = clk::now();

        float ms[4];
        for (int i = 0; i < 4; ++i) CUDA_CHECK(cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]));
        // wall: decode -> GPU stages -> post at the deployment threshold (the eval-threshold post is excluded)
        const double wall = us_since(t0, t2) + us_since(t3, t4);
        if (k++ < warmup) continue;
        std::fprintf(of, "%ld,%d,%d,%.1f,%.2f,%.2f,%.2f,%.2f,%.1f,%zu,%.1f,%zu,%.1f\n", id, img.w, img.h,
                     us_since(t0, t1), ms[0] * 1e3, ms[1] * 1e3, ms[2] * 1e3, ms[3] * 1e3, us_since(t2, t3),
                     det_eval, us_since(t3, t4), det_dep, wall);
    }
    std::fclose(of);
    std::fprintf(stderr, "wrote %s (%d images after %d warmup)\n", out_path.c_str(), k - warmup, warmup);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    return 0;
}
