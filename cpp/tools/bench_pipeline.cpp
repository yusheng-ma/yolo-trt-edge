// bench_pipeline: frames per second of the C++ pipeline, serial vs. CPU/GPU overlapped.
//
//   bench_pipeline --engine <file.engine> --list <images.txt> --out <summary.csv> [--n 500] [--warmup 20]
//                  [--source raw|jpeg] [--post cpu|gpu]
//
// source raw : frames are decoded to RGB before timing (a camera gets raw frames from the ISP); the
//              CPU stage per frame is a copy into pinned memory.
// source jpeg: the CPU stage includes stb_image JPEG decode.
// serial     : CPU stage -> GPU (upload, fused letterbox, network from a CUDA graph, output download)
//              -> wait -> CPU decode + NMS (conf 0.25), one frame at a time.
// overlapped : double-buffered pinned input / output; while the GPU works on frame i, the CPU
//              post-processes frame i-1 and prepares frame i+1. One stream, so GPU work stays in order.
// post cpu  : download the full head output (2.8 MB) and scan it on the CPU.
// post gpu  : threshold on the GPU (gpu_filter), download count + up to 1024 candidates; NMS on the CPU.
// Reports frames/s over the timed frames (std::chrono around the whole loop) and the mean per-frame
// latency (CPU stage start -> post-processing done).
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "image.hpp"
#include "gpu_filter.cuh"
#include "postprocess.hpp"
#include "preprocess.cuh"
#include "trt_engine.hpp"

using namespace edge;
using clk = std::chrono::steady_clock;

int main(int argc, char** argv) {
    std::string engine_path, list_path, out_path, source = "raw", post = "cpu";
    int n = 500, warmup = 20;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) fail("missing value for " + a);
            return argv[++i];
        };
        if (a == "--engine") engine_path = next();
        else if (a == "--list") list_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--n") n = std::stoi(next());
        else if (a == "--warmup") warmup = std::stoi(next());
        else if (a == "--source") source = next();
        else if (a == "--post") post = next();
        else fail("unknown argument " + a);
    }
    if (engine_path.empty() || list_path.empty() || out_path.empty() || (source != "raw" && source != "jpeg") ||
        (post != "cpu" && post != "gpu"))
        fail("usage: bench_pipeline --engine E --list L --out O [--n --warmup --source raw|jpeg --post cpu|gpu]");

    std::vector<std::string> paths;
    {
        std::ifstream lf(list_path);
        std::string line;
        while (std::getline(lf, line) && static_cast<int>(paths.size()) < n + warmup) {
            std::istringstream ss(line);
            long id;
            std::string p;
            if (ss >> id >> p) paths.push_back(p);
        }
    }
    const int total = static_cast<int>(paths.size());
    std::vector<Image> raw;
    if (source == "raw")
        for (const auto& p : paths) raw.push_back(load_rgb(p));

    TrtEngine eng(engine_path);
    const Tensor& in = eng.input();
    const Tensor& out = eng.output();
    if (out.dtype != nvinfer1::DataType::kFLOAT) fail("expected a float32 head output");
    const int size = static_cast<int>(in.dims.d[2]);
    const int nc = static_cast<int>(out.dims.d[1]) - 4, na = static_cast<int>(out.dims.d[2]);
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const size_t max_src = 4096 * 4096 * 3;
    uint8_t* h_src[2];
    float* h_out[2];
    cudaEvent_t done[2];
    for (int b = 0; b < 2; ++b) {
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&h_src[b]), max_src));
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&h_out[b]), out.bytes));
        CUDA_CHECK(cudaEventCreateWithFlags(&done[b], cudaEventDisableTiming));
    }
    uint8_t* d_src;
    CUDA_CHECK(cudaMalloc(&d_src, max_src));

    eng.enqueue(s);  // TensorRT lazy init outside capture
    CUDA_CHECK(cudaStreamSynchronize(s));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    eng.enqueue(s);
    CUDA_CHECK(cudaStreamEndCapture(s, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

    PostprocessParams pp;
    pp.conf = 0.25f;
    GpuFilter filter(nc, na, nc * na);
    long overflow_frames = 0;
    struct Frame {
        int w = 0, h = 0;
        Letterbox g{};
        clk::time_point t0;
    } fr[2];

    // CPU stage: frame i into pinned buffer b
    auto prepare = [&](int i, int b) {
        fr[b].t0 = clk::now();
        if (source == "raw") {
            const Image& im = raw[i];
            std::memcpy(h_src[b], im.rgb.data(), im.rgb.size());
            fr[b].w = im.w;
            fr[b].h = im.h;
        } else {
            Image im = load_rgb(paths[i]);
            if (im.rgb.size() > max_src) fail("image too large");
            std::memcpy(h_src[b], im.rgb.data(), im.rgb.size());
            fr[b].w = im.w;
            fr[b].h = im.h;
        }
        fr[b].g = letterbox_geometry(fr[b].w, fr[b].h, size);
    };
    // GPU stage, asynchronous on one stream
    auto launch = [&](int b) {
        CUDA_CHECK(cudaMemcpyAsync(d_src, h_src[b], static_cast<size_t>(fr[b].w) * fr[b].h * 3,
                                   cudaMemcpyHostToDevice, s));
        letterbox_gpu(d_src, fr[b].w, fr[b].h, fr[b].g, size, static_cast<float*>(in.device), s);
        CUDA_CHECK(cudaGraphLaunch(exec, s));
        if (post == "gpu")
            filter.enqueue(static_cast<const float*>(out.device), pp.conf, b, s);
        else
            CUDA_CHECK(cudaMemcpyAsync(h_out[b], out.device, out.bytes, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaEventRecord(done[b], s));
    };
    double lat_sum = 0;
    long dets = 0;
    auto finish = [&](int b, bool timed) {
        CUDA_CHECK(cudaEventSynchronize(done[b]));
        if (post == "gpu") {
            std::vector<Candidate> c = filter.collect(b, s);
            overflow_frames += filter.last_overflow() > 0;
            dets += static_cast<long>(nms_candidates(c, fr[b].g, fr[b].w, fr[b].h, pp).size());
        } else {
            dets += static_cast<long>(postprocess(h_out[b], nc, na, fr[b].g, fr[b].w, fr[b].h, pp).size());
        }
        if (timed) lat_sum += std::chrono::duration<double, std::micro>(clk::now() - fr[b].t0).count();
    };

    std::FILE* of = std::fopen(out_path.c_str(), "w");
    if (!of) fail("cannot write " + out_path);
    std::fprintf(of, "source,post,mode,frames,fps,us_per_frame,mean_latency_us,mean_detections,overflow_frames\n");
    for (const char* mode : {"serial", "overlapped"}) {
        const bool ov = std::string(mode) == "overlapped";
        lat_sum = 0;
        dets = 0;
        overflow_frames = 0;
        clk::time_point t_start;
        for (int i = 0; i < total; ++i) {
            if (i == warmup) {
                if (ov) finish((i - 1) % 2, false);  // drain the warmup frame still in flight
                CUDA_CHECK(cudaStreamSynchronize(s));
                lat_sum = 0;
                dets = 0;
                overflow_frames = 0;
                t_start = clk::now();
            }
            const int b = i % 2;
            const bool timed = i >= warmup;
            prepare(i, b);
            launch(b);
            if (!ov) {
                finish(b, timed);
            } else if (i > 0 && i != warmup) {
                finish((i - 1) % 2, i - 1 >= warmup);  // post-process the previous frame while the GPU works
            }
        }
        if (ov) finish((total - 1) % 2, true);
        const double el = std::chrono::duration<double, std::micro>(clk::now() - t_start).count();
        const int timed_frames = total - warmup;
        std::fprintf(of, "%s,%s,%s,%d,%.1f,%.1f,%.1f,%.2f,%ld\n", source.c_str(), post.c_str(), mode, timed_frames,
                     timed_frames / (el * 1e-6), el / timed_frames, lat_sum / timed_frames,
                     static_cast<double>(dets) / timed_frames, overflow_frames);
        std::fprintf(stderr, "%s post=%s %-10s %8.1f frames/s  %7.1f us/frame  latency %7.1f us\n", source.c_str(),
                     post.c_str(), mode,
                     timed_frames / (el * 1e-6), el / timed_frames, lat_sum / timed_frames);
    }
    std::fclose(of);
    return 0;
}
