// bench_pipeline: frames per second of the C++ pipeline, serial vs. CPU/GPU overlapped, batch 1 or a batch-B
// engine (B camera streams processed together).
//
//   bench_pipeline --engine <file.engine> --list <images.txt> --out <summary.csv> [--n 500] [--warmup 20]
//                  [--source raw|jpeg] [--post cpu|gpu]
//
// source raw : frames are decoded to RGB before timing (a camera gets raw frames from the ISP); the
//              CPU stage per frame is a copy into pinned memory.
// source jpeg: the CPU stage includes stb_image JPEG decode.
// batch B    : taken from the engine's input shape. B consecutive frames form one batch (as if B cameras
//              delivered a frame each); each is uploaded and letterboxed into its slot, one network run,
//              post-processing per frame. A frame's latency is its batch's latency.
// serial     : CPU stage -> GPU (upload, fused letterbox, network from a CUDA graph, output download)
//              -> wait -> CPU decode + NMS (conf 0.25), one batch at a time.
// overlapped : double-buffered pinned input / output; while the GPU works on batch i, the CPU
//              post-processes batch i-1 and prepares batch i+1. One stream, so GPU work stays in order.
// post cpu  : download the full head output (2.8 MB per frame) and scan it on the CPU.
// post gpu  : threshold on the GPU (gpu_filter), download count + up to 1024 candidates per frame; NMS on the CPU.
// Reports frames/s over the timed batches (std::chrono around the whole loop) and the mean per-frame latency
// (CPU stage start of the batch -> post-processing of the batch done).
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "gpu_filter.cuh"
#include "image.hpp"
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

    TrtEngine eng(engine_path);
    const Tensor& in = eng.input();
    const Tensor& out = eng.output();
    if (out.dtype != nvinfer1::DataType::kFLOAT) fail("expected a float32 head output");
    const int B = static_cast<int>(in.dims.d[0]);
    const int size = static_cast<int>(in.dims.d[2]);
    const int nc = static_cast<int>(out.dims.d[1]) - 4, na = static_cast<int>(out.dims.d[2]);
    const size_t in_slot = 3 * static_cast<size_t>(size) * size, out_slot = out.count / B;

    // Whole batches only: warmup and timed frame counts are rounded up to multiples of B.
    const int warm_batches = (warmup + B - 1) / B, timed_batches = (n + B - 1) / B;
    const int total = (warm_batches + timed_batches) * B;
    std::vector<std::string> paths;
    {
        std::ifstream lf(list_path);
        std::string line;
        while (std::getline(lf, line) && static_cast<int>(paths.size()) < total) {
            std::istringstream ss(line);
            long id;
            std::string p;
            if (ss >> id >> p) paths.push_back(p);
        }
    }
    if (static_cast<int>(paths.size()) < total) fail("list has fewer images than warmup + n (rounded to batches)");
    std::vector<Image> raw;
    if (source == "raw")
        for (const auto& p : paths) raw.push_back(load_rgb(p));

    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const size_t max_img = 1024 * 1024 * 3;  // COCO images are <= 640 x 640
    uint8_t* h_src[2];
    float* h_out[2];
    cudaEvent_t done[2];
    for (int b = 0; b < 2; ++b) {
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&h_src[b]), max_img * B));
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&h_out[b]), out.bytes));
        CUDA_CHECK(cudaEventCreateWithFlags(&done[b], cudaEventDisableTiming));
    }
    uint8_t* d_src;
    CUDA_CHECK(cudaMalloc(&d_src, max_img * B));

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
    std::vector<std::unique_ptr<GpuFilter>> filters;  // one per batch slot, each double-buffered
    if (post == "gpu")
        for (int k = 0; k < B; ++k) filters.push_back(std::make_unique<GpuFilter>(nc, na, pp.max_nms));
    long overflow_frames = 0;
    struct Frame {
        int w = 0, h = 0;
        Letterbox g{};
    };
    struct Batch {
        std::vector<Frame> f;
        clk::time_point t0;
    } bt[2];
    bt[0].f.resize(B);
    bt[1].f.resize(B);

    // CPU stage: frames [i*B, (i+1)*B) into pinned buffer b
    auto prepare = [&](int i, int b) {
        bt[b].t0 = clk::now();
        for (int k = 0; k < B; ++k) {
            Image tmp;
            const Image* im;
            if (source == "raw") {
                im = &raw[i * B + k];
            } else {
                tmp = load_rgb(paths[i * B + k]);
                im = &tmp;
            }
            if (im->rgb.size() > max_img) fail("image too large");
            std::memcpy(h_src[b] + k * max_img, im->rgb.data(), im->rgb.size());
            bt[b].f[k] = {im->w, im->h, letterbox_geometry(im->w, im->h, size)};
        }
    };
    // GPU stage, asynchronous on one stream
    auto launch = [&](int b) {
        for (int k = 0; k < B; ++k) {
            const Frame& f = bt[b].f[k];
            CUDA_CHECK(cudaMemcpyAsync(d_src + k * max_img, h_src[b] + k * max_img, static_cast<size_t>(f.w) * f.h * 3,
                                       cudaMemcpyHostToDevice, s));
            letterbox_gpu(d_src + k * max_img, f.w, f.h, f.g, size, static_cast<float*>(in.device) + k * in_slot, s);
        }
        CUDA_CHECK(cudaGraphLaunch(exec, s));
        if (post == "gpu")
            for (int k = 0; k < B; ++k)
                filters[k]->enqueue(static_cast<const float*>(out.device) + k * out_slot, pp.conf, b, s);
        else
            CUDA_CHECK(cudaMemcpyAsync(h_out[b], out.device, out.bytes, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaEventRecord(done[b], s));
    };
    double lat_sum = 0;
    long dets = 0;
    auto finish = [&](int b, bool timed) {
        CUDA_CHECK(cudaEventSynchronize(done[b]));
        for (int k = 0; k < B; ++k) {
            const Frame& f = bt[b].f[k];
            if (post == "gpu") {
                std::vector<Candidate> c = filters[k]->collect(b, s);
                overflow_frames += filters[k]->last_overflow() > 0;
                dets += static_cast<long>(nms_candidates(c, f.g, f.w, f.h, pp).size());
            } else {
                dets += static_cast<long>(postprocess(h_out[b] + k * out_slot, nc, na, f.g, f.w, f.h, pp).size());
            }
        }
        if (timed) lat_sum += std::chrono::duration<double, std::micro>(clk::now() - bt[b].t0).count();
    };

    std::FILE* of = std::fopen(out_path.c_str(), "w");
    if (!of) fail("cannot write " + out_path);
    std::fprintf(of, "source,post,batch,mode,frames,fps,us_per_frame,mean_latency_us,mean_detections,overflow_frames\n");
    const int nb = warm_batches + timed_batches;
    for (const char* mode : {"serial", "overlapped"}) {
        const bool ov = std::string(mode) == "overlapped";
        lat_sum = 0;
        dets = 0;
        overflow_frames = 0;
        clk::time_point t_start;
        for (int i = 0; i < nb; ++i) {
            if (i == warm_batches) {
                if (ov) finish((i - 1) % 2, false);  // drain the warmup batch still in flight
                CUDA_CHECK(cudaStreamSynchronize(s));
                lat_sum = 0;
                dets = 0;
                overflow_frames = 0;
                t_start = clk::now();
            }
            const int b = i % 2;
            prepare(i, b);
            launch(b);
            if (!ov) {
                finish(b, i >= warm_batches);
            } else if (i > 0 && i != warm_batches) {
                finish((i - 1) % 2, i - 1 >= warm_batches);  // post-process the previous batch while the GPU works
            }
        }
        if (ov) finish((nb - 1) % 2, true);
        const double el = std::chrono::duration<double, std::micro>(clk::now() - t_start).count();
        const int frames = timed_batches * B;
        std::fprintf(of, "%s,%s,%d,%s,%d,%.1f,%.1f,%.1f,%.2f,%ld\n", source.c_str(), post.c_str(), B, mode, frames,
                     frames / (el * 1e-6), el / frames, lat_sum / timed_batches, static_cast<double>(dets) / frames,
                     overflow_frames);
        std::fprintf(stderr, "%s post=%s b%d %-10s %8.1f frames/s  %7.1f us/frame  latency %8.1f us\n",
                     source.c_str(), post.c_str(), B, mode, frames / (el * 1e-6), el / frames, lat_sum / timed_batches);
    }
    std::fclose(of);
    return 0;
}
