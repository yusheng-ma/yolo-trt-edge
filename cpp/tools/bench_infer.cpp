// bench_infer: network-only latency of a TensorRT engine, plain stream launches vs. a CUDA graph.
//
//   bench_infer --engine <file.engine> --out <per_iter.csv> [--warmup 200] [--iters 1000]
//
// Same scope as scripts/run_benchmark.py (input already on the GPU, no pre/post-processing).
//   stream: enqueueV3 every iteration (CPU launches each kernel)
//   graph : enqueueV3 captured once into a CUDA graph, then cudaGraphLaunch every iteration
// Each iteration is timed with a CUDA event pair and synchronized (batch-1 real-time case).
// Output CSV: mode,iter,us
#include <cstdio>
#include <string>
#include <vector>

#include "trt_engine.hpp"

using namespace edge;

namespace {
template <class F>
void run(const char* mode, F&& step, int warmup, int iters, cudaStream_t s, std::FILE* of) {
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < warmup; ++i) step();
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<float> us(iters);
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaEventRecord(e0, s));
        step();
        CUDA_CHECK(cudaEventRecord(e1, s));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        us[i] = ms * 1000.f;
    }
    for (int i = 0; i < iters; ++i) std::fprintf(of, "%s,%d,%.3f\n", mode, i, us[i]);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}
}  // namespace

int main(int argc, char** argv) {
    std::string engine_path, out_path;
    int warmup = 200, iters = 1000;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) fail("missing value for " + a);
            return argv[++i];
        };
        if (a == "--engine") engine_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--warmup") warmup = std::stoi(next());
        else if (a == "--iters") iters = std::stoi(next());
        else fail("unknown argument " + a);
    }
    if (engine_path.empty() || out_path.empty()) fail("usage: bench_infer --engine E --out O [--warmup --iters]");

    TrtEngine eng(engine_path);
    CUDA_CHECK(cudaMemset(eng.input().device, 0, eng.input().bytes));  // timing does not depend on values
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::FILE* of = std::fopen(out_path.c_str(), "w");
    if (!of) fail("cannot write " + out_path);
    std::fprintf(of, "mode,iter,us\n");

    run("stream", [&] { eng.enqueue(s); }, warmup, iters, s, of);

    // TensorRT needs one enqueue outside capture first (lazy init), done by the warmup above.
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    eng.enqueue(s);
    CUDA_CHECK(cudaStreamEndCapture(s, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &n_nodes));
    run("graph", [&] { CUDA_CHECK(cudaGraphLaunch(exec, s)); }, warmup, iters, s, of);

    std::fclose(of);
    std::fprintf(stderr, "wrote %s (graph nodes: %zu)\n", out_path.c_str(), n_nodes);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(s);
    return 0;
}
