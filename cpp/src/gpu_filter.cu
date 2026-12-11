#include "gpu_filter.cuh"

#include <algorithm>

#include "trt_engine.hpp"  // CUDA_CHECK

namespace edge {

namespace {
// One thread per score, in memory order of the class-major head output (coalesced reads).
__global__ void filter_kernel(const float* __restrict__ pred, int nc, int na, float conf, Candidate* __restrict__ out,
                              int cap, unsigned* __restrict__ count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nc * na) return;
    const int k = i / na, a = i - k * na;
    const float s = pred[static_cast<size_t>(4 + k) * na + a];
    if (s <= conf) return;
    const unsigned slot = atomicAdd(count, 1u);
    if (slot < static_cast<unsigned>(cap))
        out[slot] = {s, k, a, pred[a], pred[na + a], pred[2 * na + a], pred[3 * na + a], 0};
}
}  // namespace

GpuFilter::GpuFilter(int nc, int na, int max_candidates, int fast_cap)
    : nc_(nc), na_(na), max_(max_candidates), fast_(std::min(fast_cap, max_candidates)) {
    for (int b = 0; b < 2; ++b) {
        CUDA_CHECK(cudaMalloc(&d_cand_[b], sizeof(Candidate) * max_));
        CUDA_CHECK(cudaMalloc(&d_count_[b], sizeof(unsigned)));
        CUDA_CHECK(cudaMallocHost(&h_cand_[b], sizeof(Candidate) * max_));
        CUDA_CHECK(cudaMallocHost(&h_count_[b], sizeof(unsigned)));
    }
}

GpuFilter::~GpuFilter() {
    for (int b = 0; b < 2; ++b) {
        cudaFree(d_cand_[b]);
        cudaFree(d_count_[b]);
        cudaFreeHost(h_cand_[b]);
        cudaFreeHost(h_count_[b]);
    }
}

void GpuFilter::enqueue(const float* d_pred, float conf, int slot, cudaStream_t s) {
    CUDA_CHECK(cudaMemsetAsync(d_count_[slot], 0, sizeof(unsigned), s));
    const int n = nc_ * na_, block = 256;
    filter_kernel<<<(n + block - 1) / block, block, 0, s>>>(d_pred, nc_, na_, conf, d_cand_[slot], max_,
                                                            d_count_[slot]);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(h_count_[slot], d_count_[slot], sizeof(unsigned), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(h_cand_[slot], d_cand_[slot], sizeof(Candidate) * fast_, cudaMemcpyDeviceToHost,
                               s));
}

std::vector<Candidate> GpuFilter::collect(int slot, cudaStream_t s) {
    const int n = std::min<int>(*h_count_[slot], max_);
    last_overflow_ = 0;
    if (n > fast_) {
        // Slot buffers are reused two frames later, after this collect(): no race with the frame in flight.
        last_overflow_ = n - fast_;
        CUDA_CHECK(cudaMemcpyAsync(h_cand_[slot] + fast_, d_cand_[slot] + fast_, sizeof(Candidate) * (n - fast_),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
    return std::vector<Candidate>(h_cand_[slot], h_cand_[slot] + n);
}

}  // namespace edge
