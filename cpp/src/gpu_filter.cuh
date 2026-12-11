// GPU-side reduction of the YOLO head output before the download: keep only (anchor, class) pairs above
// the confidence threshold, as a compact candidate list. NMS stays on the CPU (nms_candidates).
#pragma once

#include <cuda_runtime_api.h>

#include <vector>

#include "postprocess.hpp"

namespace edge {

class GpuFilter {
   public:
    // fast_cap: candidates downloaded with every frame (asynchronously, with the count); more than that
    // triggers a second, synchronous download of the rest (rare at deployment thresholds).
    GpuFilter(int num_classes, int num_anchors, int max_candidates = 30000, int fast_cap = 1024);
    ~GpuFilter();
    GpuFilter(const GpuFilter&) = delete;
    GpuFilter& operator=(const GpuFilter&) = delete;

    // Enqueue: reset count, threshold d_pred (device, float, class-major head output), download count +
    // the first fast_cap candidates into host slot `slot` (0 or 1, for double buffering).
    void enqueue(const float* d_pred, float conf, int slot, cudaStream_t s);
    // After the stream work of `slot` completed: the candidates (downloads the overflow if needed).
    std::vector<Candidate> collect(int slot, cudaStream_t s);
    // Candidates in the last collect() that needed the slow path (for reporting).
    int last_overflow() const { return last_overflow_; }

   private:
    int nc_, na_, max_, fast_;
    Candidate* d_cand_[2] = {nullptr, nullptr};  // per slot, so an overflow download of frame i-1 cannot
    unsigned* d_count_[2] = {nullptr, nullptr};  // race with frame i's filter in an overlapped pipeline
    Candidate* h_cand_[2] = {nullptr, nullptr};
    unsigned* h_count_[2] = {nullptr, nullptr};
    int last_overflow_ = 0;
};

}  // namespace edge
