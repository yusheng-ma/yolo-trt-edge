// Fused GPU preprocessing: letterbox (bilinear resize + pad 114) + /255 + HWC->CHW in one kernel.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

#include "image.hpp"

namespace edge {

// d_src: RGB uint8 HWC (w x h, tightly packed) on the device. d_out: float32 CHW, 3 x size x size,
// e.g. the engine's input buffer. Same sampling rules as letterbox_cpu. Asynchronous on `stream`.
void letterbox_gpu(const uint8_t* d_src, int w, int h, const Letterbox& g, int size, float* d_out,
                   cudaStream_t stream);

}  // namespace edge
