#include "preprocess.cuh"

namespace edge {

namespace {

// One thread per output pixel (x, y) of the size x size canvas; writes the 3 channel planes.
// Consecutive threads in x write consecutive floats in each plane (coalesced stores).
__global__ void letterbox_kernel(const uint8_t* __restrict__ src, int w, int h, int new_w, int new_h, int left,
                                 int top, float sx, float sy, int size, float* __restrict__ out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= size || y >= size) return;
    const size_t plane = static_cast<size_t>(size) * size;
    const size_t o = static_cast<size_t>(y) * size + x;
    const int xi = x - left, yi = y - top;
    if (xi < 0 || yi < 0 || xi >= new_w || yi >= new_h) {
        const float pad = 114.0f / 255.0f;
        out[o] = pad;
        out[plane + o] = pad;
        out[2 * plane + o] = pad;
        return;
    }
    // Same rules as letterbox_cpu: half-pixel centers, clamp at the borders.
    const float fy = (yi + 0.5f) * sy - 0.5f;
    int y0 = static_cast<int>(floorf(fy));
    float wy = fy - y0;
    if (y0 < 0) { y0 = 0; wy = 0.f; }
    if (y0 >= h - 1) { y0 = h - 1; wy = 0.f; }
    const int y1 = min(y0 + 1, h - 1);
    const float fx = (xi + 0.5f) * sx - 0.5f;
    int x0 = static_cast<int>(floorf(fx));
    float wx = fx - x0;
    if (x0 < 0) { x0 = 0; wx = 0.f; }
    if (x0 >= w - 1) { x0 = w - 1; wx = 0.f; }
    const int x1 = min(x0 + 1, w - 1);
    const uint8_t* p00 = src + (static_cast<size_t>(y0) * w + x0) * 3;
    const uint8_t* p01 = src + (static_cast<size_t>(y0) * w + x1) * 3;
    const uint8_t* p10 = src + (static_cast<size_t>(y1) * w + x0) * 3;
    const uint8_t* p11 = src + (static_cast<size_t>(y1) * w + x1) * 3;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float t = p00[c] + wx * (p01[c] - p00[c]);
        const float b = p10[c] + wx * (p11[c] - p10[c]);
        out[c * plane + o] = rintf(t + wy * (b - t)) / 255.0f;  // same op as the CPU reference
    }
}

}  // namespace

void letterbox_gpu(const uint8_t* d_src, int w, int h, const Letterbox& g, int size, float* d_out,
                   cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid((size + block.x - 1) / block.x, (size + block.y - 1) / block.y);
    letterbox_kernel<<<grid, block, 0, stream>>>(d_src, w, h, g.new_w, g.new_h, g.left, g.top,
                                                 static_cast<float>(w) / g.new_w,
                                                 static_cast<float>(h) / g.new_h, size, d_out);
}

}  // namespace edge
