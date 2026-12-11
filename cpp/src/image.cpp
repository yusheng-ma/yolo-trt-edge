#include "image.hpp"

#include <algorithm>
#include <cmath>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#include "stb_image.h"

#include "trt_engine.hpp"  // fail()

namespace edge {

Image load_rgb(const std::string& path) {
    int w, h, c;
    uint8_t* p = stbi_load(path.c_str(), &w, &h, &c, 3);  // grayscale JPEGs are expanded to 3 channels
    if (!p) fail("cannot decode " + path + ": " + stbi_failure_reason());
    Image img;
    img.w = w;
    img.h = h;
    img.rgb.assign(p, p + static_cast<size_t>(w) * h * 3);
    stbi_image_free(p);
    return img;
}

Letterbox letterbox_geometry(int w, int h, int size) {
    Letterbox g;
    // Python: r = min(size / h, size / w); new = int(round(w * r)) -- double math, round half to even
    // (std::nearbyint in the default rounding mode).
    const double r = std::min(static_cast<double>(size) / h, static_cast<double>(size) / w);
    g.gain = static_cast<float>(r);
    g.new_w = static_cast<int>(std::nearbyint(w * r));
    g.new_h = static_cast<int>(std::nearbyint(h * r));
    double dw = (size - g.new_w) / 2.0, dh = (size - g.new_h) / 2.0;
    g.left = static_cast<int>(std::nearbyint(dw - 0.1));
    g.top = static_cast<int>(std::nearbyint(dh - 0.1));
    return g;
}

void letterbox_cpu(const Image& img, int size, const Letterbox& g, float* chw) {
    const float pad = 114.0f / 255.0f;
    std::fill(chw, chw + 3 * static_cast<size_t>(size) * size, pad);
    const double sx = static_cast<double>(img.w) / g.new_w, sy = static_cast<double>(img.h) / g.new_h;
    const size_t plane = static_cast<size_t>(size) * size;
    for (int y = 0; y < g.new_h; ++y) {
        double fy = (y + 0.5) * sy - 0.5;
        int y0 = static_cast<int>(std::floor(fy));
        float wy = static_cast<float>(fy - y0);
        if (y0 < 0) { y0 = 0; wy = 0.f; }
        if (y0 >= img.h - 1) { y0 = img.h - 1; wy = 0.f; }
        const int y1 = std::min(y0 + 1, img.h - 1);
        for (int x = 0; x < g.new_w; ++x) {
            double fx = (x + 0.5) * sx - 0.5;
            int x0 = static_cast<int>(std::floor(fx));
            float wx = static_cast<float>(fx - x0);
            if (x0 < 0) { x0 = 0; wx = 0.f; }
            if (x0 >= img.w - 1) { x0 = img.w - 1; wx = 0.f; }
            const int x1 = std::min(x0 + 1, img.w - 1);
            const uint8_t* p00 = &img.rgb[(static_cast<size_t>(y0) * img.w + x0) * 3];
            const uint8_t* p01 = &img.rgb[(static_cast<size_t>(y0) * img.w + x1) * 3];
            const uint8_t* p10 = &img.rgb[(static_cast<size_t>(y1) * img.w + x0) * 3];
            const uint8_t* p11 = &img.rgb[(static_cast<size_t>(y1) * img.w + x1) * 3];
            const size_t o = static_cast<size_t>(y + g.top) * size + (x + g.left);
            for (int c = 0; c < 3; ++c) {
                float top = p00[c] + wx * (p01[c] - p00[c]);
                float bot = p10[c] + wx * (p11[c] - p10[c]);
                float v = std::nearbyint(top + wy * (bot - top));  // resized image is uint8 in the reference
                chw[c * plane + o] = v / 255.0f;
            }
        }
    }
}

}  // namespace edge
