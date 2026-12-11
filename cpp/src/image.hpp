// Image loading (stb_image) and the CPU reference letterbox.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace edge {

struct Image {
    int w = 0, h = 0;               // 3 channels, RGB, interleaved (HWC), uint8
    std::vector<uint8_t> rgb;
};

Image load_rgb(const std::string& path);

// Letterbox geometry, same rules as scripts/common.py letterbox (Ultralytics LetterBox).
struct Letterbox {
    int new_w, new_h;  // resized image size inside the canvas
    int left, top;     // padding before the image
    float gain;        // resize ratio
};
Letterbox letterbox_geometry(int w, int h, int size);

// CPU reference: bilinear resize (half-pixel centers, like cv2 INTER_LINEAR; float weights,
// so not bit-exact with OpenCV's fixed-point path), pad 114, RGB, /255, HWC -> CHW float32.
void letterbox_cpu(const Image& img, int size, const Letterbox& g, float* chw_out);

}  // namespace edge
