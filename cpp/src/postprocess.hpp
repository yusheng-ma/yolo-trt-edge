// CPU decode + class-aware NMS for the raw YOLO11 head output, same rules as
// scripts/common.py postprocess (multi-label candidates, torchvision batched_nms semantics).
#pragma once

#include <vector>

#include "image.hpp"

namespace edge {

struct Detection {
    float x1, y1, x2, y2;  // original-image pixels
    float score;
    int cls;               // 0..79 (YOLO class index)
};

struct PostprocessParams {
    float conf = 0.001f;
    float iou = 0.7f;
    int max_det = 300;
    int max_nms = 30000;
};

// pred: (4 + num_classes) x num_anchors, row-major float (cx, cy, w, h, class scores).
std::vector<Detection> postprocess(const float* pred, int num_classes, int num_anchors, const Letterbox& g,
                                   int orig_w, int orig_h, const PostprocessParams& p);

}  // namespace edge
