#include "postprocess.hpp"

#include <algorithm>

namespace edge {

namespace {
struct Box {
    float x1, y1, x2, y2;
};

Box box_of(const Candidate& c) { return {c.cx - c.w / 2, c.cy - c.h / 2, c.cx + c.w / 2, c.cy + c.h / 2}; }

float iou(const Box& a, const Box& b) {
    const float ix = std::max(0.f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
    const float iy = std::max(0.f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
    const float inter = ix * iy;
    const float ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return ua > 0.f ? inter / ua : 0.f;
}
}  // namespace

std::vector<Detection> postprocess(const float* pred, int nc, int na, const Letterbox& g, int ow, int oh,
                                   const PostprocessParams& p) {
    // The head output is class-major (one row of na scores per class): scan each row contiguously
    // (an anchor-major loop strides na * 4 bytes per read and defeats the cache).
    std::vector<Candidate> c;
    for (int k = 0; k < nc; ++k) {
        const float* row = pred + static_cast<size_t>(4 + k) * na;
        for (int a = 0; a < na; ++a)
            if (row[a] > p.conf) c.push_back({row[a], k, a, pred[a], pred[na + a], pred[2 * na + a], pred[3 * na + a], 0});
    }
    return nms_candidates(c, g, ow, oh, p);
}

std::vector<Detection> nms_candidates(std::vector<Candidate>& c, const Letterbox& g, int ow, int oh,
                                      const PostprocessParams& p) {
    // Total order (score desc, class, anchor): the result does not depend on the order candidates
    // arrive in (CPU scan or GPU atomics).
    std::sort(c.begin(), c.end(), [](const Candidate& a, const Candidate& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.cls != b.cls) return a.cls < b.cls;
        return a.anchor < b.anchor;
    });
    if (static_cast<int>(c.size()) > p.max_nms) c.resize(p.max_nms);

    // Class-aware greedy NMS: a box only suppresses boxes of its own class.
    std::vector<Box> boxes(c.size());
    for (size_t i = 0; i < c.size(); ++i) boxes[i] = box_of(c[i]);
    std::vector<char> removed(c.size(), 0);
    std::vector<Detection> out;
    for (size_t i = 0; i < c.size() && static_cast<int>(out.size()) < p.max_det; ++i) {
        if (removed[i]) continue;
        const Box& b = boxes[i];
        Detection d;
        d.x1 = std::clamp((b.x1 - g.left) / g.gain, 0.f, static_cast<float>(ow));
        d.y1 = std::clamp((b.y1 - g.top) / g.gain, 0.f, static_cast<float>(oh));
        d.x2 = std::clamp((b.x2 - g.left) / g.gain, 0.f, static_cast<float>(ow));
        d.y2 = std::clamp((b.y2 - g.top) / g.gain, 0.f, static_cast<float>(oh));
        d.score = c[i].score;
        d.cls = c[i].cls;
        out.push_back(d);
        for (size_t j = i + 1; j < c.size(); ++j)
            if (!removed[j] && c[j].cls == c[i].cls && iou(b, boxes[j]) > p.iou) removed[j] = 1;
    }
    return out;
}

}  // namespace edge
