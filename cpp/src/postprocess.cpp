#include "postprocess.hpp"

#include <algorithm>
#include <numeric>

namespace edge {

namespace {
struct Cand {
    float x1, y1, x2, y2, score;
    int cls;
};

float iou(const Cand& a, const Cand& b) {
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
    // (an anchor-major loop strides na * 4 bytes per read and defeats the cache). Same candidates.
    std::vector<Cand> c;
    for (int k = 0; k < nc; ++k) {
        const float* row = pred + static_cast<size_t>(4 + k) * na;
        for (int a = 0; a < na; ++a) {
            if (row[a] > p.conf) {
                const float cx = pred[a], cy = pred[na + a], w = pred[2 * na + a], h = pred[3 * na + a];
                c.push_back({cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, row[a], k});
            }
        }
    }
    // score-descending order (stable, like a sort of the candidates by score); keep the top max_nms
    std::stable_sort(c.begin(), c.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
    if (static_cast<int>(c.size()) > p.max_nms) c.resize(p.max_nms);

    // Class-aware greedy NMS: a box only suppresses boxes of its own class.
    std::vector<char> removed(c.size(), 0);
    std::vector<Detection> out;
    for (size_t i = 0; i < c.size() && static_cast<int>(out.size()) < p.max_det; ++i) {
        if (removed[i]) continue;
        const Cand& b = c[i];
        Detection d;
        d.x1 = std::clamp((b.x1 - g.left) / g.gain, 0.f, static_cast<float>(ow));
        d.y1 = std::clamp((b.y1 - g.top) / g.gain, 0.f, static_cast<float>(oh));
        d.x2 = std::clamp((b.x2 - g.left) / g.gain, 0.f, static_cast<float>(ow));
        d.y2 = std::clamp((b.y2 - g.top) / g.gain, 0.f, static_cast<float>(oh));
        d.score = b.score;
        d.cls = b.cls;
        out.push_back(d);
        for (size_t j = i + 1; j < c.size(); ++j)
            if (!removed[j] && c[j].cls == b.cls && iou(b, c[j]) > p.iou) removed[j] = 1;
    }
    return out;
}

}  // namespace edge
