#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace yolov8 {

constexpr std::size_t box_rows = 4;

struct Detection {
    unsigned class_id;
    float confidence;
    float left;
    float top;
    float width;
    float height;
};

/// `head` is the ONNX export's attribute-major (4 + classes) x anchors output: cx, cy, w, h in network pixels,
/// then one score per class, already through a sigmoid. No objectness row. Kept: best class only, score strictly
/// above its threshold, as Ultralytics' NMS filters. Precondition: head.size() == (4 + thresholds.size()) * anchors.
inline std::vector<Detection> decode(std::span<const float> head, std::size_t anchors, std::span<const float> thresholds)
{
    auto const row = [&](std::size_t index) { return head.subspan(index * anchors, anchors); };
    auto const cx = row(0), cy = row(1), w = row(2), h = row(3);
    std::vector<Detection> detections;
    for (std::size_t anchor = 0; anchor < anchors; ++anchor) {
        std::size_t best = 0;
        for (std::size_t cls = 1; cls < thresholds.size(); ++cls) {
            if (row(box_rows + cls)[anchor] > row(box_rows + best)[anchor]) {
                best = cls;
            }
        }
        auto const score = row(box_rows + best)[anchor];
        if (score > thresholds[best]) {
            detections.push_back({static_cast<unsigned>(best), score, cx[anchor] - w[anchor] / 2, cy[anchor] - h[anchor] / 2, w[anchor], h[anchor]});
        }
    }
    return detections;
}

}
