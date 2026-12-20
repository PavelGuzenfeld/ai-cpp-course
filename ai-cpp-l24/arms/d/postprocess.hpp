#pragma once

#include "yolov8_decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

namespace arm_d {

inline float intersection_over_union(yolov8::Detection const& a, yolov8::Detection const& b)
{
    auto const width = std::min(a.left + a.width, b.left + b.width) - std::max(a.left, b.left);
    auto const height = std::min(a.top + a.height, b.top + b.height) - std::max(a.top, b.top);
    auto const overlap = std::max(width, 0.0f) * std::max(height, 0.0f);
    return overlap / (a.width * a.height + b.width * b.height - overlap);
}

/// Ultralytics' NMS is class-aware and greedy: highest score first, a box goes when its IoU with a kept box of its
/// class is above `iou_limit`, and at most `max_boxes` survive.
inline std::vector<yolov8::Detection> suppress(std::vector<yolov8::Detection> boxes, float iou_limit, std::size_t max_boxes)
{
    std::ranges::stable_sort(boxes, [](auto const& a, auto const& b) { return a.confidence > b.confidence; });
    std::vector<yolov8::Detection> kept;
    for (auto const& box : boxes) {
        if (kept.size() == max_boxes) {
            break;
        }
        auto const overlaps = [&](auto const& other) { return other.class_id == box.class_id && intersection_over_union(other, box) > iou_limit; };
        if (std::ranges::none_of(kept, overlaps)) {
            kept.push_back(box);
        }
    }
    return kept;
}

inline std::size_t softmax_argmax(std::span<const float> logits, std::span<float> scores)
{
    auto const largest = *std::ranges::max_element(logits);
    float total = 0;
    for (std::size_t index = 0; index < logits.size(); ++index) {
        scores[index] = std::exp(logits[index] - largest);
        total += scores[index];
    }
    for (auto& score : scores) {
        score /= total;
    }
    return static_cast<std::size_t>(std::ranges::max_element(scores) - scores.begin());
}

}
