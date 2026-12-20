#include "yolov8_decode.hpp"

#include <atomic>
#include <cstdint>
#include <nvdsinfer_custom_impl.h>

namespace {

std::atomic<std::uint64_t> head_bytes_read{0};

}

/// Bytes of the host copy of the output head this parser has read; nvinfer makes that copy for it on every frame.
extern "C" std::uint64_t yolov8_parser_bytes_read()
{
    return head_bytes_read.load();
}

extern "C" bool NvDsInferParseYoloV8(std::vector<NvDsInferLayerInfo> const& outputLayersInfo, NvDsInferNetworkInfo const&,
                                     NvDsInferParseDetectionParams const& detectionParams,
                                     std::vector<NvDsInferObjectDetectionInfo>& objectList)
{
    auto const classes = detectionParams.numClassesConfigured;
    if (outputLayersInfo.size() != 1 || detectionParams.perClassPreclusterThreshold.size() < classes) {
        return false;
    }
    auto const& head = outputLayersInfo.front();
    auto const& dims = head.inferDims;
    if (head.dataType != FLOAT || dims.numDims != 2 || dims.d[0] != yolov8::box_rows + classes) {
        return false;
    }
    std::span<const float> const values{static_cast<const float*>(head.buffer), dims.numElements};
    head_bytes_read += values.size_bytes();
    std::span<const float> const thresholds{detectionParams.perClassPreclusterThreshold.data(), classes};
    for (auto const& box : yolov8::decode(values, dims.d[1], thresholds)) {
        objectList.push_back({.classId = box.class_id,
                              .left = box.left,
                              .top = box.top,
                              .width = box.width,
                              .height = box.height,
                              .detectionConfidence = box.confidence});
    }
    return true;
}

CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseYoloV8);
