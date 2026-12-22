#include "arm_d.hpp"
#include "kernels.hpp"
#include "postprocess.hpp"

#include <NvInfer.h>
#include <cuda.h>
#include <cudaEGL.h>
#include <cuda_runtime_api.h>
#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <nvbufsurface.h>
#include <vpi/Array.h>
#include <vpi/Image.h>
#include <vpi/Pyramid.h>
#include <vpi/Status.h>
#include <vpi/Stream.h>
#include <vpi/algo/GaussianPyramid.h>
#include <vpi/algo/OpticalFlowPyrLK.h>

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

namespace {

using arm_d::Engine;
using arm_d::SlotIndex;

constexpr int frame_width = 1920;
constexpr int frame_height = 1080;
constexpr std::size_t frame_bytes = frame_width * frame_height * 3 / 2;
constexpr int yolo_input = 640;
constexpr int resnet_input = 224;
constexpr std::size_t yolo_anchors = 8400;
constexpr std::size_t yolo_classes = 80;
constexpr std::size_t resnet_classes = 1000;
constexpr float yolo_confidence = 0.25f;
constexpr float yolo_iou = 0.7f;
constexpr std::size_t yolo_max_boxes = 300;
constexpr int resnet_dla_core = 0;
constexpr int pyramid_levels = 4;
constexpr int grid_columns = 40;
constexpr int grid_rows = 25;
constexpr int max_empty_pulls = 10;
constexpr float imagenet_mean[3] = {0.485f, 0.456f, 0.406f};
constexpr float imagenet_std[3] = {0.229f, 0.224f, 0.225f};

void check(cudaError_t status, char const* what)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

void check(CUresult status, char const* what)
{
    if (status != CUDA_SUCCESS) {
        char const* name = "unknown";
        cuGetErrorName(status, &name);
        throw std::runtime_error(std::string(what) + ": " + name);
    }
}

void check(VPIStatus status, char const* what)
{
    if (status != VPI_SUCCESS) {
        char message[VPI_MAX_STATUS_MESSAGE_LENGTH];
        vpiGetLastStatusMessage(message, sizeof message);
        throw std::runtime_error(std::string(what) + ": " + vpiStatusGetName(status) + " " + message);
    }
}

std::string environment(char const* name)
{
    auto const* value = std::getenv(name);
    if (!value || !*value) {
        throw std::runtime_error(std::string(name) + " is not set");
    }
    return value;
}

template <typename T>
struct Mapped {
    T* host = nullptr;
    T* device = nullptr;
};

template <typename T>
Mapped<T> allocate_mapped(std::size_t count)
{
    Mapped<T> mapped;
    check(cudaHostAlloc(reinterpret_cast<void**>(&mapped.host), count * sizeof(T), cudaHostAllocMapped), "cudaHostAlloc");
    check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped.device), mapped.host, 0), "cudaHostGetDevicePointer");
    return mapped;
}

class Logger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, char const* message) noexcept override
    {
        if (severity <= Severity::kWARNING) {
            std::cerr << "TensorRT: " << message << '\n';
        }
    }
};

/// Called as arm B calls it: DLA core chosen on the runtime before deserialising, FP32 input and output, one context.
class TensorRtEngine {
public:
    TensorRtEngine(Logger& logger, std::string const& path, std::optional<int> dla_core, std::vector<std::int64_t> input_shape,
              std::vector<std::int64_t> output_shape)
        : runtime_(nvinfer1::createInferRuntime(logger))
    {
        if (dla_core) {
            runtime_->setDLACore(*dla_core);
        }
        std::ifstream file(path, std::ios::binary);
        std::vector<char> const blob{std::istreambuf_iterator<char>(file), {}};
        engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
        if (!engine_) {
            throw std::runtime_error("cannot deserialise " + path);
        }
        context_.reset(engine_->createExecutionContext());
        for (int index = 0; index < engine_->getNbIOTensors(); ++index) {
            char const* name = engine_->getIOTensorName(index);
            (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT ? input_ : output_) = name;
        }
        if (input_.empty() || output_.empty() || engine_->getNbIOTensors() != 2) {
            throw std::runtime_error(path + ": expected one input and one output tensor");
        }
        nvinfer1::Dims dims{};
        dims.nbDims = static_cast<std::int32_t>(input_shape.size());
        std::ranges::copy(input_shape, dims.d);
        if (!context_->setInputShape(input_.c_str(), dims)) {
            throw std::runtime_error(path + ": input " + input_ + " does not take the expected shape");
        }
        require(input_, input_shape, path);
        require(output_, output_shape, path);
    }

    void run(float const* input, float* output, cudaStream_t stream)
    {
        context_->setTensorAddress(input_.c_str(), const_cast<float*>(input));
        context_->setTensorAddress(output_.c_str(), output);
        if (!context_->enqueueV3(stream)) {
            throw std::runtime_error("enqueueV3 failed");
        }
        check(cudaStreamSynchronize(stream), "engine sync");
    }

private:
    void require(std::string const& name, std::vector<std::int64_t> const& shape, std::string const& path) const
    {
        auto const dims = context_->getTensorShape(name.c_str());
        std::vector<std::int64_t> const actual(dims.d, dims.d + std::max(dims.nbDims, 0));
        if (engine_->getTensorDataType(name.c_str()) != nvinfer1::DataType::kFLOAT || actual != shape) {
            throw std::runtime_error(path + ": tensor " + name + " is not FP32 of the expected shape");
        }
    }

    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    std::string input_, output_;
};

/// nvv4l2decoder hands out block-linear NVMM surfaces. They reach CUDA through an EGL image, and one cuMemcpy2D
/// moves each NV12 plane into the pinned slot: the ingest copy. The clip loops by a flushing seek at end of stream.
class Decoder {
public:
    explicit Decoder(std::string const& clip)
    {
        gst_init(nullptr, nullptr);
        GError* error = nullptr;
        pipeline_ = gst_parse_launch(
            "filesrc name=source ! qtdemux ! h264parse ! nvv4l2decoder ! video/x-raw(memory:NVMM),format=NV12 ! "
            "appsink name=sink sync=false max-buffers=4 drop=false",
            &error);
        if (!pipeline_) {
            throw std::runtime_error(std::string("pipeline: ") + (error ? error->message : "unknown"));
        }
        auto* source = gst_bin_get_by_name(GST_BIN(pipeline_), "source");
        g_object_set(source, "location", clip.c_str(), nullptr);
        gst_object_unref(source);
        sink_ = GST_APP_SINK(gst_bin_get_by_name(GST_BIN(pipeline_), "sink"));
        bus_ = gst_element_get_bus(pipeline_);
        if (gst_element_set_state(pipeline_, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
            throw std::runtime_error("decoder pipeline refused to start");
        }
    }

    ~Decoder()
    {
        gst_element_set_state(pipeline_, GST_STATE_NULL);
        gst_object_unref(bus_);
        gst_object_unref(sink_);
        gst_object_unref(pipeline_);
    }

    std::size_t read_into(std::span<std::byte> slot)
    {
        check(cudaSetDevice(0), "cudaSetDevice");
        auto* sample = next_sample();
        auto* buffer = gst_sample_get_buffer(sample);
        GstMapInfo map;
        if (!gst_buffer_map(buffer, &map, GST_MAP_READ)) {
            gst_sample_unref(sample);
            throw std::runtime_error("cannot map the decoded buffer");
        }
        try {
            copy_surface(*reinterpret_cast<NvBufSurface*>(map.data), slot);
        } catch (...) {
            gst_buffer_unmap(buffer, &map);
            gst_sample_unref(sample);
            throw;
        }
        gst_buffer_unmap(buffer, &map);
        gst_sample_unref(sample);
        return frame_bytes;
    }

private:
    GstSample* next_sample()
    {
        for (int empty_pulls = 0; empty_pulls < max_empty_pulls; ++empty_pulls) {
            if (auto* sample = gst_app_sink_try_pull_sample(sink_, GST_SECOND)) {
                return sample;
            }
            if (auto* message = gst_bus_pop_filtered(bus_, GST_MESSAGE_ERROR)) {
                GError* error = nullptr;
                gst_message_parse_error(message, &error, nullptr);
                std::string const text = error ? error->message : "unknown";
                g_clear_error(&error);
                gst_message_unref(message);
                throw std::runtime_error("decoder: " + text);
            }
            if (gst_app_sink_is_eos(sink_) &&
                !gst_element_seek_simple(pipeline_, GST_FORMAT_TIME, GstSeekFlags(GST_SEEK_FLAG_FLUSH | GST_SEEK_FLAG_KEY_UNIT), 0)) {
                throw std::runtime_error("decoder: seek back to the start failed");
            }
        }
        throw std::runtime_error("decoder: no frame for " + std::to_string(max_empty_pulls) + " pulls of 1 s");
    }

    static void copy_surface(NvBufSurface& surface, std::span<std::byte> slot)
    {
        auto const& params = surface.surfaceList[0];
        if (params.width != frame_width || params.height != frame_height || slot.size() != frame_bytes) {
            throw std::runtime_error("decoded frame is not 1920x1080 NV12");
        }
        if (NvBufSurfaceMapEglImage(&surface, 0) != 0) {
            throw std::runtime_error("NvBufSurfaceMapEglImage failed");
        }
        CUgraphicsResource resource = nullptr;
        try {
            check(cuGraphicsEGLRegisterImage(&resource, static_cast<EGLImageKHR>(params.mappedAddr.eglImage), CU_GRAPHICS_MAP_RESOURCE_FLAGS_NONE),
                  "cuGraphicsEGLRegisterImage");
            CUeglFrame frame;
            check(cuGraphicsResourceGetMappedEglFrame(&frame, resource, 0, 0), "cuGraphicsResourceGetMappedEglFrame");
            void* destination = nullptr;
            check(cudaHostGetDevicePointer(&destination, slot.data(), 0), "cudaHostGetDevicePointer");
            for (unsigned plane = 0; plane < 2; ++plane) {
                CUDA_MEMCPY2D copy{};
                if (frame.frameType == CU_EGL_FRAME_TYPE_ARRAY) {
                    copy.srcMemoryType = CU_MEMORYTYPE_ARRAY;
                    copy.srcArray = frame.frame.pArray[plane];
                } else {
                    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
                    copy.srcDevice = reinterpret_cast<CUdeviceptr>(frame.frame.pPitch[plane]);
                    copy.srcPitch = frame.pitch;
                }
                copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
                copy.dstDevice = reinterpret_cast<CUdeviceptr>(destination) + (plane ? frame_width * frame_height : 0);
                copy.dstPitch = frame_width;
                copy.WidthInBytes = frame_width;
                copy.Height = plane ? frame_height / 2 : frame_height;
                check(cuMemcpy2D(&copy), "cuMemcpy2D");
            }
        } catch (...) {
            if (resource) {
                cuGraphicsUnregisterResource(resource);
            }
            NvBufSurfaceUnMapEglImage(&surface, 0);
            throw;
        }
        cuGraphicsUnregisterResource(resource);
        NvBufSurfaceUnMapEglImage(&surface, 0);
    }

    GstElement* pipeline_ = nullptr;
    GstAppSink* sink_ = nullptr;
    GstBus* bus_ = nullptr;
};

/// VPI pyramidal LK as stage_probe.cpp times it. On CUDA each slot's luma plane is wrapped in place; PVA cannot wrap
/// CUDA pointers, so each frame's luma is copied into one U8 image, a copy counted after ingest. The previous pyramid is kept.
class Flow {
public:
    Flow(Engine engine, arm_d::CopyCounter& copies)
        : backend_(engine == Engine::pva ? VPI_BACKEND_PVA : VPI_BACKEND_CUDA), copies_(copies)
    {
        check(vpiStreamCreate(backend_, &stream_), "vpi stream");
        for (auto* pyramid : {&previous_, &current_}) {
            check(vpiPyramidCreate(frame_width, frame_height, VPI_IMAGE_FORMAT_U8, pyramid_levels, 0.5f, backend_, pyramid), "pyramid");
        }
        constexpr int points = grid_rows * grid_columns;
        check(vpiArrayCreate(points, VPI_ARRAY_TYPE_KEYPOINT_F32, 0, &grid_), "grid");
        check(vpiArrayCreate(points, VPI_ARRAY_TYPE_KEYPOINT_F32, 0, &tracked_), "tracked");
        check(vpiArrayCreate(points, VPI_ARRAY_TYPE_U8, 0, &status_), "status");
        check(vpiCreateOpticalFlowPyrLK(backend_, frame_width, frame_height, VPI_IMAGE_FORMAT_U8, pyramid_levels, 0.5f, &payload_), "lk");
        check(vpiInitOpticalFlowPyrLKParams(backend_, &params_), "lk params");
        if (backend_ == VPI_BACKEND_PVA) {
            params_.windowDimension = arm_d::pva_flow_window;
            check(vpiImageCreate(frame_width, frame_height, VPI_IMAGE_FORMAT_U8, VPI_BACKEND_PVA | VPI_BACKEND_CPU, &staging_), "staging");
        }
        fill_grid();
    }

    void wrap(std::vector<unsigned char*> const& luma)
    {
        for (auto* plane : luma) {
            VPIImageData data{};
            data.bufferType = VPI_IMAGE_BUFFER_CUDA_PITCH_LINEAR;
            data.buffer.pitch.format = VPI_IMAGE_FORMAT_U8;
            data.buffer.pitch.numPlanes = 1;
            data.buffer.pitch.planes[0].pixelType = VPI_PIXEL_TYPE_U8;
            data.buffer.pitch.planes[0].width = frame_width;
            data.buffer.pitch.planes[0].height = frame_height;
            data.buffer.pitch.planes[0].pitchBytes = frame_width;
            data.buffer.pitch.planes[0].data = plane;
            check(vpiImageCreateWrapper(&data, nullptr, VPI_BACKEND_CUDA, &images_.emplace_back()), "wrap luma");
        }
    }

    void operator()(SlotIndex slot, std::byte const* luma)
    {
        auto const source = backend_ == VPI_BACKEND_PVA ? stage(luma) : images_[slot];
        check(vpiSubmitGaussianPyramidGenerator(stream_, backend_, source, current_, VPI_BORDER_CLAMP), "pyramid");
        if (primed_) {
            check(vpiSubmitOpticalFlowPyrLK(stream_, backend_, payload_, previous_, current_, grid_, tracked_, status_, &params_), "lk");
        }
        check(vpiStreamSync(stream_), "flow sync");
        std::swap(previous_, current_);
        primed_ = true;
    }

private:
    VPIImage stage(std::byte const* luma)
    {
        VPIImageData data;
        check(vpiImageLockData(staging_, VPI_LOCK_WRITE, VPI_IMAGE_BUFFER_HOST_PITCH_LINEAR, &data), "lock staging");
        auto& plane = data.buffer.pitch.planes[0];
        for (int row = 0; row < frame_height; ++row) {
            std::memcpy(static_cast<unsigned char*>(plane.data) + row * plane.pitchBytes, luma + row * frame_width, frame_width);
        }
        check(vpiImageUnlock(staging_), "unlock staging");
        copies_.after_ingest(frame_width * frame_height);
        return staging_;
    }

    void fill_grid()
    {
        VPIArrayData data;
        check(vpiArrayLockData(grid_, VPI_LOCK_WRITE, VPI_ARRAY_BUFFER_HOST_AOS, &data), "lock grid");
        auto* points = static_cast<VPIKeypointF32*>(data.buffer.aos.data);
        for (int row = 0; row < grid_rows; ++row) {
            for (int column = 0; column < grid_columns; ++column) {
                points[row * grid_columns + column] = {
                    column * (frame_width - 1.0f) / (grid_columns - 1),
                    row * (frame_height - 1.0f) / (grid_rows - 1),
                };
            }
        }
        *data.buffer.aos.sizePointer = grid_rows * grid_columns;
        check(vpiArrayUnlock(grid_), "unlock grid");
    }

    VPIBackend backend_;
    arm_d::CopyCounter& copies_;
    VPIStream stream_ = nullptr;
    VPIImage staging_ = nullptr;
    VPIPyramid previous_ = nullptr, current_ = nullptr;
    VPIArray grid_ = nullptr, tracked_ = nullptr, status_ = nullptr;
    VPIPayload payload_ = nullptr;
    VPIOpticalFlowPyrLKParams params_{};
    std::vector<VPIImage> images_;
    bool primed_ = false;
};

/// Everything a slot index names: the NV12 frame in mapped pinned memory, the two engine inputs on the device, and
/// the two engine outputs in mapped pinned memory that the CPU lane reads in place.
struct Slots {
    std::vector<Mapped<std::byte>> frames;
    std::vector<float*> yolo_inputs, resnet_inputs;
    std::vector<Mapped<float>> yolo_heads, resnet_logits;
};

class Board {
public:
    Board(std::string const& clip, arm_d::Placement placement, arm_d::CopyCounter& copies)
        : placement_(placement),
          yolo_(logger_, environment("YOLO_ENGINE"), std::nullopt, {1, 3, yolo_input, yolo_input}, {1, 4 + yolo_classes, yolo_anchors}),
          resnet_(logger_, environment("RESNET_ENGINE"), placement.p2 == Engine::dla ? std::optional<int>(resnet_dla_core) : std::nullopt, {1, 3, resnet_input, resnet_input}, {1, resnet_classes}),
          decoder_(clip),
          flow_(placement.p3, copies)
    {
        check(cudaStreamCreate(&gpu_stream_), "gpu stream");
        check(cudaStreamCreate(&dla_stream_), "dla stream");
    }

    std::vector<std::span<std::byte>> allocate(std::size_t count)
    {
        std::vector<std::span<std::byte>> spans;
        std::vector<unsigned char*> luma;
        for (std::size_t slot = 0; slot < count; ++slot) {
            auto const frame = slots_.frames.emplace_back(allocate_mapped<std::byte>(frame_bytes));
            spans.emplace_back(frame.host, frame_bytes);
            luma.push_back(reinterpret_cast<unsigned char*>(frame.device));
            check(cudaMalloc(reinterpret_cast<void**>(&slots_.yolo_inputs.emplace_back()), 3 * yolo_input * yolo_input * sizeof(float)), "yolo input");
            check(cudaMalloc(reinterpret_cast<void**>(&slots_.resnet_inputs.emplace_back()), 3 * resnet_input * resnet_input * sizeof(float)), "resnet input");
            slots_.yolo_heads.push_back(allocate_mapped<float>((4 + yolo_classes) * yolo_anchors));
            slots_.resnet_logits.push_back(allocate_mapped<float>(resnet_classes));
        }
        if (placement_.p3 == Engine::gpu) {
            flow_.wrap(luma);
        }
        return spans;
    }

    std::size_t ingest(std::span<std::byte> slot)
    {
        return decoder_.read_into(slot);
    }

    void detect(SlotIndex slot)
    {
        resize(slot, slots_.yolo_inputs[slot], yolo_input, {{1 / 255.0f, 1 / 255.0f, 1 / 255.0f}, {0, 0, 0}});
        yolo_.run(slots_.yolo_inputs[slot], slots_.yolo_heads[slot].device, gpu_stream_);
    }

    void suppress(SlotIndex slot)
    {
        std::span<const float> const head(slots_.yolo_heads[slot].host, (4 + yolo_classes) * yolo_anchors);
        std::vector<float> const thresholds(yolo_classes, yolo_confidence);
        arm_d::suppress(yolov8::decode(head, yolo_anchors, thresholds), yolo_iou, yolo_max_boxes);
    }

    void prepare_classify(SlotIndex slot)
    {
        arm_d::Normalisation imagenet{};
        for (int channel = 0; channel < 3; ++channel) {
            imagenet.scale[channel] = 1 / (255 * imagenet_std[channel]);
            imagenet.offset[channel] = -imagenet_mean[channel] / imagenet_std[channel];
        }
        resize(slot, slots_.resnet_inputs[slot], resnet_input, imagenet);
        check(cudaStreamSynchronize(gpu_stream_), "resize sync");
    }

    void classify(SlotIndex slot)
    {
        resnet_.run(slots_.resnet_inputs[slot], slots_.resnet_logits[slot].device, placement_.p2 == Engine::dla ? dla_stream_ : gpu_stream_);
    }

    void scores(SlotIndex slot)
    {
        arm_d::softmax_argmax(std::span<const float>(slots_.resnet_logits[slot].host, resnet_classes), scores_);
    }

    void flow(SlotIndex slot)
    {
        flow_(slot, slots_.frames[slot].host);
    }

private:
    void resize(SlotIndex slot, float* out, int size, arm_d::Normalisation normalisation)
    {
        auto const* nv12 = reinterpret_cast<unsigned char const*>(slots_.frames[slot].device);
        check(arm_d::nv12_to_planar_rgb(nv12, frame_width, frame_height, out, size, size, normalisation, gpu_stream_), "resize");
    }

    arm_d::Placement placement_;
    Logger logger_;
    TensorRtEngine yolo_;
    TensorRtEngine resnet_;
    Decoder decoder_;
    Flow flow_;
    Slots slots_;
    cudaStream_t gpu_stream_ = nullptr, dla_stream_ = nullptr;
    std::vector<float> scores_ = std::vector<float>(resnet_classes);
};

arm_d::Arm make_arm(std::string const& clip, arm_d::CopyCounter& copies)
{
    check(cudaSetDevice(0), "cudaSetDevice");
    auto const placement = arm_d::placement_from_environment();
    auto board = std::make_shared<Board>(clip, placement, copies);
    auto const on = [&board](Engine engine, void (Board::*step)(SlotIndex)) {
        return arm_d::Stage{engine, [board, step](SlotIndex slot, std::span<const std::byte>) { ((*board).*step)(slot); }};
    };
    return {
        {
            {"P1", {on(Engine::gpu, &Board::detect), on(Engine::cpu, &Board::suppress)}},
            {"P2", arm_d::p2_stages(placement, on(Engine::gpu, &Board::prepare_classify), on(Engine::dla, &Board::classify), on(Engine::cpu, &Board::scores))},
            {"P3", {on(placement.p3, &Board::flow)}},
        },
        [board](std::size_t slots) { return board->allocate(slots); },
        [board](std::span<std::byte> slot) { return board->ingest(slot); },
        placement,
    };
}

}

int main(int argc, char** argv)
{
    return arm_d::main(argc, argv, [](std::string const& clip, arm_d::CopyCounter& copies) { return make_arm(clip, copies); });
}
