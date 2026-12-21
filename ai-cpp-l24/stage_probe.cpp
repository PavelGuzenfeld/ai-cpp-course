#include <vpi/Array.h>
#include <vpi/Image.h>
#include <vpi/Pyramid.h>
#include <vpi/Status.h>
#include <vpi/Stream.h>
#include <vpi/algo/ConvertImageFormat.h>
#include <vpi/algo/GaussianPyramid.h>
#include <vpi/algo/OpticalFlowDense.h>
#include <vpi/algo/OpticalFlowPyrLK.h>
#include <vpi/algo/Rescale.h>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kSrcWidth = 1920;
constexpr int kSrcHeight = 1080;
constexpr int kDstSize = 640;
constexpr int kPyramidLevels = 4;
constexpr int kGridColumns = 40;
constexpr int kGridRows = 25;
constexpr int kShiftPixels = 2;
constexpr int kWarmup = 30;
constexpr int kIterations = 300;
constexpr int32_t kDenseGridSize = 4;

volatile std::sig_atomic_t g_stop_requested = 0;
bool g_corun = false;

void request_stop(int) { g_stop_requested = 1; }

double process_cpu_ms()
{
    timespec now;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &now);
    return now.tv_sec * 1e3 + now.tv_nsec / 1e6;
}

double run_until_stopped(const std::function<void()>& one_frame)
{
    for (int i = 0; i < kWarmup; ++i) one_frame();
    const auto start = std::chrono::steady_clock::now();
    const double cpu_start = process_cpu_ms();
    long frames = 0;
    while (!g_stop_requested) {
        one_frame();
        ++frames;
    }
    const std::chrono::duration<double, std::milli> wall = std::chrono::steady_clock::now() - start;
    const double cpu_ms = process_cpu_ms() - cpu_start;
    if (frames == 0) throw std::runtime_error("stopped before one frame finished");
    std::printf("CORUN_STATS frames=%ld frame_ms=%.6f cpu_ms_per_frame=%.6f\n", frames,
                wall.count() / frames, cpu_ms / frames);
    return wall.count() / frames;
}

void check(VPIStatus status, const char* what)
{
    if (status == VPI_SUCCESS) {
        return;
    }
    char message[VPI_MAX_STATUS_MESSAGE_LENGTH];
    vpiGetLastStatusMessage(message, sizeof(message));
    throw std::runtime_error(std::string(what) + ": " + vpiStatusGetName(status) + " " + message);
}

uint64_t backend_flag(const std::string& name)
{
    if (name == "cpu") return VPI_BACKEND_CPU;
    if (name == "cuda") return VPI_BACKEND_CUDA;
    if (name == "vic") return VPI_BACKEND_VIC;
    if (name == "pva") return VPI_BACKEND_PVA;
    if (name == "ofa") return VPI_BACKEND_OFA;
    throw std::runtime_error("unknown backend " + name);
}

double measure_ms(const std::function<void()>& one_frame)
{
    if (g_corun) return run_until_stopped(one_frame);
    for (int i = 0; i < kWarmup; ++i) one_frame();
    std::vector<double> samples;
    for (int i = 0; i < kIterations; ++i) {
        const auto start = std::chrono::steady_clock::now();
        one_frame();
        const std::chrono::duration<double, std::milli> elapsed =
            std::chrono::steady_clock::now() - start;
        samples.push_back(elapsed.count());
    }
    std::nth_element(samples.begin(), samples.begin() + samples.size() / 2, samples.end());
    return samples[samples.size() / 2];
}

double resize_convert(uint64_t backend)
{
    VPIStream stream = nullptr;
    VPIImage source = nullptr, resized = nullptr, rgb = nullptr;
    check(vpiStreamCreate(backend, &stream), "stream");
    check(vpiImageCreate(kSrcWidth, kSrcHeight, VPI_IMAGE_FORMAT_NV12_ER, backend, &source), "source");
    check(vpiImageCreate(kDstSize, kDstSize, VPI_IMAGE_FORMAT_NV12_ER, backend, &resized), "resized");
    check(vpiImageCreate(kDstSize, kDstSize, VPI_IMAGE_FORMAT_RGBA8, backend, &rgb), "rgb");
    const auto one_frame = [&] {
        check(vpiSubmitRescale(stream, backend, source, resized, VPI_INTERP_LINEAR,
                               VPI_BORDER_CLAMP, 0),
              "rescale");
        check(vpiSubmitConvertImageFormat(stream, backend, resized, rgb, nullptr), "convert");
        check(vpiStreamSync(stream), "sync");
    };
    const double result = measure_ms(one_frame);
    vpiImageDestroy(rgb);
    vpiImageDestroy(resized);
    vpiImageDestroy(source);
    vpiStreamDestroy(stream);
    return result;
}

struct PixelFormat {
    VPIImageFormat format;
    int bytes;
};

PixelFormat pixel_format(const std::string& name)
{
    if (name == "U8") return {VPI_IMAGE_FORMAT_U8, 1};
    if (name == "Y8") return {VPI_IMAGE_FORMAT_Y8, 1};
    if (name == "Y8_ER") return {VPI_IMAGE_FORMAT_Y8_ER, 1};
    if (name == "U16") return {VPI_IMAGE_FORMAT_U16, 2};
    throw std::runtime_error("unknown image format " + name);
}

enum class P3Part { Full, PyramidsOnly, LkOnly };

void fill_texture(VPIImage image, int shift, int bytes)
{
    VPIImageData data;
    check(vpiImageLockData(image, VPI_LOCK_WRITE, VPI_IMAGE_BUFFER_HOST_PITCH_LINEAR, &data),
          "lock image");
    auto* plane = static_cast<uint8_t*>(data.buffer.pitch.planes[0].data);
    const int pitch = data.buffer.pitch.planes[0].pitchBytes;
    for (int y = 0; y < kSrcHeight; ++y) {
        for (int x = 0; x < kSrcWidth * bytes; ++x) {
            const int u = x - shift;
            plane[y * pitch + x] =
                static_cast<uint8_t>(((u / 4) * 131 + (y / 4) * 17) ^ ((u / 16) * (y / 16)));
        }
    }
    check(vpiImageUnlock(image), "unlock image");
}

void fill_grid(VPIArray points, int shift)
{
    VPIArrayData data;
    check(vpiArrayLockData(points, VPI_LOCK_WRITE, VPI_ARRAY_BUFFER_HOST_AOS, &data), "lock points");
    auto* keypoints = static_cast<VPIKeypointF32*>(data.buffer.aos.data);
    for (int row = 0; row < kGridRows; ++row) {
        for (int column = 0; column < kGridColumns; ++column) {
            keypoints[row * kGridColumns + column] = {
                static_cast<float>(64 + column * 44 + shift),
                static_cast<float>(64 + row * 40),
            };
        }
    }
    *data.buffer.aos.sizePointer = kGridRows * kGridColumns;
    check(vpiArrayUnlock(points), "unlock points");
}

double optical_flow(uint64_t backend, int window, const PixelFormat& pixels, P3Part part)
{
    constexpr int kPoints = kGridRows * kGridColumns;
    VPIStream stream = nullptr;
    VPIImage previous = nullptr, current = nullptr;
    VPIPyramid previous_pyramid = nullptr, current_pyramid = nullptr;
    VPIArray previous_points = nullptr, current_points = nullptr, status = nullptr;
    VPIPayload payload = nullptr;
    VPIOpticalFlowPyrLKParams params;
    check(vpiStreamCreate(backend, &stream), "stream");
    check(vpiImageCreate(kSrcWidth, kSrcHeight, pixels.format, backend | VPI_BACKEND_CPU, &previous), "previous");
    check(vpiImageCreate(kSrcWidth, kSrcHeight, pixels.format, backend | VPI_BACKEND_CPU, &current), "current");
    check(vpiPyramidCreate(kSrcWidth, kSrcHeight, pixels.format, kPyramidLevels, 0.5f, backend,
                           &previous_pyramid),
          "previous pyramid");
    check(vpiPyramidCreate(kSrcWidth, kSrcHeight, pixels.format, kPyramidLevels, 0.5f, backend,
                           &current_pyramid),
          "current pyramid");
    check(vpiArrayCreate(kPoints, VPI_ARRAY_TYPE_KEYPOINT_F32, 0, &previous_points), "points");
    check(vpiArrayCreate(kPoints, VPI_ARRAY_TYPE_KEYPOINT_F32, 0, &current_points), "points");
    check(vpiArrayCreate(kPoints, VPI_ARRAY_TYPE_U8, 0, &status), "status");
    check(vpiCreateOpticalFlowPyrLK(backend, kSrcWidth, kSrcHeight, pixels.format,
                                    kPyramidLevels, 0.5f, &payload),
          "payload");
    check(vpiInitOpticalFlowPyrLKParams(backend, &params), "params");
    if (window != 0) {
        params.windowDimension = window;
    }
    fill_texture(previous, 0, pixels.bytes);
    fill_texture(current, kShiftPixels, pixels.bytes);
    fill_grid(previous_points, 0);
    const auto submit_pyramids = [&] {
        check(vpiSubmitGaussianPyramidGenerator(stream, backend, previous, previous_pyramid,
                                                VPI_BORDER_CLAMP),
              "pyramid");
        check(vpiSubmitGaussianPyramidGenerator(stream, backend, current, current_pyramid,
                                                VPI_BORDER_CLAMP),
              "pyramid");
    };
    const auto one_frame = [&] {
        if (part != P3Part::LkOnly) submit_pyramids();
        if (part != P3Part::PyramidsOnly) {
            check(vpiSubmitOpticalFlowPyrLK(stream, backend, payload, previous_pyramid,
                                            current_pyramid, previous_points, current_points,
                                            status, &params),
                  "lk");
        }
        check(vpiStreamSync(stream), "sync");
    };
    if (part == P3Part::LkOnly) {
        submit_pyramids();
        check(vpiStreamSync(stream), "sync");
    }
    const double result = measure_ms(one_frame);
    vpiPayloadDestroy(payload);
    vpiArrayDestroy(status);
    vpiArrayDestroy(current_points);
    vpiArrayDestroy(previous_points);
    vpiPyramidDestroy(current_pyramid);
    vpiPyramidDestroy(previous_pyramid);
    vpiImageDestroy(current);
    vpiImageDestroy(previous);
    vpiStreamDestroy(stream);
    return result;
}

double optical_flow_dense(uint64_t backend)
{
    constexpr int kVectorColumns = (kSrcWidth + kDenseGridSize - 1) / kDenseGridSize;
    constexpr int kVectorRows = (kSrcHeight + kDenseGridSize - 1) / kDenseGridSize;
    const uint64_t image_backends = backend | VPI_BACKEND_CPU;
    VPIStream stream = nullptr;
    VPIImage previous = nullptr, current = nullptr, vectors = nullptr;
    VPIPayload payload = nullptr;
    const int32_t grid_size = kDenseGridSize;
    check(vpiStreamCreate(backend, &stream), "stream");
    check(vpiImageCreate(kSrcWidth, kSrcHeight, VPI_IMAGE_FORMAT_NV12_ER_BL, image_backends, &previous), "previous");
    check(vpiImageCreate(kSrcWidth, kSrcHeight, VPI_IMAGE_FORMAT_NV12_ER_BL, image_backends, &current), "current");
    check(vpiImageCreate(kVectorColumns, kVectorRows, VPI_IMAGE_FORMAT_2S16_BL, backend, &vectors), "vectors");
    check(vpiCreateOpticalFlowDense(backend, kSrcWidth, kSrcHeight, VPI_IMAGE_FORMAT_NV12_ER_BL,
                                    &grid_size, 1, VPI_OPTICAL_FLOW_QUALITY_MEDIUM, &payload),
          "payload");
    const auto one_frame = [&] {
        check(vpiSubmitOpticalFlowDense(stream, backend, payload, previous, current, vectors), "dense flow");
        check(vpiStreamSync(stream), "sync");
    };
    const double result = measure_ms(one_frame);
    vpiPayloadDestroy(payload);
    vpiImageDestroy(vectors);
    vpiImageDestroy(current);
    vpiImageDestroy(previous);
    vpiStreamDestroy(stream);
    return result;
}

double submit_floor(uint64_t backend)
{
    constexpr int kTinySize = 128;
    constexpr int kTinyLevels = 2;
    VPIStream stream = nullptr;
    VPIImage tiny = nullptr;
    VPIPyramid pyramid = nullptr;
    check(vpiStreamCreate(backend, &stream), "stream");
    check(vpiImageCreate(kTinySize, kTinySize, VPI_IMAGE_FORMAT_U8, backend, &tiny), "tiny");
    check(vpiPyramidCreate(kTinySize, kTinySize, VPI_IMAGE_FORMAT_U8, kTinyLevels, 0.5f, backend,
                           &pyramid),
          "tiny pyramid");
    const auto one_frame = [&] {
        check(vpiSubmitGaussianPyramidGenerator(stream, backend, tiny, pyramid, VPI_BORDER_CLAMP),
              "pyramid");
        check(vpiStreamSync(stream), "sync");
    };
    const double result = measure_ms(one_frame);
    vpiPyramidDestroy(pyramid);
    vpiImageDestroy(tiny);
    vpiStreamDestroy(stream);
    return result;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 3 || argc > 6) {
        std::fprintf(stderr,
                     "usage: stage_probe resize_cvt|p3_flow|p3_pyramid|p3_lk|p3_submit_floor|p3_flow_dense "
                     "cpu|cuda|vic|pva|ofa [lk_window [U8|Y8|Y8_ER|U16]] [--corun]\n");
        return 2;
    }
    std::vector<std::string> positional;
    for (int i = 3; i < argc; ++i) {
        if (std::string(argv[i]) == "--corun") {
            g_corun = true;
        } else {
            positional.push_back(argv[i]);
        }
    }
    if (positional.size() > 2) {
        std::fprintf(stderr, "stage_probe: at most lk_window and one pixel format\n");
        return 2;
    }
    const int window = positional.empty() ? 0 : std::atoi(positional[0].c_str());
    const std::string pixel_name = positional.size() == 2 ? positional[1] : "U8";
    std::signal(SIGTERM, request_stop);
    const std::string stage = argv[1];
    try {
        const uint64_t backend = backend_flag(argv[2]);
        const PixelFormat pixels = pixel_format(pixel_name);
        double ms = 0;
        if (stage == "resize_cvt") ms = resize_convert(backend);
        else if (stage == "p3_flow") ms = optical_flow(backend, window, pixels, P3Part::Full);
        else if (stage == "p3_pyramid") ms = optical_flow(backend, window, pixels, P3Part::PyramidsOnly);
        else if (stage == "p3_lk") ms = optical_flow(backend, window, pixels, P3Part::LkOnly);
        else if (stage == "p3_submit_floor") ms = submit_floor(backend);
        else if (stage == "p3_flow_dense") ms = optical_flow_dense(backend);
        else throw std::runtime_error("unknown stage " + stage);
        std::printf("STAGE_MS median=%.6f\n", ms);
    } catch (const std::exception& error) {
        std::string reason = error.what();
        std::replace(reason.begin(), reason.end(), '\n', ' ');
        std::printf("NOT_RUN reason=%s\n", reason.c_str());
    }
    return 0;
}
