#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

namespace
{

constexpr size_t kKilo = 1024;
constexpr size_t kMega = kKilo * kKilo;
constexpr size_t kRoundtripStride = 1024;
constexpr size_t kReadBytes = 64 * kMega;

void check(cudaError_t status, char const *what)
{
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
    std::exit(1);
}

double wallMicroseconds()
{
    auto const now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration<double, std::micro>(now).count();
}

double threadCpuMicroseconds()
{
    timespec ts{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) * 1e6 + static_cast<double>(ts.tv_nsec) / 1e3;
}

double gigabytesPerSecond(size_t bytes, double microseconds)
{
    return static_cast<double>(bytes) / (microseconds * 1e3);
}

int iterationsFor(size_t bytes, bool quick)
{
    if (quick) return 3;
    if (bytes <= kMega) return 200;
    if (bytes <= 16 * kMega) return 50;
    return 20;
}

std::vector<size_t> sweepSizes(bool quick)
{
    if (quick) return {16 * kKilo, 4 * kMega};
    return {16 * kKilo, 64 * kKilo, 256 * kKilo, kMega, 4 * kMega, 16 * kMega, 64 * kMega};
}

void *allocatePageable(size_t bytes)
{
    void *pointer = std::malloc(bytes);
    if (pointer == nullptr) std::exit(1);
    std::memset(pointer, 1, bytes);
    return pointer;
}

void *allocatePinned(size_t bytes, unsigned flags = cudaHostAllocDefault)
{
    void *pointer = nullptr;
    check(cudaHostAlloc(&pointer, bytes, flags), "cudaHostAlloc");
    std::memset(pointer, 1, bytes);
    return pointer;
}

void *allocateDevice(size_t bytes)
{
    void *pointer = nullptr;
    check(cudaMalloc(&pointer, bytes), "cudaMalloc");
    check(cudaMemset(pointer, 1, bytes), "cudaMemset");
    return pointer;
}

__global__ void scale(float *data, size_t count)
{
    size_t const stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride)
        data[i] *= 2.0f;
}

__global__ void sumRead(float const *data, size_t count, float *partial)
{
    float4 const *vectors = reinterpret_cast<float4 const *>(data);
    size_t const stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    float sum = 0.0f;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count / 4; i += stride)
    {
        float4 const v = vectors[i];
        sum += v.x + v.y + v.z + v.w;
    }
    partial[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

constexpr int kBlocks = 256;
constexpr int kReadBlocks = 1024;
constexpr size_t kCpuLanes = 8;
constexpr int kThreads = 256;

void sweepCopyRates(bool quick)
{
    for (size_t const bytes : sweepSizes(quick))
    {
        void *device = allocateDevice(bytes);
        void *pageable = allocatePageable(bytes);
        void *pinned = allocatePinned(bytes);
        struct Case { char const *kind; void *host; } const cases[] = {{"pageable", pageable},
                                                                     {"pinned", pinned}};
        int const iterations = iterationsFor(bytes, quick);
        for (auto const &c : cases)
        {
            double h2d = 0.0, d2h = 0.0;
            for (int i = -2; i < iterations; ++i)
            {
                double t = wallMicroseconds();
                check(cudaMemcpy(device, c.host, bytes, cudaMemcpyHostToDevice), "h2d");
                double const up = wallMicroseconds() - t;
                t = wallMicroseconds();
                check(cudaMemcpy(c.host, device, bytes, cudaMemcpyDeviceToHost), "d2h");
                double const down = wallMicroseconds() - t;
                if (i >= 0) { h2d += up; d2h += down; }
            }
            std::printf("rate %s %zu %.2f %.2f\n", c.kind, bytes,
                        gigabytesPerSecond(bytes, h2d / iterations),
                        gigabytesPerSecond(bytes, d2h / iterations));
        }
        cudaFree(device);
        std::free(pageable);
        cudaFreeHost(pinned);
    }
}

void sweepAsyncCopies(bool quick)
{
    cudaStream_t stream;
    check(cudaStreamCreate(&stream), "stream");
    cudaEvent_t done;
    check(cudaEventCreateWithFlags(&done, cudaEventBlockingSync | cudaEventDisableTiming), "event");
    for (size_t const bytes : sweepSizes(quick))
    {
        void *device = allocateDevice(bytes);
        void *pageable = allocatePageable(bytes);
        void *pinned = allocatePinned(bytes);
        struct Case { char const *kind; void *host; } const cases[] = {{"pageable", pageable},
                                                                     {"pinned", pinned}};
        int const iterations = iterationsFor(bytes, quick);
        for (auto const &c : cases)
        {
            double returns = 0.0, total = 0.0, cpu = 0.0;
            for (int i = -2; i < iterations; ++i)
            {
                double const cpuStart = threadCpuMicroseconds();
                double const start = wallMicroseconds();
                check(cudaMemcpyAsync(device, c.host, bytes, cudaMemcpyHostToDevice, stream), "async");
                double const returned = wallMicroseconds();
                check(cudaEventRecord(done, stream), "record");
                check(cudaEventSynchronize(done), "wait");
                double const finished = wallMicroseconds();
                double const cpuEnd = threadCpuMicroseconds();
                if (i >= 0)
                {
                    returns += returned - start;
                    total += finished - start;
                    cpu += cpuEnd - cpuStart;
                }
            }
            std::printf("async %s %zu %.1f %.1f %.1f\n", c.kind, bytes, returns / iterations,
                        total / iterations, cpu / iterations);
        }
        cudaFree(device);
        std::free(pageable);
        cudaFreeHost(pinned);
    }
    cudaEventDestroy(done);
    cudaStreamDestroy(stream);
}

void touchOnePerStride(float *data, size_t count)
{
    for (size_t i = 0; i < count; i += kRoundtripStride) data[i] += 1.0f;
}

double managedRoundTrip(size_t bytes, int iterations)
{
    size_t const count = bytes / sizeof(float);
    float *data = nullptr;
    check(cudaMallocManaged(&data, bytes), "cudaMallocManaged");
    std::memset(data, 0, bytes);
    volatile float sink = 0.0f;
    double elapsed = 0.0;
    for (int i = -3; i < iterations; ++i)
    {
        double const start = wallMicroseconds();
        touchOnePerStride(data, count);
        scale<<<kBlocks, kThreads>>>(data, count);
        check(cudaDeviceSynchronize(), "managed sync");
        sink = data[0];
        if (i >= 0) elapsed += wallMicroseconds() - start;
    }
    cudaFree(data);
    return elapsed / iterations;
}

double explicitRoundTrip(size_t bytes, int iterations)
{
    size_t const count = bytes / sizeof(float);
    float *host = static_cast<float *>(allocatePinned(bytes));
    float *device = static_cast<float *>(allocateDevice(bytes));
    volatile float sink = 0.0f;
    double elapsed = 0.0;
    for (int i = -3; i < iterations; ++i)
    {
        double const start = wallMicroseconds();
        touchOnePerStride(host, count);
        check(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice), "explicit h2d");
        scale<<<kBlocks, kThreads>>>(device, count);
        check(cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost), "explicit d2h");
        sink = host[0];
        if (i >= 0) elapsed += wallMicroseconds() - start;
    }
    cudaFree(device);
    cudaFreeHost(host);
    return elapsed / iterations;
}

void sweepRoundTrips(bool quick)
{
    for (size_t const bytes : sweepSizes(quick))
    {
        int const iterations = iterationsFor(bytes, quick);
        std::printf("roundtrip %zu %.1f %.1f\n", bytes, managedRoundTrip(bytes, iterations),
                    explicitRoundTrip(bytes, iterations));
    }
}

double cpuReadGigabytesPerSecond(float const *data, size_t count, int iterations)
{
    volatile float sink = 0.0f;
    double elapsed = 0.0;
    for (int i = -1; i < iterations; ++i)
    {
        double const start = wallMicroseconds();
        float lanes[kCpuLanes] = {};
        for (size_t k = 0; k + kCpuLanes <= count; k += kCpuLanes)
            for (size_t lane = 0; lane < kCpuLanes; ++lane) lanes[lane] += data[k + lane];
        float sum = 0.0f;
        for (float const lane : lanes) sum += lane;
        sink = sum;
        if (i >= 0) elapsed += wallMicroseconds() - start;
    }
    return gigabytesPerSecond(count * sizeof(float), elapsed / iterations);
}

struct GpuReadTimes
{
    double first;
    double steady;
};

GpuReadTimes gpuReadGigabytesPerSecond(float const *data, size_t count, int iterations)
{
    float *partial = static_cast<float *>(allocateDevice(sizeof(float) * kReadBlocks * kThreads));
    GpuReadTimes times{};
    double steady = 0.0;
    for (int i = 0; i < iterations + 1; ++i)
    {
        double const start = wallMicroseconds();
        sumRead<<<kReadBlocks, kThreads>>>(data, count, partial);
        check(cudaDeviceSynchronize(), "read kernel");
        double const elapsed = wallMicroseconds() - start;
        if (i == 0) times.first = gigabytesPerSecond(count * sizeof(float), elapsed);
        else steady += elapsed;
    }
    times.steady = gigabytesPerSecond(count * sizeof(float), steady / iterations);
    cudaFree(partial);
    return times;
}

void printReadRow(char const *kind, float const *gpuView, float const *cpuView, int iterations)
{
    size_t const count = kReadBytes / sizeof(float);
    if (gpuView == nullptr)
        std::printf("read %s %zu na na ", kind, kReadBytes);
    else
    {
        GpuReadTimes const gpu = gpuReadGigabytesPerSecond(gpuView, count, iterations);
        std::printf("read %s %zu %.2f %.2f ", kind, kReadBytes, gpu.first, gpu.steady);
    }
    if (cpuView == nullptr) std::printf("na\n");
    else std::printf("%.2f\n", cpuReadGigabytesPerSecond(cpuView, count, iterations));
}

void sweepReads(bool quick, bool pageableAccess)
{
    int const iterations = quick ? 2 : 100;

    float *pageable = static_cast<float *>(allocatePageable(kReadBytes));
    printReadRow("pageable", pageableAccess ? pageable : nullptr, pageable, iterations);

    float *pinned = static_cast<float *>(allocatePinned(kReadBytes, cudaHostAllocMapped));
    float *pinnedDevice = nullptr;
    check(cudaHostGetDevicePointer(&pinnedDevice, pinned, 0), "pinned device pointer");
    printReadRow("pinned", pinnedDevice, pinned, iterations);

    float *registered = static_cast<float *>(allocatePageable(kReadBytes));
    check(cudaHostRegister(registered, kReadBytes, cudaHostRegisterMapped), "cudaHostRegister");
    float *registeredDevice = nullptr;
    check(cudaHostGetDevicePointer(&registeredDevice, registered, 0), "registered device pointer");
    printReadRow("registered", registeredDevice, registered, iterations);

    float *managed = nullptr;
    check(cudaMallocManaged(&managed, kReadBytes), "cudaMallocManaged");
    std::memset(managed, 1, kReadBytes);
    printReadRow("managed", managed, managed, iterations);

    float *device = static_cast<float *>(allocateDevice(kReadBytes));
    printReadRow("device", device, nullptr, iterations);

    cudaFree(device);
    cudaFree(managed);
    cudaHostUnregister(registered);
    std::free(registered);
    cudaFreeHost(pinned);
    std::free(pageable);
}

}

int main(int argc, char **argv)
{
    bool const quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
    check(cudaSetDeviceFlags(cudaDeviceMapHost), "cudaSetDeviceFlags");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, 0), "properties");
    bool const pageableAccess = properties.pageableMemoryAccess != 0;
    std::printf("info integrated=%d pageableMemoryAccess=%d canMapHostMemory=%d managedMemory=%d\n",
                properties.integrated, properties.pageableMemoryAccess,
                properties.canMapHostMemory, properties.managedMemory);
    sweepCopyRates(quick);
    sweepAsyncCopies(quick);
    sweepRoundTrips(quick);
    sweepReads(quick, pageableAccess);
    return 0;
}
