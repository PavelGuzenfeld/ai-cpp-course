#include "real_device_header.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <new>
#include <thread>

struct DeviceHandle
{
    std::chrono::milliseconds delay;
    std::atomic<int> inside{0};
};

extern "C" DeviceHandle *device_open(char const *path)
{
    constexpr char prefix[] = "fake:";
    if (path == nullptr || std::strncmp(path, prefix, sizeof(prefix) - 1) != 0) return nullptr;
    auto *handle = new (std::nothrow) DeviceHandle{};
    if (handle == nullptr) return nullptr;
    handle->delay = std::chrono::milliseconds(std::atoi(path + sizeof(prefix) - 1));
    return handle;
}

extern "C" int device_read_frame(DeviceHandle *handle, DeviceFrame *out)
{
    if (handle == nullptr || out == nullptr) return -1;
    if (handle->inside.fetch_add(1) != 0)
    {
        handle->inside.fetch_sub(1);
        return -1;
    }
    std::this_thread::sleep_for(handle->delay);
    *out = DeviceFrame{};
    handle->inside.fetch_sub(1);
    return 0;
}

extern "C" void device_close(DeviceHandle *handle) { delete handle; }
