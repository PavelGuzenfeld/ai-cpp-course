#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace
{
using Clock = std::chrono::steady_clock;

void copy_once(char *dst, char const *src, std::size_t bytes)
{
    std::memcpy(dst, src, bytes);
    asm volatile("" ::: "memory");
}

void load(std::size_t bytes, std::atomic<bool> const &stop)
{
    std::vector<char> src(bytes, 1), dst(bytes);
    while (!stop.load(std::memory_order_relaxed)) copy_once(dst.data(), src.data(), bytes);
}
}

int main(int argc, char **argv)
{
    if (argc != 5)
    {
        std::fprintf(stderr, "usage: fabric_victim LOADERS REPS SETS SIZE_MIB\n");
        return 2;
    }
    int const loaders = std::atoi(argv[1]);
    int const reps = std::atoi(argv[2]);
    int const sets = std::atoi(argv[3]);
    std::size_t const bytes = std::size_t(std::atoi(argv[4])) << 20;

    std::atomic<bool> stop{false};
    std::vector<std::thread> neighbours;
    for (int i = 0; i < loaders; ++i) neighbours.emplace_back(load, bytes, std::cref(stop));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));

    std::vector<char> src(bytes, 1), dst(bytes);
    copy_once(dst.data(), src.data(), bytes);
    for (int set = 0; set < sets; ++set)
    {
        for (int rep = 0; rep < reps; ++rep)
        {
            auto const t0 = Clock::now();
            copy_once(dst.data(), src.data(), bytes);
            auto const t1 = Clock::now();
            std::printf("%d %d %.1f\n", loaders, set,
                        std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
    }

    stop.store(true);
    for (auto &t : neighbours) t.join();
    return 0;
}
