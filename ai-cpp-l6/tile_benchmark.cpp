#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

constexpr int kPassesPerTile = 3;
constexpr int kWarmupFrames = 2;
constexpr int kTileCounts[] = {1, 2, 4, 8, 16, 64, 256};

void run_frames(std::vector<uint8_t>& frame, int cores, int tiles_per_core,
                int frames)
{
    const size_t tile_bytes = frame.size() / (static_cast<size_t>(cores) * tiles_per_core);
    std::barrier sync(cores);
    std::vector<std::thread> workers;
    for (int core = 0; core < cores; ++core)
    {
        workers.emplace_back([&, core] {
            uint8_t* strip = frame.data() + core * tile_bytes * tiles_per_core;
            for (int f = 0; f < frames; ++f)
                for (int t = 0; t < tiles_per_core; ++t)
                    for (int pass = 0; pass < kPassesPerTile; ++pass)
                    {
                        uint8_t* tile = strip + t * tile_bytes;
                        for (size_t i = 0; i < tile_bytes; ++i)
                            tile[i] = static_cast<uint8_t>(tile[i] + 1);
                        sync.arrive_and_wait();
                    }
        });
    }
    for (auto& w : workers) w.join();
}

int main(int argc, char** argv)
{
    const size_t frame_bytes = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 12441600;
    const int cores = argc > 2 ? std::atoi(argv[2]) : static_cast<int>(std::thread::hardware_concurrency());
    const int frames = argc > 3 ? std::atoi(argv[3]) : 20;

    std::vector<uint8_t> frame(frame_bytes, 1);
    std::puts("tiles per_core_bytes ms_per_frame");
    for (int tiles : kTileCounts)
    {
        run_frames(frame, cores, tiles, kWarmupFrames);
        const auto start = std::chrono::steady_clock::now();
        run_frames(frame, cores, tiles, frames);
        const std::chrono::duration<double, std::milli> elapsed =
            std::chrono::steady_clock::now() - start;
        std::printf("%d %zu %.3f\n", tiles,
                    frame_bytes / (static_cast<size_t>(cores) * tiles),
                    elapsed.count() / frames);
    }
}
