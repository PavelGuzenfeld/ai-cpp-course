#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include <sys/socket.h>
#include <unistd.h>

namespace
{
    using Clock = std::chrono::steady_clock;

    double ns_per_op(Clock::time_point t0, std::size_t ops)
    {
        return std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / static_cast<double>(ops);
    }

    double malloc_small_ns(std::size_t n)
    {
        auto t0 = Clock::now();
        for (std::size_t i = 0; i < n; ++i)
        {
            void *p = std::malloc(64);
            asm volatile("" : : "r"(p) : "memory");
            std::free(p);
        }
        return ns_per_op(t0, n);
    }

    double malloc_page_faulted_ns(std::size_t n, std::size_t bytes)
    {
        auto t0 = Clock::now();
        for (std::size_t i = 0; i < n; ++i)
        {
            auto *p = static_cast<unsigned char *>(std::malloc(bytes));
            for (std::size_t off = 0; off < bytes; off += 4096) p[off] = 1;
            asm volatile("" : : "r"(p) : "memory");
            std::free(p);
        }
        return ns_per_op(t0, n);
    }

    double mutex_uncontended_ns(std::size_t n)
    {
        std::mutex m;
        auto t0 = Clock::now();
        for (std::size_t i = 0; i < n; ++i)
        {
            m.lock();
            asm volatile("" : : : "memory");
            m.unlock();
        }
        return ns_per_op(t0, n);
    }

    double roundtrip_ns(int const fds[2], std::size_t n)
    {
        char c = 'x';
        auto t0 = Clock::now();
        for (std::size_t i = 0; i < n; ++i)
        {
            if (::write(fds[1], &c, 1) != 1) return -1.0;
            if (::read(fds[0], &c, 1) != 1) return -1.0;
        }
        return ns_per_op(t0, n);
    }

    double pipe_roundtrip_ns(std::size_t n)
    {
        int fds[2];
        if (::pipe(fds) != 0) return -1.0;
        double const r = roundtrip_ns(fds, n);
        ::close(fds[0]);
        ::close(fds[1]);
        return r;
    }

    double socketpair_roundtrip_ns(std::size_t n)
    {
        int fds[2];
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return -1.0;
        double const r = roundtrip_ns(fds, n);
        ::close(fds[0]);
        ::close(fds[1]);
        return r;
    }

    template <typename F>
    void print_median_of_5(char const *label, F measure)
    {
        std::array<double, 5> runs{};
        for (auto &r : runs) r = measure();
        std::ranges::sort(runs);
        std::printf("%-34s %12.1f\n", label, runs[2]);
    }
} // namespace

int main()
{
    print_median_of_5("malloc+free, 64 B", [] { return malloc_small_ns(200000); });
    print_median_of_5("malloc+free+fault, 1 MiB", [] { return malloc_page_faulted_ns(2000, 1u << 20); });
    print_median_of_5("mutex lock+unlock, uncontended", [] { return mutex_uncontended_ns(200000); });
    print_median_of_5("pipe round trip, 1 B", [] { return pipe_roundtrip_ns(20000); });
    print_median_of_5("socketpair round trip, 1 B", [] { return socketpair_roundtrip_ns(20000); });
}
