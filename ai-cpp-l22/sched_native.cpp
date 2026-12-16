#include <nanobind/nanobind.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <thread>
#include <tuple>
#include <vector>

#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>

namespace nb = nanobind;

namespace
{
    using Clock = std::chrono::steady_clock;
    constexpr int UNPINNED = -1;
    constexpr int NOT_FIFO = 0;

    int pin(pthread_t thread, int cpu)
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        return pthread_setaffinity_np(thread, sizeof(set), &set);
    }

    int make_fifo(int priority)
    {
        sched_param const param{.sched_priority = priority};
        return pthread_setschedparam(pthread_self(), SCHED_FIFO, &param);
    }

    void require_cpu_in_set_range(int cpu)
    {
        if (cpu < 0 || cpu >= CPU_SETSIZE)
        {
            throw nb::value_error("cpu must be in [0, CPU_SETSIZE)");
        }
    }

    std::tuple<int, int> pinned_thread_cpu(int cpu)
    {
        require_cpu_in_set_range(cpu);
        std::atomic<bool> released{false};
        int observed = -1;
        std::thread worker(
            [&]
            {
                released.wait(false);
                observed = sched_getcpu();
            });
        int const err = pin(worker.native_handle(), cpu);
        released = true;
        released.notify_one();
        worker.join();
        return {err, observed};
    }

    std::tuple<int, int, int> fifo_thread(int priority)
    {
        int err = 0;
        int policy = -1;
        sched_param param{};
        std::thread worker(
            [&]
            {
                err = make_fifo(priority);
                pthread_getschedparam(pthread_self(), &policy, &param);
            });
        worker.join();
        return {err, policy, param.sched_priority};
    }

    int lock_all_memory()
    {
        return mlockall(MCL_CURRENT | MCL_FUTURE) == 0 ? 0 : errno;
    }

    std::uint64_t xorshift_chain(std::uint64_t x, std::size_t iters)
    {
        for (std::size_t i = 0; i < iters; ++i)
        {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
        }
        return x;
    }

    std::tuple<int, std::vector<double>, std::vector<int>> workload_ns(int cpu, std::size_t runs, std::size_t iters,
                                                                         int warmup_ms)
    {
        if (cpu != UNPINNED)
        {
            require_cpu_in_set_range(cpu);
        }
        int err = 0;
        std::vector<double> elapsed(runs);
        std::vector<int> ran_on(runs);
        std::thread worker(
            [&]
            {
                if (cpu != UNPINNED && (err = pin(pthread_self(), cpu)) != 0)
                {
                    return;
                }
                std::uint64_t sink = 0x9E3779B97F4A7C15ULL;
                auto const warm_until = Clock::now() + std::chrono::milliseconds(warmup_ms);
                while (Clock::now() < warm_until)
                {
                    sink = xorshift_chain(sink, iters);
                }
                for (std::size_t r = 0; r < runs; ++r)
                {
                    auto const t0 = Clock::now();
                    sink = xorshift_chain(sink, iters);
                    elapsed[r] = std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
                    ran_on[r] = sched_getcpu();
                }
                asm volatile("" : : "r"(sink) : "memory");
            });
        worker.join();
        return {err, std::move(elapsed), std::move(ran_on)};
    }

    std::int64_t to_ns(timespec const& t)
    {
        return std::int64_t{t.tv_sec} * 1'000'000'000 + t.tv_nsec;
    }

    timespec from_ns(std::int64_t ns)
    {
        return {.tv_sec = ns / 1'000'000'000, .tv_nsec = ns % 1'000'000'000};
    }

    std::tuple<int, std::vector<double>> wakeup_lateness_ns(int cpu, std::int64_t period_ns, std::size_t samples,
                                                            int fifo_priority, int hogs)
    {
        require_cpu_in_set_range(cpu);
        std::atomic<bool> stop{false};
        std::vector<std::thread> hog_threads;
        for (int h = 0; h < hogs; ++h)
        {
            hog_threads.emplace_back(
                [&]
                {
                    pin(pthread_self(), cpu);
                    std::uint64_t spin = 1;
                    while (!stop.load(std::memory_order_relaxed))
                    {
                        spin = xorshift_chain(spin, 64);
                    }
                    asm volatile("" : : "r"(spin) : "memory");
                });
        }
        int err = 0;
        std::vector<double> lateness;
        lateness.reserve(samples);
        std::thread sleeper(
            [&]
            {
                if ((err = pin(pthread_self(), cpu)) != 0)
                {
                    return;
                }
                if (fifo_priority != NOT_FIFO && (err = make_fifo(fifo_priority)) != 0)
                {
                    return;
                }
                timespec now{};
                clock_gettime(CLOCK_MONOTONIC, &now);
                std::int64_t deadline = to_ns(now);
                for (std::size_t s = 0; s < samples; ++s)
                {
                    deadline += period_ns;
                    timespec const wake_at = from_ns(deadline);
                    clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &wake_at, nullptr);
                    clock_gettime(CLOCK_MONOTONIC, &now);
                    lateness.push_back(static_cast<double>(to_ns(now) - deadline));
                }
            });
        sleeper.join();
        stop = true;
        for (auto& t : hog_threads)
        {
            t.join();
        }
        return {err, std::move(lateness)};
    }
}

NB_MODULE(sched_native, m)
{
    m.attr("UNPINNED") = UNPINNED;
    m.attr("NOT_FIFO") = NOT_FIFO;
    m.def("pinned_thread_cpu", &pinned_thread_cpu, nb::arg("cpu"), nb::call_guard<nb::gil_scoped_release>(),
          "Pin a std::thread through native_handle(); return (errno, cpu it then ran on).");
    m.def("fifo_thread", &fifo_thread, nb::arg("priority"), nb::call_guard<nb::gil_scoped_release>(),
          "Request SCHED_FIFO in a fresh thread; return (errno, policy, priority) it then holds.");
    m.def("lock_all_memory", &lock_all_memory, "mlockall(MCL_CURRENT | MCL_FUTURE); return errno, 0 on success.");
    m.def("workload_ns", &workload_ns, nb::arg("cpu"), nb::arg("runs"), nb::arg("iters"), nb::arg("warmup_ms"),
          nb::call_guard<nb::gil_scoped_release>(),
          "Time a fixed register-only xorshift chain; return (errno, ns per run, cpu per run).");
    m.def("wakeup_lateness_ns", &wakeup_lateness_ns, nb::arg("cpu"), nb::arg("period_ns"), nb::arg("samples"),
          nb::arg("fifo_priority"), nb::arg("hogs"), nb::call_guard<nb::gil_scoped_release>(),
          "Periodic absolute-deadline sleep on one cpu, with SCHED_OTHER hogs pinned there; return (errno, ns late).");
}
