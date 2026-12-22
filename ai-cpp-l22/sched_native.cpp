#include <nanobind/nanobind.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <nanobind/stl/string.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include <immintrin.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace nb = nanobind;

namespace
{
    using Clock = std::chrono::steady_clock;
    constexpr int UNPINNED = -1;
    constexpr int NOT_FIFO = 0;

    char const* timed_thread_name(int cpu)
    {
        return cpu == UNPINNED ? "l22-unpinned" : "l22-timed";
    }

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

    void unlock_all_memory()
    {
        munlockall();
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

    void spin_pinned_until(std::atomic<bool> const& stop, int cpu)
    {
        pin(pthread_self(), cpu);
        std::uint64_t spin = 1;
        while (!stop.load(std::memory_order_relaxed))
        {
            spin = xorshift_chain(spin, 64);
        }
        asm volatile("" : : "r"(spin) : "memory");
    }

    std::int64_t run_queue_wait_ns(int schedstat_fd)
    {
        char text[96] = {};
        if (pread(schedstat_fd, text, sizeof(text) - 1, 0) <= 0)
        {
            return 0;
        }
        unsigned long long on_cpu = 0;
        unsigned long long waiting = 0;
        sscanf(text, "%llu %llu", &on_cpu, &waiting);
        return static_cast<std::int64_t>(waiting);
    }

    std::tuple<int, std::vector<double>, int, std::vector<double>> wakeup_lateness_ns(
        int cpu, std::int64_t period_ns, std::size_t samples, int fifo_priority, int hogs, int timer_slack_ns,
        int busy_cpu)
    {
        if (cpu == UNPINNED && hogs > 0)
        {
            throw nb::value_error("hogs need a cpu to pin to");
        }
        if (cpu != UNPINNED)
        {
            require_cpu_in_set_range(cpu);
        }
        if (busy_cpu != UNPINNED)
        {
            require_cpu_in_set_range(busy_cpu);
        }
        std::atomic<bool> stop{false};
        std::vector<std::thread> hog_threads;
        for (int h = 0; h < hogs; ++h)
        {
            hog_threads.emplace_back(spin_pinned_until, std::cref(stop), cpu);
        }
        if (busy_cpu != UNPINNED)
        {
            hog_threads.emplace_back(spin_pinned_until, std::cref(stop), busy_cpu);
        }
        int err = 0;
        int slack_ns = 0;
        std::vector<double> lateness;
        std::vector<double> queue_wait;
        lateness.reserve(samples);
        queue_wait.reserve(samples);
        std::thread sleeper(
            [&]
            {
                pthread_setname_np(pthread_self(), timed_thread_name(cpu));
                if (cpu != UNPINNED && (err = pin(pthread_self(), cpu)) != 0)
                {
                    return;
                }
                if (fifo_priority != NOT_FIFO && (err = make_fifo(fifo_priority)) != 0)
                {
                    return;
                }
                prctl(PR_SET_TIMERSLACK, static_cast<unsigned long>(timer_slack_ns), 0, 0, 0);
                slack_ns = prctl(PR_GET_TIMERSLACK, 0, 0, 0, 0);
                timespec now{};
                clock_gettime(CLOCK_MONOTONIC, &now);
                std::int64_t deadline = to_ns(now);
                int const schedstat_fd = open("/proc/thread-self/schedstat", O_RDONLY);
                std::int64_t waited_before = run_queue_wait_ns(schedstat_fd);
                for (std::size_t s = 0; s < samples; ++s)
                {
                    deadline += period_ns;
                    timespec const wake_at = from_ns(deadline);
                    clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &wake_at, nullptr);
                    clock_gettime(CLOCK_MONOTONIC, &now);
                    lateness.push_back(static_cast<double>(to_ns(now) - deadline));
                    std::int64_t const waited = run_queue_wait_ns(schedstat_fd);
                    queue_wait.push_back(static_cast<double>(waited - waited_before));
                    waited_before = waited;
                }
                close(schedstat_fd);
            });
        sleeper.join();
        stop = true;
        for (auto& t : hog_threads)
        {
            t.join();
        }
        return {err, std::move(lateness), slack_ns, std::move(queue_wait)};
    }

    constexpr std::uint32_t PING_TURN = 0;
    constexpr std::uint32_t PONG_TURN = 1;
    constexpr std::size_t WARMUP_ROUND_TRIPS = 100;

    std::int64_t elapsed_ns(Clock::time_point since)
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - since).count();
    }

    void futex_call(std::atomic<std::uint32_t>& word, int op, std::uint32_t value)
    {
        syscall(SYS_futex, &word, op | FUTEX_PRIVATE_FLAG, value, nullptr, nullptr, 0);
    }

    void futex_hand_to(std::atomic<std::uint32_t>& word, std::uint32_t next)
    {
        word.store(next);
        futex_call(word, FUTEX_WAKE, 1);
    }

    void futex_wait_for(std::atomic<std::uint32_t>& word, std::uint32_t mine)
    {
        while (word.load() != mine)
        {
            futex_call(word, FUTEX_WAIT, 1 - mine);
        }
    }

    struct PinnedPair
    {
        std::thread ping;
        std::thread pong;
        std::atomic<bool> released{false};
        std::atomic<bool> aborted{false};

        int run(int cpu_ping, int cpu_pong)
        {
            int err = cpu_ping == UNPINNED ? 0 : pin(ping.native_handle(), cpu_ping);
            if (err == 0)
            {
                err = cpu_pong == UNPINNED ? 0 : pin(pong.native_handle(), cpu_pong);
            }
            aborted = err != 0;
            released = true;
            released.notify_all();
            ping.join();
            pong.join();
            return err;
        }
    };

    std::tuple<int, std::vector<double>> switch_rtt_ns(std::string const& kind, int cpu, std::size_t samples)
    {
        require_cpu_in_set_range(cpu);
        if (kind != "pipe" && kind != "futex")
        {
            throw nb::value_error("kind must be 'pipe' or 'futex'");
        }
        bool const over_pipe = kind == "pipe";
        int to_pong[2];
        int to_ping[2];
        if (pipe(to_pong) != 0 || pipe(to_ping) != 0)
        {
            return {errno, {}};
        }
        std::atomic<std::uint32_t> turn{PING_TURN};
        std::size_t const round_trips = samples + WARMUP_ROUND_TRIPS;
        std::vector<double> rtt(samples);
        PinnedPair pair;
        pair.pong = std::thread(
            [&]
            {
                pair.released.wait(false);
                char token = 0;
                for (std::size_t i = 0; i < round_trips && !pair.aborted; ++i)
                {
                    if (over_pipe)
                    {
                        (void)!read(to_pong[0], &token, 1);
                        (void)!write(to_ping[1], &token, 1);
                    }
                    else
                    {
                        futex_wait_for(turn, PONG_TURN);
                        futex_hand_to(turn, PING_TURN);
                    }
                }
            });
        pair.ping = std::thread(
            [&]
            {
                pair.released.wait(false);
                char token = 0;
                for (std::size_t i = 0; i < round_trips && !pair.aborted; ++i)
                {
                    auto const t0 = Clock::now();
                    if (over_pipe)
                    {
                        (void)!write(to_pong[1], &token, 1);
                        (void)!read(to_ping[0], &token, 1);
                    }
                    else
                    {
                        futex_hand_to(turn, PONG_TURN);
                        futex_wait_for(turn, PING_TURN);
                    }
                    if (i >= WARMUP_ROUND_TRIPS)
                    {
                        rtt[i - WARMUP_ROUND_TRIPS] = static_cast<double>(elapsed_ns(t0));
                    }
                }
            });
        int const err = pair.run(cpu, cpu);
        for (int fd : {to_pong[0], to_pong[1], to_ping[0], to_ping[1]})
        {
            close(fd);
        }
        return {err, std::move(rtt)};
    }

    std::tuple<int, std::vector<double>> core_to_core_one_way_ns(int cpu_a, int cpu_b, std::size_t batches,
                                                                  std::size_t round_trips)
    {
        require_cpu_in_set_range(cpu_a);
        require_cpu_in_set_range(cpu_b);
        alignas(64) std::atomic<std::uint32_t> turn{PING_TURN};
        std::size_t const total = (batches + 1) * round_trips;
        std::vector<double> one_way(batches);
        PinnedPair pair;
        pair.pong = std::thread(
            [&]
            {
                pair.released.wait(false);
                for (std::size_t i = 0; i < total && !pair.aborted; ++i)
                {
                    while (turn.load(std::memory_order_acquire) != PONG_TURN)
                    {
                        _mm_pause();
                    }
                    turn.store(PING_TURN, std::memory_order_release);
                }
            });
        pair.ping = std::thread(
            [&]
            {
                pair.released.wait(false);
                for (std::size_t b = 0; b <= batches && !pair.aborted; ++b)
                {
                    auto const t0 = Clock::now();
                    for (std::size_t i = 0; i < round_trips; ++i)
                    {
                        turn.store(PONG_TURN, std::memory_order_release);
                        while (turn.load(std::memory_order_acquire) != PING_TURN)
                        {
                            _mm_pause();
                        }
                    }
                    if (b > 0)
                    {
                        one_way[b - 1] = static_cast<double>(elapsed_ns(t0)) / (2.0 * static_cast<double>(round_trips));
                    }
                }
            });
        int const err = pair.run(cpu_a, cpu_b);
        return {err, std::move(one_way)};
    }

    constexpr std::size_t WARMUP_HANDOFFS = 100;
    constexpr auto ARM_SETTLE = std::chrono::microseconds(200);

    std::int64_t now_ns()
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    }

    enum class WaitKind
    {
        spin,
        futex,
        condvar,
        atomic
    };

    WaitKind parse_wait_kind(std::string const& wait)
    {
        for (auto const [name, kind] : {std::pair{"spin", WaitKind::spin}, std::pair{"futex", WaitKind::futex},
                                        std::pair{"condvar", WaitKind::condvar}, std::pair{"atomic", WaitKind::atomic}})
        {
            if (wait == name)
            {
                return kind;
            }
        }
        throw nb::value_error("wait must be 'spin', 'futex', 'condvar' or 'atomic'");
    }

    std::tuple<int, std::vector<double>, std::vector<int>, std::vector<int>>
    handoff_latency_ns(std::string const& wait, int waiter_cpu, int waker_cpu, std::size_t samples)
    {
        if (waiter_cpu != UNPINNED)
        {
            require_cpu_in_set_range(waiter_cpu);
        }
        require_cpu_in_set_range(waker_cpu);
        WaitKind const kind = parse_wait_kind(wait);
        std::size_t const total = samples + WARMUP_HANDOFFS;
        alignas(64) std::atomic<std::uint32_t> armed{0};
        alignas(64) std::atomic<std::uint32_t> generation{0};
        alignas(64) std::atomic<std::int64_t> stamped_at{0};
        std::mutex generation_lock;
        std::condition_variable generation_changed;
        std::vector<double> latency(samples);
        std::vector<int> waiter_slept_on(total);
        std::vector<int> waiter_ran_on(total);
        PinnedPair pair;
        pair.pong = std::thread(
            [&]
            {
                pthread_setname_np(pthread_self(), timed_thread_name(waiter_cpu));
                pair.released.wait(false);
                for (std::uint32_t round = 0; round < total && !pair.aborted; ++round)
                {
                    int const slept_on = sched_getcpu();
                    armed.store(round + 1, std::memory_order_release);
                    switch (kind)
                    {
                    case WaitKind::spin:
                        while (generation.load(std::memory_order_acquire) == round)
                        {
                            _mm_pause();
                        }
                        break;
                    case WaitKind::futex:
                        while (generation.load(std::memory_order_acquire) == round)
                        {
                            futex_call(generation, FUTEX_WAIT, round);
                        }
                        break;
                    case WaitKind::condvar:
                    {
                        std::unique_lock held(generation_lock);
                        generation_changed.wait(held, [&] { return generation.load(std::memory_order_acquire) != round; });
                        break;
                    }
                    case WaitKind::atomic:
                        generation.wait(round, std::memory_order_acquire);
                        break;
                    }
                    auto const woke_at = now_ns();
                    waiter_slept_on[round] = slept_on;
                    waiter_ran_on[round] = sched_getcpu();
                    if (round >= WARMUP_HANDOFFS)
                    {
                        latency[round - WARMUP_HANDOFFS] = static_cast<double>(woke_at - stamped_at.load(std::memory_order_relaxed));
                    }
                }
            });
        pair.ping = std::thread(
            [&]
            {
                pair.released.wait(false);
                for (std::uint32_t round = 0; round < total && !pair.aborted; ++round)
                {
                    while (armed.load(std::memory_order_acquire) != round + 1)
                    {
                        _mm_pause();
                    }
                    auto const settled_at = Clock::now() + ARM_SETTLE;
                    while (Clock::now() < settled_at)
                    {
                        _mm_pause();
                    }
                    stamped_at.store(now_ns(), std::memory_order_relaxed);
                    switch (kind)
                    {
                    case WaitKind::spin:
                        generation.store(round + 1, std::memory_order_release);
                        break;
                    case WaitKind::futex:
                        generation.store(round + 1, std::memory_order_release);
                        futex_call(generation, FUTEX_WAKE, 1);
                        break;
                    case WaitKind::condvar:
                    {
                        std::unique_lock held(generation_lock);
                        generation.store(round + 1, std::memory_order_release);
                        held.unlock();
                        generation_changed.notify_one();
                        break;
                    }
                    case WaitKind::atomic:
                        generation.store(round + 1, std::memory_order_release);
                        generation.notify_one();
                        break;
                    }
                }
            });
        int const err = pair.run(waker_cpu, waiter_cpu);
        return {err, std::move(latency), std::move(waiter_slept_on), std::move(waiter_ran_on)};
    }
}

NB_MODULE(sched_native, m)
{
    m.attr("UNPINNED") = UNPINNED;
    m.attr("NOT_FIFO") = NOT_FIFO;
    m.attr("WARMUP_HANDOFFS") = WARMUP_HANDOFFS;
    m.attr("ARM_SETTLE_US") = std::chrono::microseconds(ARM_SETTLE).count();
    m.def("pinned_thread_cpu", &pinned_thread_cpu, nb::arg("cpu"), nb::call_guard<nb::gil_scoped_release>(),
          "Pin a std::thread through native_handle(); return (errno, cpu it then ran on).");
    m.def("fifo_thread", &fifo_thread, nb::arg("priority"), nb::call_guard<nb::gil_scoped_release>(),
          "Request SCHED_FIFO in a fresh thread; return (errno, policy, priority) it then holds.");
    m.def("lock_all_memory", &lock_all_memory, "mlockall(MCL_CURRENT | MCL_FUTURE); return errno, 0 on success.");
    m.def("unlock_all_memory", &unlock_all_memory, "munlockall(); undoes lock_all_memory.");
    m.def("workload_ns", &workload_ns, nb::arg("cpu"), nb::arg("runs"), nb::arg("iters"), nb::arg("warmup_ms"),
          nb::call_guard<nb::gil_scoped_release>(),
          "Time a fixed register-only xorshift chain; return (errno, ns per run, cpu per run).");
    m.def("wakeup_lateness_ns", &wakeup_lateness_ns, nb::arg("cpu"), nb::arg("period_ns"), nb::arg("samples"),
          nb::arg("fifo_priority"), nb::arg("hogs"), nb::arg("timer_slack_ns"),
          nb::arg("busy_cpu"), nb::call_guard<nb::gil_scoped_release>(),
          "Periodic absolute-deadline sleep on one cpu, SCHED_OTHER hogs pinned there, one more hog on busy_cpu; "
          "timer_slack_ns 0 keeps the default; cpu -1 leaves the timed thread unpinned; "
          "return (errno, ns late, slack the thread held, ns waiting on a run queue per sample).");
    m.def("switch_rtt_ns", &switch_rtt_ns, nb::arg("kind"), nb::arg("cpu"), nb::arg("samples"),
          nb::call_guard<nb::gil_scoped_release>(),
          "Ping-pong between two threads pinned to one cpu over a 'pipe' or 'futex'; return (errno, round-trip ns).");
    m.def("core_to_core_one_way_ns", &core_to_core_one_way_ns, nb::arg("cpu_a"), nb::arg("cpu_b"),
          nb::arg("batches"), nb::arg("round_trips"), nb::call_guard<nb::gil_scoped_release>(),
          "Cache-line ping-pong between two pinned spinning threads; return (errno, one-way ns per batch).");
    m.def("handoff_latency_ns", &handoff_latency_ns, nb::arg("wait"), nb::arg("waiter_cpu"), nb::arg("waker_cpu"),
          nb::arg("samples"), nb::call_guard<nb::gil_scoped_release>(),
          "Waker stamps steady_clock just before it publishes a new value and wakes the waiter through the wait kind "
          "('spin', 'futex', 'condvar' or 'atomic'); the waiter stamps just after its wait returns. waiter_cpu -1 "
          "leaves the waiter unpinned. Return (errno, one-way ns per timed handoff, cpu the waiter armed on, cpu it woke on); the cpu lists also cover the WARMUP_HANDOFFS warm-up handoffs first, so the first entry is the thread's first cpu.");
}
