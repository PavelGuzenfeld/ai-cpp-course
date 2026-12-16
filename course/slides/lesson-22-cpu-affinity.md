# Lesson 22: CPU Affinity, Hybrid Cores and Real-Time Scheduling

## Video 22.1: Affinity -- Pin a Thread and Prove Where It Ran (~8 min)

### Slides
- Slide 1: Every benchmark ran on some core -- The scheduler picked it. On a hybrid laptop that choice alone moves a compute-bound number by a third, and on any machine the scheduling policy decides how late a periodic thread wakes up.
- Slide 2: Three ways to pin -- `taskset -c 14 python3 app.py` (new process, all threads), `taskset -cp 14 <pid>` (existing process, main thread only), `docker run --cpuset-cpus=12-19` (whole container).
- Slide 3: Pinning from code -- `os.sched_setaffinity(0, {14})` in Python. For a `std::thread` you already hold, `pthread_setaffinity_np(worker.native_handle(), sizeof(set), &set)`. The thread may be running elsewhere when the call lands; the kernel migrates it before it next runs.
- Slide 4: Reading which core a thread ran on -- `sched_getcpu()` inside the thread (true only at that instant), `ps -L -o tid,psr,comm -p <pid>` (`psr` is the cpu each thread last ran on), `/proc/<pid>/task/<tid>/stat` field 39. `taskset -cp` shows the allowed set, not where it ran.
- Slide 5: EINVAL -- Pinning to cpu 30 fails with `Invalid argument`: the set holds no cpu this process may use (offline, absent, or outside the container's cpuset). A cpu number at or past `CPU_SETSIZE` (1024) is refused before the syscall.

### Key Takeaway
- Pin the thread, then prove where it ran with `sched_getcpu()` or `psr`; `taskset -cp` only tells you where it may run.

## Video 22.2: Hybrid Cores -- P-cores and E-cores (~8 min)

### Slides
- Slide 1: The machine -- Intel i7-12700H: P-cores are logical cpus 0-11, E-cores are logical cpus 12-19, read from `/sys/devices/cpu_core/cpus` and `/sys/devices/cpu_atom/cpus`. These files exist only on a hybrid Intel part.
- Slide 2: The workload -- 100,000 steps of a dependent xorshift chain: registers only, no memory traffic, each step waits on the last. 2000 runs per configuration, three configurations interleaved, three repeats.
- Slide 3: Result -- Median 128.0 µs pinned to a P-core (cpu 6) against 171.9 µs pinned to an E-core (cpu 16): the E-core is 1.34x slower for this workload. A memory-bound or vector-heavy workload gives a different ratio.
- Slide 4: Unpinned -- Landed on a P-core in 100% of runs, all 3 repeats. That is scheduler policy, not a promise: with the P-cores busy, it will use an E-core.
- Slide 5: Faster is not more predictable -- The E-core max was 198.1 µs against 282.2 µs on the P-core. The cause was not isolated.

### Key Takeaway
- A benchmark that does not say which core it ran on can be off by the P/E ratio with nobody knowing.

## Video 22.3: SCHED_FIFO and Wake-up Lateness (~10 min)

### Slides
- Slide 1: Two policies -- `SCHED_OTHER` (default, EEVDF on this kernel) shares the cpu fairly. `SCHED_FIFO` does not share: a runnable FIFO thread runs until it blocks or a higher-priority FIFO thread wants the cpu.
- Slide 2: Permission -- Needs `CAP_SYS_NICE` or a nonzero `RLIMIT_RTPRIO`. Docker drops the capability by default, even for root; run with `--cap-add=SYS_NICE`. Without it: `Operation not permitted`.
- Slide 3: Safety net -- `/proc/sys/kernel/sched_rt_runtime_us` is 950000 of a 1000000 µs period: real-time threads together get at most 95% of each second.
- Slide 4: The probe -- A thread sleeps to an absolute deadline every 1 ms (`clock_nanosleep`, `TIMER_ABSTIME`) and records how late it woke. The load is two `SCHED_OTHER` spinning threads pinned to the same cpu as the timed thread.
- Slide 5: The numbers -- `SCHED_OTHER` with 2 hogs: p50 51.2-51.3 µs, max 2992.1-2997.6 µs. `SCHED_FIFO` 80 with 2 hogs: p50 1.1-1.2 µs, max 20.9-99.2 µs.
- Slide 6: Why the median is 50 µs -- `/proc/self/timerslack_ns` reads 50000: a normal thread lets the kernel fire its timer up to 50 µs late to batch wake-ups. Real-time threads get no slack.
- Slide 7: Why the worst case is about 3 ms -- EEVDF lets a running task keep the cpu up to its slice, about 3 ms here. For a 1 ms control loop, that is three missed periods.
- Slide 8: What FIFO does not fix -- Interrupts, kernel threads and non-preemptible kernel sections still run first.

### Key Takeaway
- `SCHED_FIFO` cut the worst-case wake-up under load by about 30x, but not to zero.

## Video 22.4: mlockall and Isolation (~8 min)

### Slides
- Slide 1: Page faults in a deadline -- A real-time thread touching a page for the first time takes a page fault. In L21's tax table, `malloc`+`free` of 64 B is 4.1 ns; of 1 MiB with every page touched, 630.8 ns.
- Slide 2: mlockall -- `mlockall(MCL_CURRENT | MCL_FUTURE)` faults in and pins every page mapped now and later. Usual first line of an RT `main()`, followed by touching the stack and pre-allocating buffers.
- Slide 3: The limit -- `RLIMIT_MEMLOCK` is 8192 KiB in a default container. A bare Python interpreter with this module loaded already maps 25 MB. Run with `--ulimit memlock=-1`.
- Slide 4: Not measured -- The wake-up table ran without `mlockall`; this lesson did not measure its effect on lateness.
- Slide 5: Isolation, explained not measured -- `isolcpus`, `nohz_full` and `rcu_nocbs` on the kernel command line; cpusets in cgroup v2 without a reboot; `PREEMPT_RT` makes most of the kernel preemptible. Each needs a change on a machine you may change.
- Slide 6: Pick whole cores -- `10-11` is one P-core and its HT sibling. Isolating cpu 10 alone leaves cpu 11 free to run anything on the same core.

### Key Takeaway
- `mlockall` moves page faults to startup; isolation removes what `SCHED_FIFO` cannot, and you measure it where you may change the host.
