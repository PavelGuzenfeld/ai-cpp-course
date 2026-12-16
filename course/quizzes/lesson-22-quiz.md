# Lesson 22 Quiz: CPU Affinity, Hybrid Cores and Real-Time Scheduling

## Q1: You already hold a `std::thread` named `worker`. How do you pin it to a cpu?

- a) `taskset -cp 14 <pid>`, which pins every thread of the process
- b) `sched_setaffinity(0, ...)` from the main thread
- c) `pthread_setaffinity_np(worker.native_handle(), sizeof(set), &set)` with the cpu set built by `CPU_ZERO` and `CPU_SET`
- d) `chrt -f 80` on the worker's thread id

**Answer: c)** The native handle gives `pthread_setaffinity_np` the thread to pin. `sched_setaffinity(0, ...)` pins the calling thread, so from the main thread it would pin the wrong one. `taskset -cp <pid>` pins the main thread only, and `chrt` sets a scheduling policy, not affinity.

## Q2: `python3 sched_lab.py pin --cpu 30` fails with `Invalid argument` (`EINVAL`). What does that mean?

- a) The set holds no cpu this process may use: offline, absent, or outside the container's cpuset
- b) The container lacks `CAP_SYS_NICE`
- c) The memlock limit is too low
- d) The thread was already running on another cpu

**Answer: a)** `EINVAL` from the affinity call means none of the requested cpus is usable by this process. A missing `CAP_SYS_NICE` produces `Operation not permitted` on `SCHED_FIFO`, and the memlock limit belongs to `mlockall`. A running thread is simply migrated before it next runs.

## Q3: On the lesson's i7-12700H, a dependent xorshift chain has a median of 128.0 µs pinned to a P-core and 171.9 µs pinned to an E-core. What should you conclude?

- a) Every workload is 1.34x slower on an E-core
- b) The E-core is slower on every metric, including worst case
- c) Unpinned work always lands on an E-core
- d) The E-core is 1.34x slower at the median for this register-only workload; a memory-bound or vector-heavy one gives a different ratio, so measure yours

**Answer: d)** 171.9 / 128.0 is about 1.34, and it is one workload. The README says to measure your own before putting a number in a budget. Unpinned runs landed on a P-core in 100% of runs here, and the E-core's max (198.1 µs) was lower than the P-core's (282.2 µs).

## Q4: A thread is pinned with `taskset`. Which command shows which cpu each thread last ran on, rather than the set it is allowed to run on?

- a) `taskset -cp <pid>`
- b) `ps -L -o tid,psr,comm -p <pid>`
- c) `cat /sys/devices/cpu_core/cpus`
- d) `chrt -p <pid>`

**Answer: b)** `psr` is the cpu each thread last ran on. `taskset -cp` reports the allowed set, not where it ran, the sysfs file lists the P-core cpus, and `chrt -p` reads the scheduling policy.

## Q5: In a default Docker container, `SCHED_FIFO` is refused with `Operation not permitted`, even for root. What fixes it?

- a) Running the process with `nice -n -20`
- b) Raising `RLIMIT_MEMLOCK` with `--ulimit memlock=-1`
- c) Pinning the thread to an E-core
- d) Granting `CAP_SYS_NICE` with `--cap-add=SYS_NICE`, or a nonzero `RLIMIT_RTPRIO`

**Answer: d)** `SCHED_FIFO` needs `CAP_SYS_NICE` or a nonzero `RLIMIT_RTPRIO`, and Docker drops the capability by default. The memlock limit only affects `mlockall`.

## Q6: The `SCHED_OTHER` wake-up median is about 51 µs under load, while `SCHED_FIFO` is about 1 µs. What explains the `SCHED_OTHER` floor?

- a) The 95% real-time runtime cap
- b) Page faults on the first touch of each page
- c) Timer slack: `/proc/self/timerslack_ns` reads 50000, so the kernel may fire a normal thread's timer up to 50 µs late to batch wake-ups
- d) The E-core's lower clock

**Answer: c)** The README ties the `SCHED_OTHER` median to the 50 µs timer slack, which real-time threads do not get. The 95% cap is `sched_rt_runtime_us`, which limits real-time threads, and the timed thread ran on a P-core.

## Q7: With two `SCHED_OTHER` hogs on the same cpu, the `SCHED_OTHER` wake-up max was about 3 ms. What does that mean for a 1 ms control loop?

- a) Nothing, because the median is 51 µs
- b) It can miss about three periods in a row, because EEVDF lets a running task keep the cpu up to its slice
- c) The loop is fine as long as it is pinned to a P-core
- d) The loop is fine because the deadlines are relative

**Answer: b)** The max sat at 2992-2998 µs in all three loaded repeats, and the slice works out to about 3 ms here. The deadlines in the probe are absolute, so one 3 ms stall makes about three late samples in a row.

## Q8: Why does `python3 sched_lab.py mlock` fail in a default container, and what is the fix?

- a) The default `RLIMIT_MEMLOCK` is 8192 KiB, smaller than the roughly 25 MB a bare Python interpreter with the module loaded maps; run with `--ulimit memlock=-1`
- b) `mlockall` needs `CAP_SYS_NICE`, so add `--cap-add=SYS_NICE`
- c) `mlockall` only works on E-cores
- d) The container has no swap

**Answer: a)** `mlockall(MCL_CURRENT | MCL_FUTURE)` is bounded by `RLIMIT_MEMLOCK`, 8192 KiB by default, and the refusal message says to use `--ulimit memlock=-1`. The 25 MB is three times that limit. `SYS_NICE` is for `SCHED_FIFO`.
