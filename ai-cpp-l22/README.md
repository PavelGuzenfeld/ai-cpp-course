# Lesson 22: CPU Affinity, Hybrid Cores and Real-Time Scheduling

## Goal

Every benchmark in this course ran on *some* core, picked by the scheduler.
On a hybrid laptop that choice alone moves a compute-bound number by a third,
and on any machine the default scheduling policy decides how late a periodic
thread wakes up. This lesson makes both visible:

1. **Affinity** — pin a thread, and prove where it ran.
2. **Hybrid cores** — the same workload on a P-core, an E-core, and wherever
   the scheduler puts it.
3. **Real-time scheduling** — `SCHED_FIFO` against the default policy, idle
   and under a competing load. Then `mlockall`, and why page faults matter.
4. **Isolation** — `isolcpus`, `nohz_full`, cpusets and `PREEMPT_RT`. Explained
   with exact commands, **not measured here**.

Everything runs in an unprivileged Docker container. Nothing on the host is
changed: no kernel parameters, no sysctls, no governor.

## The machine every number below comes from

| | |
|---|---|
| CPU | Intel i7-12700H, hybrid |
| P-cores | 6 cores with HT: logical cpus `0-11` (`/sys/devices/cpu_core/cpus`) |
| E-cores | 8 cores, no HT: logical cpus `12-19` (`/sys/devices/cpu_atom/cpus`) |
| Power | on AC, `intel_pstate` active, governor `powersave`, EPP `balance_performance`, turbo on (`no_turbo` 0) |
| Kernel | 7.0.0, `PREEMPT_DYNAMIC` (not `PREEMPT_RT`), no `isolcpus` or `nohz_full` |
| Toolchain | g++ 16.0.1, Python 3.14.4, nanobind, `-O3` |
| Container | Docker 29, `--cap-add=SYS_NICE --ulimit memlock=-1` |
| Host load | Desktop session running. Wake-up, `cores` rows: 1-minute load average 1.6 at the start. `switch`, `core2core` and the Part 3 follow-up runs: 0.8-2.4 at the start of each run, no other container running. Our own spinning threads raise it during a run. |

The P-core figures are cpu 6, whose HT sibling is cpu 7; nothing of ours ran
on cpu 7. The E-core figures are cpu 16. These are the lab's defaults (the
middle cpu of each set), so `sched_lab.py` reproduces them without arguments.

`powersave` under `intel_pstate` active is HWP: the hardware picks the clock,
and an idle core starts slow. Every timed run in `cores` is preceded by
200 ms of the same work to let the clock rise first.

## Build and run

```bash
docker run --rm -it --cap-add=SYS_NICE --ulimit memlock=-1 \
    -v $(pwd):/workspace -w /workspace edge-ai-performance-aware-course
colcon build --packages-select nanobind-l22
source install/setup.bash
cd ai-cpp-l22
python3 sched_lab.py topology
python3 sched_lab.py pin --cpu 14
python3 sched_lab.py fifo --priority 10
python3 sched_lab.py mlock
python3 sched_lab.py cores      # about 5 s
python3 sched_lab.py wakeup     # about 25 s
python3 sched_lab.py wakeup --mlockall  # about 50 s
python3 sched_lab.py switch     # about 10 s
python3 sched_lab.py core2core  # about 5 s
python3 sched_lab.py handoff    # about 25 s
python3 sched_lab.py handoff --wait futex condvar atomic
pytest -v -rs .
```

Run the same container without `--cap-add=SYS_NICE` and without
`--ulimit memlock=-1` to see both refusals. The tests cover both sides and skip
the side your container cannot reach, with the reason.

## Part 1: Affinity

Three ways to pin, from outside in:

```bash
taskset -c 14 python3 app.py        # a new process, all its threads
taskset -cp 14 <pid>                # an existing process (main thread only)
docker run --cpuset-cpus=12-19 ...  # the whole container
```

From code, `sched_setaffinity(0, ...)` pins the calling thread (Python:
`os.sched_setaffinity(0, {14})`). For a `std::thread` you already hold, use its
native handle:

```cpp
std::thread worker(body);
cpu_set_t set;
CPU_ZERO(&set);
CPU_SET(14, &set);
pthread_setaffinity_np(worker.native_handle(), sizeof(set), &set);
```

The thread may already be running somewhere else when that call lands. The
kernel migrates it before it next runs, so `sched_native.pinned_thread_cpu`
holds the body on a flag until the pin returns, then records where it is.

**Reading which core a thread ran on:**

- `sched_getcpu()` from inside the thread. Only true at that instant.
- `ps -L -o tid,psr,comm -p <pid>` — `psr` is the cpu each thread last ran on.
- `/proc/<pid>/task/<tid>/stat`, field 39 — the same number, scriptable.
- `taskset -cp <pid>` — the allowed set, not where it ran.

```
$ python3 sched_lab.py pin --cpu 14
pinned thread ran on cpu 14 (E-core)
$ python3 sched_lab.py pin --cpu 30
pin to cpu 30 failed: Invalid argument
```

`EINVAL` means the set holds no cpu this process may use: offline, absent, or
outside the container's cpuset. A cpu number at or past `CPU_SETSIZE` (1024)
is refused before the syscall, because `CPU_SET` on it writes past the set.

## Part 2: Hybrid cores

`/sys/devices/cpu_core/cpus` and `/sys/devices/cpu_atom/cpus` are the P and E
sets. They exist only on a hybrid Intel part; `cpu_topology.core_types()`
returns `None` elsewhere. `lscpu --extended` shows the same split as
`MAXMHZ`: 4600-4700 on the P-cores, 3500 on the E-cores.

The workload is 100,000 steps of a dependent xorshift chain: registers only,
no memory traffic, one step waits on the last. Each repeat times 2000 runs of
it per configuration, the three configurations interleaved. Three repeats.

```
$ python3 sched_lab.py cores
```

| Config | cpu | Core type | p50 µs | p99 µs | max µs |
|---|---|---|---|---|---|
| pinned P | 6 | P-core | 127.9-128.0 | 141.6-150.9 | 157.3-282.2 |
| pinned E | 16 | E-core | 171.9 | 181.8-185.1 | 194.0-198.1 |
| unpinned | any | P-core in 100% of runs, all 3 repeats | 127.9-128.0 | 137.8-147.2 | 157.7-306.0 |

Ranges are min-max across the three repeats.

Read three things out of it.

**The E-core is 1.34× slower at the median for this workload** (171.9 against
128.0 µs). That is one workload. A memory-bound or vector-heavy one will give a
different ratio, so measure yours before you put a number in a budget.

**Unpinned landed on a P-core every time.** The kernel uses the hardware's
per-core capability hints to put a busy thread on a big core. It is a policy,
not a promise. With the P-cores busy, it will use an E-core. A benchmark that
does not say which core it ran on can be off by the ratio above with nobody
knowing.

**The E-core had the tighter tail.** Max 198.1 µs against 282.2 µs on the
P-core. The P-core cpu is shared with the desktop and its HT sibling is live.
We did not isolate which one caused the spikes. A faster core is not a more
predictable one.

## Part 3: Real-time scheduling

### SCHED_FIFO

`SCHED_OTHER` (the default, EEVDF on this kernel) shares the cpu fairly.
`SCHED_FIFO` does not share: a runnable FIFO thread runs until it blocks or a
higher-priority FIFO thread wants the cpu. Any `SCHED_OTHER` thread on that cpu
waits.

```bash
chrt -f 80 python3 app.py          # start under SCHED_FIFO 80
chrt -p <pid>                      # read a thread's policy
```

```cpp
sched_param const param{.sched_priority = 80};
pthread_setschedparam(pthread_self(), SCHED_FIFO, &param);  // this thread
sched_setscheduler(tid, SCHED_FIFO, &param);              // one thread by id, 0 = caller
```

From Python: `os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(80))`.

It needs `CAP_SYS_NICE` or a nonzero `RLIMIT_RTPRIO` (`ulimit -r`). Docker drops
the capability by default, even for root inside the container:

```
$ python3 sched_lab.py fifo                    # default container
SCHED_FIFO refused: Operation not permitted. Needs CAP_SYS_NICE (docker run --cap-add=SYS_NICE) or a nonzero RLIMIT_RTPRIO (ulimit -r).
$ python3 sched_lab.py fifo                    # --cap-add=SYS_NICE
thread runs SCHED_FIFO priority 10
```

The safety net: `/proc/sys/kernel/sched_rt_runtime_us` is 950000 of a
1000000 µs period on this host. Real-time threads together get at most 95% of
each second, so a FIFO thread stuck in a loop cannot lock the machine for good.

### Wake-up lateness, measured

A thread sleeps to an absolute deadline every 1 ms (`clock_nanosleep`,
`TIMER_ABSTIME`) and records how far past the deadline it woke. 2000 samples a
repeat, three repeats, the four configurations interleaved.

**The load:** two threads spinning on the same xorshift chain, `SCHED_OTHER`,
pinned to the **same logical cpu** as the timed thread (cpu 6, a P-core). Load
on another cpu would measure nothing; the scheduler would just use a free one.

```
$ python3 sched_lab.py wakeup
```

| Policy, load | p50 µs | p99 µs | max µs |
|---|---|---|---|
| SCHED_OTHER, idle | 58.4-65.7 | 1004.2-1604.9 | 2705.4-3271.8 |
| SCHED_OTHER, 2 hogs | 51.2-51.3 | 53.0-55.0 | 2992.1-2997.6 |
| SCHED_FIFO 80, idle | 13.3 | 23.0-114.1 | 59.0-172.5 |
| SCHED_FIFO 80, 2 hogs | 1.1-1.2 | 2.6-17.8 | 20.9-99.2 |

All on cpu 6 (P-core). One-repeat runs on cpu 4 (P-core) and cpu 16 (E-core)
gave the same pattern: `SCHED_OTHER` idle p99 1030.2 and 638.0 µs, `SCHED_FIFO`
under 2 hogs p99 2.8 and 4.1 µs.

Read five things out of it. One counting rule first: the deadlines are absolute,
so one 3 ms stall makes about three late samples in a row, not one.

**The `SCHED_OTHER` median is the timer slack.** `/proc/self/timerslack_ns`
reads 50000 in the container. A normal thread lets the kernel fire its timer up
to 50 µs late to batch wake-ups. Real-time threads get no slack. That gap is in
every `SCHED_OTHER` row, loaded or not.

**`SCHED_OTHER` worst case is about 3 ms, idle or loaded.** The max sits at
2992-2998 µs in all three loaded repeats. EEVDF lets a running task keep the
cpu up to its slice, and the base slice here works out to 0.75 ms ×
(1 + log2(8)) = 3 ms (derived from the kernel's scaling rule; debugfs, where
it is readable, needs root). For a 1 ms control loop, that is three missed
periods.

**Idle `SCHED_OTHER` has the worst p99 of all**: 1004.2-1604.9 µs, 18-30× the
loaded p99. Idle here means none of *our* threads on cpu 6; the desktop still
runs there. `SCHED_FIFO` on the same idle cpu stayed under 173 µs. What the
follow-up runs below do and do not show about the cause is in
[Where the idle `SCHED_OTHER` p99 comes from](#where-the-idle-sched_other-p99-comes-from).

**`SCHED_FIFO` under load beat `SCHED_FIFO` idle.** p50 1.2 µs against
13.3 µs. When the cpu is idle the timer has to wake a sleeping core first; with
hogs it is already awake and the FIFO thread preempts one at once. A busy HT
sibling does the same job: p50 1.7-2.1 µs with cpu 7 spinning, against
4.2-13.7 µs with it idle (the follow-up runs below). So most of it is the
core being asleep, not cpu 6 itself. It also means
an RT benchmark on an idle machine is not a best case.

**`SCHED_FIFO` cut the worst case by 30× under load** (max 99.2 against
2997.6 µs, worst repeat each). It did not make it zero: interrupts, kernel
threads and non-preemptible kernel sections still run first. That remainder is
what Part 4 exists for.

### mlockall, and why page faults matter

A real-time thread that touches a page for the first time takes a page fault.
[L21](../ai-cpp-l21/)'s tax table prices it: `malloc`+`free` of 64 B is 4.1 ns,
the same of 1 MiB with every page touched is 630.8 ns, on this machine's
P-cores. That fault can land in the middle of a deadline.

`mlockall(MCL_CURRENT | MCL_FUTURE)` faults in and pins every page mapped now
and later, so they are never paged out. It is the usual first line of an RT
`main()`, followed by touching the stack and pre-allocating buffers, so the
faults happen at startup instead of in the loop.

It is bounded by `RLIMIT_MEMLOCK`, which is 8192 KiB in a default container:

```
$ python3 sched_lab.py mlock                   # default container
mlockall refused: Cannot allocate memory. memlock limit is 8192 KiB; run with docker run --ulimit memlock=-1 (or grant CAP_IPC_LOCK).
$ python3 sched_lab.py mlock                   # --ulimit memlock=-1
mlockall granted: VmLck: 25936 kB
```

A bare Python interpreter with this module loaded already maps 25 MB, three
times the default limit. The wake-up table above ran without `mlockall`. Its
effect on lateness is measured next.

### mlockall against wake-up lateness

Same probe, same load (two hogs on cpu 6), now each repeat runs every row
twice: first without, then with `mlockall(MCL_CURRENT | MCL_FUTURE)` held
(`sched_lab.py wakeup --mlockall`; the lock is dropped again between the two
groups). Cpu 6, P-core, 2000 samples a repeat, three repeats, ranges are
min-max over the repeats. Load average 0.9 at the start.

| Policy, load | mlockall | p50 µs | p99 µs | max µs |
|---|---|---|---|---|
| SCHED_OTHER, idle | no | 55.2-65.4 | 1694.0-2730.2 | 3093.1-3466.5 |
| SCHED_OTHER, idle | yes | 65.1-65.9 | 1892.7-2506.8 | 2945.8-3518.1 |
| SCHED_OTHER, 2 hogs | no | 51.3 | 53.4-54.3 | 2979.6-2992.7 |
| SCHED_OTHER, 2 hogs | yes | 51.3 | 53.6-63.2 | 1990.1-2991.3 |
| SCHED_FIFO 80, idle | no | 13.2-13.7 | 20.3-26.6 | 31.0-154.5 |
| SCHED_FIFO 80, idle | yes | 13.2-13.3 | 22.2-113.1 | 42.8-158.1 |
| SCHED_FIFO 80, 2 hogs | no | 1.2 | 4.6-20.7 | 26.2-121.6 |
| SCHED_FIFO 80, 2 hogs | yes | 1.2-1.3 | 3.8-7.9 | 15.9-26.6 |

**No effect outside the spread between repeats.** In every pair the two
ranges overlap. The one pair that looks different, `SCHED_FIFO` under load max
(26.2-121.6 against 15.9-26.6 µs), sits inside what the same row gave in other
runs on this machine (9.5-164.1 µs), so three repeats cannot call it.

This is the expected result for this probe, not a finding against `mlockall`.
After the first sample the timed loop touches no page it has not touched
before, so there is no fault left for the lock to remove. `mlockall` pays off
where a loop first touches new memory, which this probe never does. It also does
not change the 3 ms `SCHED_OTHER` worst case or the idle `SCHED_FIFO` tail,
which come from the scheduler and the core's idle state, not from paging.

### Where the idle SCHED_OTHER p99 comes from

The idle `SCHED_OTHER` row of the wake-up table has a p99 of 1.0-1.6 ms in the
first run and 1.4-2.7 ms in this session's runs. With one 1 ms period, a
p99 above 1 ms means more than one sample in a hundred was late by at least a
whole period. Same probe, `SCHED_OTHER, idle` row only, three repeats each,
cpu 6 unless stated. Load average 0.8-2.4 at the start of each run; the runs
marked "other containers" started with another container running on the
laptop.

| Change | Idle row p50 µs | p99 µs | max µs |
|---|---|---|---|
| none (two runs) | 53.3-65.4 | 1424.5-2730.2 | 2972.9-3670.8 |
| cpu 16, E-core | 68.6-69.1 | 232.2-1003.3 | 2607.0-3742.1 |
| cpu 16, E-core (other containers) | 55.7-68.0 | 1471.6-1828.0 | 3452.9-3822.2 |
| timer slack 1 ns (`--timerslack-ns 1`) | 5.7-15.2 | 1811.7-1945.1 | 3447.4-3944.5 |
| timer slack 1 ns (other containers) | 2.8-9.8 | 376.8-1483.0 | 2831.4-3537.6 |
| busy HT sibling, cpu 7 spinning (`--busy-cpu 7`) | 51.8-52.3 | 53.4-55.6 | 75.1-661.0 |
| busy HT sibling, cpu 7 (earlier run) | 51.9-52.6 | 53.6-122.7 | 74.4-1297.4 |
| busy other core, cpu 8 spinning (`--busy-cpu 8`) | 64.7-165.2 | 167.8-1067.9 | 877.6-3057.8 |
| busy other core, cpu 8 (earlier run) | 54.5-64.9 | 1016.7-1104.1 | 2992.3-3371.1 |

The timed thread's timer slack was 50000 ns in every row without the slack
flag and 1 ns with it (the probe reads it back with `PR_GET_TIMERSLACK`).

What the data supports:

- **Timer slack is not the cause of the tail.** Setting it to 1 ns moved the
  median from about 55-65 to 3-15 µs, the slack the lesson already named, and
  left the p99 at 0.4-1.9 ms.
- **A busy HT sibling removes the tail.** With cpu 7 spinning, the p99 fell to
  53-123 µs in both runs, six repeats, and the max fell to 0.07-1.3 ms. The
  timed thread still sleeps on cpu 6 and is still `SCHED_OTHER`. That is the
  same p99 as with two hogs on cpu 6 itself (53-63 µs).
- **Busy other core does not.** With cpu 8, a different P-core, spinning, the
  p99 stayed at 0.17-1.1 ms and the max at 0.9-3.4 ms. Keeping the package
  busy is not enough; it matters what cpu 6's own core is doing.
- **Not a P-core property.** The E-core gave 0.23-1.0 ms in a clean run and
  1.5-1.8 ms in one that started next to other containers, against 1.4-2.7 ms
  on the P-core. The two E-core runs disagree with each other by more than
  they disagree with the P-core, so three repeats cannot rank P against E.

What the first set of follow-up runs rejects: timer slack as the cause
(above). What it left open is settled further down, in the next subsection.

#### One variable at a time, interleaved

`wakeup` gained `--unpinned` (the timed thread may run on any cpu; idle rows
only) and now counts, among the samples at least half a period (0.5 ms) late,
how much of their lateness the thread spent runnable and waiting on a run queue
(`/proc/thread-self/schedstat`, second field, read after every wake-up). Seven
conditions, three rounds in the order below, each round three repeats of 2000
samples, so nine repeats per condition. Idle `SCHED_OTHER` rows only, ranges
are min-max over the nine. The 1-minute load average was 0.7-1.0 at the start
of each run and 1.1-1.6 five minutes in; our own spinning threads raise it.

| Condition | p50 µs | p99 µs | max µs |
|---|---|---|---|
| pinned cpu 6, P-core (baseline) | 55.5-66.0 | 208.6-2061.7 | 748.2-3300.2 |
| not pinned | 55.9-209.3 | 77.1-274.8 | 192.4-438.3 |
| pinned cpu 16, E-core | 68.9-212.8 | 86.5-1581.3 | 551.3-3840.1 |
| pinned cpu 6, cpu 7 (HT sibling) spinning | 21.9-52.2 | 52.5-58.5 | 71.5-2024.2 |
| pinned cpu 6, cpu 8 (other P-core) spinning | 51.6-162.3 | 56.4-883.0 | 165.9-3275.5 |
| pinned cpu 6, timer slack 1 ns | 14.9-15.7 | 31.1-1286.1 | 225.3-3491.4 |
| pinned cpu 6, period 10 ms, 500 samples | 81.7-202.7 | 220.8-2003.5 | 232.8-3556.8 |

| Condition | Late samples, rounds 1, 2, 3 (of 6000 each) | Run-queue wait in them |
|---|---|---|
| pinned cpu 6 | 121, 222, 23 | 62-69% |
| not pinned | 0, 0, 0 | n/a |
| pinned cpu 16 | 134, 13, 6 | 61-92% |
| cpu 7 spinning | 2, 3, 0 | 70-90% |
| cpu 8 spinning | 72, 9, 5 | 53-72% |
| timer slack 1 ns | 105, 5, 8 | 53-76% |

`SCHED_FIFO 80` on the idle cpu had no late sample in any of the rounds, pinned
or not.

What it shows:

- **Pinning the timed thread to one cpu moved the tail.** Unpinned, the p99
  stayed at 77-275 µs and the max at 192-438 µs in all nine repeats, and no
  sample in 18000 was half a period late. Pinned to cpu 6, the same thread
  had late samples in each round. In every round the unpinned p99 is below
  the pinned one.
- **Those late samples are mostly run-queue wait.** In the pinned rows 53-92% of
  the lateness in them is time the timed thread was runnable and not running.
  Something else held cpu 6 and the pinned thread could not go anywhere else.
  The unpinned thread can be moved to an idle cpu.
- **It drifts with time.** The baseline p99 was 0.26-1.8 ms in round 1, 1.6-2.1 ms
  in round 2 and 0.21-0.29 ms in round 3, with nothing of ours changed. A
  single run, or three repeats, cannot rank two conditions that differ by
  less than that. The unpinned result is clear because it is zero in every
  round; the E-core and cpu 8 rows overlap the baseline and rank nothing.
- **Ruled out:** timer slack (median down from about 60 to 15 µs, the p99 range
  unchanged), a busy other core (cpu 8, p99 up to 0.88 ms), the period length
  (10 ms sleeps still gave 0.22-2.0 ms), the core type (the E-core range
  overlaps the baseline) and `SCHED_FIFO` policy as a hardware effect (the
  same idle cpu with `SCHED_FIFO` has no tail).
- **A busy HT sibling again removed the p99** (52-59 µs in all nine repeats;
  one repeat still had a 2 ms max). That fits the same cause: with cpu 7 busy,
  the scheduler has less reason to put other work on cpu 6's core. We did not
  measure which tasks ran on cpu 6, so that is a reading, not a result.

What it does not settle: which task held cpu 6. A later trace does, see
[Tracing the holder](#tracing-the-holder-and-the-e-core-placement).

#### Which task held the cpu: tried without root

Not identified. What was tried on the Intel hybrid x86 laptop, i7-12700H class:

- **Scheduler trace.** `perf_event_paranoid` is 4, so unprivileged `perf sched`
  is off. A container with `--cap-add=PERFMON` and a read-only mount of
  `/sys/kernel/tracing` can read tracefs, but the image has no `perf`, the
  `sched` events are disabled (`events/sched/sched_switch/enable` is 0) and
  enabling them changes host-wide tracing state, which we do not do from a
  container.
- **A poll with no privilege.** `wakeup --holders` runs a sampler thread on
  another cpu, away from the timed cpu's core. While the idle `SCHED_OTHER`
  row runs it scans `/proc/*/task/*/stat` over and over and counts, per task
  name, the polls in which a thread of another process was runnable (`R`) with
  its last cpu equal to the timed cpu. It needs `docker run --pid=host` to see
  host tasks; inside the default container it only sees the container's own.
  One scan takes milliseconds and the holders are 0.5-3 ms, so it misses
  short holders and has no timestamp to line a task up with a late sample. A
  task it lists was runnable on that cpu at some poll: that is a candidate, not
  a cause.
- **No run was made.** The laptop's 1-minute load average stayed at 4-6 for
  twenty minutes (a game engine at about 140% of a cpu, browser and
  desktop processes), above the 1.0 we measure under, so `--holders` has not
  been run on an idle machine and the table above gets no new row.

The task is identified in [Tracing the holder](#tracing-the-holder-and-the-e-core-placement),
from tracefs events with timestamps. Still open, and not touched by the
above or by that trace: the remaining 8-47% of the late samples' lateness is not run-queue wait
(interrupts, timer programming, or idle exit); `irq:*` and `timer:*` trace
events on the same host would separate those. The `cpuidle` counters of cpu 6
cover whole runs of four configurations, not one row, so they cannot tell
deep-idle exit from the rest. We cannot change idle states, the tick, or the
governor from a container, so a deep-idle cause is not excluded for those
remaining samples. Isolating further needs a host where `isolcpus`, `nohz` or
`idle=poll` may be set. That is a Part 4 kind of change and was not made.
`wakeup` times a timer wake-up, not a thread-to-thread wake; that is the
`handoff` probe below. `SCHED_FIFO` on an unpinned thread was not measured.

#### Tracing the holder and the E-core placement

`sched_trace.sh` records `sched_wakeup`, `sched_wakeup_new`, `sched_switch` and
`sched_migrate_task` while one `sched_lab.py` subcommand runs. The timed thread
of `wakeup` and the waiter of `handoff` are named `l22-timed` when pinned and
`l22-unpinned` when not. It needs root and
a writable tracefs, and refuses otherwise. It enables the events in its own
tracefs instance and removes that instance on every exit, so the host's tracing
state stays as it was. It changes nothing else. Run one capture at a time, on
an idle host, with `sched_native` built for the host's `python3`:

```bash
sudo env PYTHONPATH="$PYTHONPATH" ./sched_trace.sh wakeup.trace wakeup --cpu 6 --hogs 0
sudo env PYTHONPATH="$PYTHONPATH" ./sched_trace.sh handoff.trace handoff --wait futex
./sched_trace_report.py wakeup.trace
./sched_trace_report.py handoff.trace --late-us 50
```

The report has five parts:

- **Late wakeups.** One row per wakeup of either name whose run-queue wait (its
  `sched_wakeup` to the `sched_switch` that runs it) is at least `--late-us`
  (default 500 µs, half of `wakeup`'s period). Columns: pid, the cpu it ran on,
  its core type from `cpu_topology.py`, the wait, and every task switched out
  on that cpu during the wait, as `comm:pid`.
- **Holders.** How many late wakeups each of those tasks appears in.
- **Totals.** Late wakeups out of all wakeups, and their summed and largest wait.
  Late here means run-queue wait only. Lateness from timer or idle exit is not
  in these events.
- **Placement.** One row per traced thread, and every config row starts a
  new one. Columns: name, prio (FIFO rows differ), wakeups, the core type of each
  wakeup's `target_cpu`, and `sched_migrate_task` counts by source and
  destination core type. In `handoff`, the `l22-unpinned` rows answer where
  the unpinned waiter lands.
- **Starts.** One row per traced thread the trace saw created: the cpu that
  created it, its first cpu, and how many cpus were idle then, per group of cpus
  sharing an L2. A cpu counts as idle once the trace shows it switching to idle.

Two captures on the laptop above, kernel 7.0.0-48, about 30 s each for both
probes, no overrun events. One had a game engine running (load average 2.6), one
did not (0.5 at the start). `trace_pipe` output has some torn lines, 0.45% in the
busy capture and under 0.02% in the idle one, so a count can be off by a few.

`wakeup --cpu 6 --hogs 0`, pinned to cpu 6, run-queue waits of at least 500 µs:

| | busy | idle |
|---|---|---|
| late wakeups | 199 of 20827 | 12 of 23985 |
| their summed wait | 341 ms | 20 ms |
| longest wait | 3.8 ms | 3.0 ms |
| `SCHED_OTHER, idle` p99, 3 repeats | 1.5-2.6 ms | 55-306 µs |

- **Busy: one program.** The game engine and the threads that appear with it
  held cpu 6 in 137 of the 199 late wakeups and 82% of the waited time. The
  tracer's own `cat` held it in 25, 5% of the time.
- **Idle: no single task.** The 12 waits are six short-lived commands started by
  other programs, three by threads of one desktop program, and one each by a
  system daemon, a security scanner and a developer tool. All 12 are in the
  first repeat; the other two have none.
- **So the tail is ordinary `SCHED_OTHER` work** that the scheduler put on cpu 6
  while the pinned thread could not move. `SCHED_FIFO` had no wakeup this late
  in either capture.
- **Why a hold lasts 1-3 ms:** 29 of the 199 busy waits are 2.3-2.5 ms.
  That looks like a scheduler time slice. We did not read the slice setting, so
  that is a reading, not a result.

`handoff --wait futex`, the unpinned waiter, six threads per capture:

- **The wakeup does not choose the E-core, it keeps it.** The waiter woke on
  the cpu it slept on in 11887 of 12000 idle handoffs and 11443 of 12000 busy
  ones. The idle capture has 12 migrations between core types in 12526 wakeups.
- **The start mostly decides.** The first cpu was an E-core for all six idle threads
  and five of six busy ones. Later moves are rare, but one is enough: a thread
  that moves to a P-core stays there as well, which is why the E-core share
  of a thread runs from 4% to 100%.

**Why a new thread starts on an E-core: that is where the most idle cpus are.**
At creation the kernel looks for the idlest group of cpus, and between groups
that both have room it takes the one with more idle cpus
([`update_pick_idlest`, v7.0](https://github.com/torvalds/linux/blob/v7.0/kernel/sched/fair.c#L10839)).
On this laptop four E-cores share an L2 and a P-core's two hyperthreads share
one, so an idle E-core group counts 4 and an idle P-core 2. Core speed is not
part of that comparison.

A capture of 120 thread starts, load average 0.75, no overrun events:

```bash
sudo env PYTHONPATH="$PYTHONPATH" ./sched_trace.sh newthread.trace handoff --wait futex --samples 200 --repeats 30
```

119 started on an E-core and one on a P-core. 118 started in a group that had the
most idle cpus or tied for it. An E-core group had 3 or 4 idle in every start,
so this capture alone cannot tell the rule from a plain preference for E-cores.

Keeping cpus busy can. Each row is 40 unpinned waiters from
`handoff --wait futex --samples 100 --repeats 20`, no root needed, with a
`taskset -c N` busy loop on each listed cpu:

| Busy cpus | Most idle, E-core group | Most idle, P-core | Started on an E-core |
|---|---|---|---|
| none | 4 | 2 | 40 of 40 |
| 12, 16 | 3 | 2 | 39 of 40 |
| 12-13, 16-17 | 2 | 2 | 0 of 40 |
| 12-14, 16-18 | 1 | 2 | 0 of 40 |
| 0, 2, 4, 6, 8, 10 | 4 | 1 | 40 of 40 |
| none, again | 4 | 2 | 40 of 40 |

The idle counts here are what the busy loops leave, not traced. The starts flip
to P-cores as soon as the E-core groups lose their lead, and the same six busy
loops on P-cores change nothing. In the tied row the kernel compares group
utilisation next, and the E-core groups are the busier ones. The laptop runs
Ubuntu's 7.0 kernel, whose source we did not compare with v7.0.

In practice: pin a latency-critical thread, or it starts wherever the idle count points
and then stays there.

### Context-switch latency

Two threads pinned to the same cpu hand a token back and forth, over a pipe
and over a futex (`FUTEX_WAIT`/`FUTEX_WAKE` directly). One round trip is two
context switches and two syscalls; the table gives half of it, timer reads
included. 2000 round trips a repeat after 100 warm-up ones, three repeats,
ranges are min-max over the repeats. Cpu 6 is a P-core and cpu 16 an E-core,
`SCHED_OTHER`, the HT sibling of cpu 6 idle. Load average 1.0 at the start.

```
$ python3 sched_lab.py switch
```

| Handoff | Core | p50 µs | p99 µs | max µs |
|---|---|---|---|---|
| pipe | P-core, cpu 6 | 1.3-1.6 | 1.5-2.0 | 8.7-20.9 |
| futex | P-core, cpu 6 | 0.8-0.9 | 1.0-1.1 | 5.3-10.4 |
| pipe | E-core, cpu 16 | 2.4-2.7 | 2.6-3.1 | 3.8-14.6 |
| futex | E-core, cpu 16 | 1.5-1.7 | 1.7-2.0 | 3.6-11.2 |

A switch costs about 0.8-1.6 µs on a P-core and 1.5-2.7 µs on an E-core. The
pipe is slower than the futex by the extra work in the pipe syscalls. The
E-core is about 1.7-1.9× slower on both. The worst case is 3.6 to 20.9 µs, not
the 3 ms of Part 3: that is the cost when the other thread is already runnable
and waiting, with no competing load and no timer in the way.

### Core-to-core latency

Two threads, each pinned to its own cpu, spin on one cache line: A stores a
value and spins until B stores it back. One-way is half a round trip.
Each batch is 1000 round trips timed once, so the clock cost is spread over the
batch; 200 batches a repeat, three repeats. The table gives the per-batch
min and median, and the max batch, as min-max over the repeats. Load average
0.9 at the start.

```
$ python3 sched_lab.py core2core
```

| Pair | Cpus | Median ns | Min ns | Max ns |
|---|---|---|---|---|
| P-P, HT siblings (same core) | 6, 7 | 21.9-23.6 | 20.5-23.5 | 26.9-37.0 |
| P-P, different cores | 6, 5 | 35.5-37.5 | 34.6-37.5 | 46.3-50.5 |
| P-E | 6, 16 | 37.4-38.8 | 37.3-37.4 | 47.4-49.8 |
| E-E, cpus 12-15 with each other (same L2) | 6 pairs | 62.0-70.4 | 62.7-67.3 | 70.5-96.5 |
| E-E, cpus 16-19 with each other (same L2) | 6 pairs | 61.6-71.0 | 62.7-66.9 | 69.9-150.0 |
| E-E, one of 12-15 with one of 16-19 | 16 pairs | 36.7-44.0 | 36.7-40.9 | 43.9-65.1 |

The E-E rows come from `core2core --all-e-pairs`: all 28 distinct pairs of the
eight E-cores, five repeats, run three times (fifteen repeats per pair).
Ranges are min-max over all fifteen and over the pairs in the group; the
max column is the largest batch seen (254.9 ns once, in the 12-15 group). The
cpus 12-15 share one L2 and so do 16-19 (`cache/index2/shared_cpu_list`).
Two E-cores that share an L2 cost about 1.8× the different-P-cores pair; two
E-cores in different L2 groups cost about as much as a P-core and an E-core.
Inside a group the six pairs do not differ from each other by more than the
repeat-to-repeat spread. The earlier single pair, 16 and 17, is a same-L2 pair
and agrees. Not measured: why the same-L2 pair is the slower one.

Siblings share the L1, so they are the closest pair. Two P-cores or a P-core
and an E-core cost about 1.6-1.7× that. Two E-cores in the same L2 group cost
the most, about 1.8× the different-P-cores pair.

### Thread-to-thread wake: spin against futex

Two threads. The waiter arms itself, then either spins on an atomic word
(`_mm_pause` loop) or blocks in `FUTEX_WAIT` on it. The waker sees the waiter
armed, busy-waits 200 µs so a futex waiter is really asleep, reads
`steady_clock`, stores the new value (and, for futex, calls `FUTEX_WAKE`). The
waiter reads `steady_clock` as soon as the spin sees the value or `FUTEX_WAIT`
returns. One-way latency is the second stamp minus the first. It includes the
`FUTEX_WAKE` syscall, the scheduler's wake-up of the waiter and a wake from
idle if the waiter's core had gone idle; it includes no handoff back, and the
clock read at each end is inside it. The waker is always pinned, to a different
core from the waiter's (cpu 5 for the P-core rows, cpu 15 for the E-core rows;
cpu 15 and cpu 16 are in different L2 groups). The waiter is pinned to cpu 6
or cpu 16, or left on any cpu.

```
$ python3 sched_lab.py handoff --repeats 5     # about 25 s
$ python3 sched_lab.py handoff --wait futex
```

Two batches in a row, each five repeats of 2000 handoffs after 100 warm-up
ones, so ten repeats per condition; ranges are min-max over the ten. Load
average 0.74 at the start of the first batch and 0.82 at the start of the
second (1.10 and 1.48 when they ended; our own spinning threads raise it, and
we rested 45 s between them). Three more batches were started at 2.09, 1.38 and
2.90 with a browser and a desktop indexer busy; they are not in the table.

| Waiter | Core | p50 µs | p99 µs | max µs |
|---|---|---|---|---|
| spin, pinned cpu 6 | P-core | 0.14-0.16 | 0.22-0.49 | 0.77-114.84 |
| futex, pinned cpu 6 | P-core | 1.57-3.27 | 27.31-568.68 | 244.18-3578.39 |
| spin, unpinned | P-core waker | 0.11-0.15 | 0.21-0.30 | 0.43-119.44 |
| futex, unpinned | P-core waker | 2.24-3.00 | 41.28-73.33 | 76.25-177.27 |
| spin, pinned cpu 16 | E-core | 0.12-0.15 | 0.29-1.15 | 2.04-15.98 |
| futex, pinned cpu 16 | E-core | 2.70-3.44 | 17.99-556.45 | 106.38-3579.48 |
| spin, unpinned | E-core waker | 0.12-0.15 | 0.22-0.55 | 0.55-123.08 |
| futex, unpinned | E-core waker | 2.13-3.55 | 42.73-518.05 | 76.73-3590.51 |

An unpinned waiter does not stay on the waker's core type. The cpu it woke on,
in the two batches (the E-core waker rows differ a lot between them):

| Waiter | Woke on a P-core | Woke on an E-core |
|---|---|---|
| spin, P-core waker | 99-100% | 0-1% |
| futex, P-core waker | 19-23% | 77-81% |
| spin, E-core waker | 10-89% | 11-90% |
| futex, E-core waker | 20-44% | 56-80% |

What it shows:

- **Spinning woke the waiter in 0.11-0.16 µs at the median, futex in 1.6-3.6
  µs,** about 10-30 times more, in all eight conditions and all ten repeats.
  The two ranges do not touch in any pair of rows.
- **The futex tail is much wider.** The pinned futex p99 was 18-569 µs and the
  max 0.1-3.6 ms. The spin p99 stayed under 1.2 µs. The spin max reached 115-123
  µs in three rows, once in a while, so a spinning waiter is not tail-free
  either.
- **Pinned P-core against pinned E-core did not rank.** The medians overlap
  for spin (0.14-0.16 against 0.12-0.15 µs) and for futex (1.6-3.3 against
  2.7-3.4 µs).
- **Pinned against unpinned did not rank either.** The medians overlap in every
  pair, and the unpinned futex p99 range on the P-core (41-73 µs) sits inside
  the pinned one (27-569 µs).
- **The unpinned futex waiter mostly woke on an E-core even with the waker on
  a P-core.** The unpinned rows mix core types and are not a P-core or E-core
  result. What a later run shows about it is in the next subsection.

The spin waiter burns its core the whole time it waits; the futex waiter
sleeps. That is the other side of this trade and it is not timed here.

Not measured: `SCHED_FIFO` waiters or wakers, isolated cores or `nohz_full`,
other kernels or CPUs, the waker's gap other than 200 µs, a waiter
that is not asleep when the waker fires, and power or idle-state control (which
we cannot set from a container; a futex waiter's core may have been in an
idle state). The three batches that ran under higher load gave the same
spin-against-futex ordering of the medians, but the tails moved (pinned
P-core futex p99 up to 802 µs), so treat the tail ranges as a baseline that
drifts.

### futex, condition_variable and atomic::wait, and where an unpinned waiter wakes

Same probe, three blocking waiters. `futex` calls `FUTEX_WAIT`/`FUTEX_WAKE`
directly. `condvar` waits on a `std::condition_variable` with a predicate; the
waker stores the value under the mutex, unlocks, then calls `notify_one`, so
its figure includes the waiter taking the mutex back. `atomic` is
`std::atomic<uint32_t>::wait` and `notify_one` (libstdc++ 16). For each
unpinned wakeup the probe also records the cpu the waiter was on just before
it armed, read with `sched_getcpu()` before it calls the wait. It also records each waiter thread's first cpu and the 100 warm-up wakeups, and splits the wakeups that changed cpu by direction (P to E, E to P, P to P, E to E). Those figures are pending: they are not measured yet on the hybrid-core x86 laptop (P and E cores), and the tables below predate them.

```
$ python3 sched_lab.py handoff --wait futex condvar atomic --repeats 5
```

Two batches in a row, each five repeats of 2000 handoffs after 100 warm-up
ones, the three waiters interleaved, so ten repeats per condition; ranges are
min-max over the ten. Load average 0.82 at the start of the first batch and
0.85 at the start of the second (1.07 and 0.90 when they ended), no other
container running. The waker is pinned as above.

| Waiter | Core | p50 µs | p99 µs | max µs |
|---|---|---|---|---|
| futex, pinned cpu 6 | P-core | 1.48-1.93 | 13.61-637.82 | 39.23-3504.37 |
| condvar, pinned cpu 6 | P-core | 1.78-2.21 | 15.99-176.31 | 31.28-3181.40 |
| atomic, pinned cpu 6 | P-core | 1.54-1.67 | 14.70-143.16 | 258.55-3388.29 |
| futex, unpinned | P-core waker | 1.80-2.63 | 16.10-60.59 | 25.59-168.33 |
| condvar, unpinned | P-core waker | 2.84-3.00 | 20.49-60.12 | 47.30-166.37 |
| atomic, unpinned | P-core waker | 1.73-2.56 | 16.58-57.69 | 50.37-184.26 |
| futex, pinned cpu 16 | E-core | 2.52-3.85 | 15.90-216.83 | 23.42-2966.85 |
| condvar, pinned cpu 16 | E-core | 3.10-3.30 | 19.39-531.28 | 33.91-4094.43 |
| atomic, pinned cpu 16 | E-core | 2.59-2.77 | 15.55-17.96 | 18.25-2861.14 |
| futex, unpinned | E-core waker | 1.84-2.79 | 16.00-58.88 | 22.04-281.13 |
| condvar, unpinned | E-core waker | 2.41-3.30 | 20.79-68.62 | 53.80-2819.42 |
| atomic, unpinned | E-core waker | 2.44-2.84 | 16.61-57.12 | 48.95-148.66 |

Where the unpinned waiter woke, each batch 10000 wakeups per row:

| Waiter | Woke on an E-core, batch 1, 2 | Woke on the cpu it armed on |
|---|---|---|
| futex, P-core waker | 90%, 74% | 98.7%, 99.5% |
| condvar, P-core waker | 95%, 88% | 99.2%, 99.6% |
| atomic, P-core waker | 63%, 100% | 99.0%, 99.8% |
| futex, E-core waker | 78%, 72% | 98.7%, 99.7% |
| condvar, E-core waker | 75%, 69% | 98.6%, 99.4% |
| atomic, E-core waker | 82%, 99% | 98.7%, 99.5% |

What it shows:

- **All three blocking waiters mostly woke on an E-core when unpinned**, 63-100%
  of wakeups, with the waker on either core type. The share is not a property
  of the waiter type: `atomic` gave 63% in one batch and 100% in the next.
- **Consecutive wakeups landed on the same cpu.** In 98.6-99.8% of wakeups the
  waiter woke on the cpu it was on just before it armed, which is where the
  previous wakeup put it: the waiter runs only microseconds between the two
  reads. So the core class changed in at most 0.2-1.4% of wakeups, or before
  the first timed one. Each repeat starts a fresh thread; `handoff --wait` now
  reports its first cpu and the warm-up wakeups, but the batches above did not.
- **`condition_variable` had the higher median when pinned**: 1.78-2.21 against
  1.54-1.67 µs for `atomic::wait` on cpu 6, and 3.10-3.30 against 2.59-2.77 µs
  on cpu 16. The ranges do not touch in either pair. Against the direct futex
  they overlap on both cpus. Unpinned with a P-core waker, `condition_variable`
  was above both others (2.84-3.00 against at most 2.63 µs); with an E-core
  waker all three overlap.
- **The tails mostly do not rank.** Every pinned row reached a max of 2.9-4.1 ms
  in some repeat, for all three waiters. The p99 ranges overlap in every pair
  but one: pinned on cpu 16, `atomic::wait` stayed at 15.55-17.96 µs against
  19.39-531.28 µs for `condition_variable`.

What each waiter calls, from `strace -f` (6.19) in the default container, no
extra flag, 120 rounds on two pinned cpus, libstdc++ 16:

```bash
strace -f -o atomic.trace python3 -c 'import os, sched_native as sn; a, b = sorted(os.sched_getaffinity(0))[:2]; sn.handoff_latency_ns("atomic", a, b, 20)'
```

- **`condition_variable`**: 120 `futex(FUTEX_WAIT_BITSET_PRIVATE|FUTEX_CLOCK_REALTIME)`
  and 121 `FUTEX_WAKE_PRIVATE` in the waiter thread, one of each per round.
- **`atomic::wait`**: 480 `sched_yield` and 120 `futex(FUTEX_WAIT_PRIVATE)`, four
  yields then one wait per round. No futex call before the block; it yields
  first.
- **Direct futex**: one `FUTEX_WAIT_PRIVATE` per round.
- Each waiter's wait call was entered and returned 0 every round. That the
  waiter blocked in the timed runs is not shown: strace slows both threads.

What the data does not explain:

- **Which scheduler decision put the waiter on an E-core.** The probe reads the
  cpu at two points per round; it did not see the thread's first placement
  or the warm-up wakeups in the batches above, nor does it see the scheduler's
  reason. Those batches do not tell whether a wakeup in that stretch moved the
  thread or it started there; the first-cpu and warm-up tables answer that once
  measured. Answering it needs `sched:sched_wakeup`, `sched_migrate_task`
  and `sched_switch` trace events, which this container cannot enable (see
  [Which task held the cpu](#which-task-held-the-cpu-not-identified-here)).
- **The 0.2-1.4% of wakeups that did change cpu.** Not split by direction or
  cause in the batches above; the probe now splits them by direction, pending a measured run.
- **Why the E-core share moves between batches.** Two batches about a minute
  apart gave 63% and 100% for the same row.

## Part 4: Isolation — not measured here

Each of these needs a kernel command-line change, a cgroup change on the host,
or a different kernel. None was authorised on the machine above, so none is
measured. The commands are exact; the effect is for you to measure on a
machine you may change.

**`isolcpus`** removes cpus from the general scheduler. Only threads pinned
there run there.

```bash
# /etc/default/grub: append to GRUB_CMDLINE_LINUX_DEFAULT, then:
#   isolcpus=domain,managed_irq,10-11 nohz_full=10-11 rcu_nocbs=10-11
sudo update-grub && sudo reboot
cat /sys/devices/system/cpu/isolated     # 10-11
```

**`nohz_full`** stops the scheduler tick on a cpu running a single task, so
a busy-polling RT thread is not interrupted by the periodic tick.
`rcu_nocbs` moves RCU callbacks off those cpus. Check with
`cat /sys/devices/system/cpu/nohz_full`.

**cpusets** (cgroup v2) do the same without a reboot, and can be undone:

```bash
sudo systemctl set-property --runtime user.slice AllowedCPUs=0-9
sudo systemctl set-property --runtime system.slice AllowedCPUs=0-9
sudo systemctl set-property --runtime init.scope AllowedCPUs=0-9
sudo systemd-run --scope --slice=rt.slice -p AllowedCPUs=10-11 ./rt_app
docker run --cgroup-parent=rt.slice --cpuset-cpus=10-11 ...
echo 3ff | sudo tee /proc/irq/default_smp_affinity          # hex mask: cpus 0-9
echo 0-9 | sudo tee /proc/irq/<n>/smp_affinity_list         # one existing IRQ
```

The RT work goes in its own slice, `rt.slice`, because a child cgroup can
only use cpus its parent allows. With Docker's `systemd` cgroup driver (this
host's), containers live under `system.slice` by default, which the second
line just limited to 0-9; `--cgroup-parent` moves the container out of it.

Pick whole cores: `10-11` is one P-core and its HT sibling. Isolating cpu 10
alone leaves cpu 11 free to run anything on the same core.

**`PREEMPT_RT`** makes most of the kernel preemptible, including interrupt
handlers (they become threads with their own priority). That shrinks the
residual worst case left after `SCHED_FIFO`. It has been in mainline since
6.12; on Ubuntu, `sudo pro enable realtime-kernel` installs the packaged one.
Check with `cat /sys/kernel/realtime` (prints `1`; absent on this host) or
`uname -v`. Measure it with `cyclictest -m -p 80 -t1 -a 10 -i 1000 -D 60`
from `rt-tests`, same idea as `sched_lab.py wakeup`.

## What You Learned

- A benchmark that does not say which core it ran on is missing a variable.
  On this hybrid laptop the same workload is 1.34× slower on an E-core
- Unpinned work went to P-cores every time here. That is scheduler policy, not
  a guarantee, and it changes when the P-cores are busy
- `pthread_setaffinity_np(t.native_handle(), ...)` pins a `std::thread`;
  `sched_getcpu()` and `psr` tell you where it actually ran
- `SCHED_OTHER` wake-ups carry 50 µs of timer slack at the median and up to a
  scheduler slice (about 3 ms here) at the worst
- `SCHED_FIFO` needs `CAP_SYS_NICE`, which Docker drops; with it, the worst
  wake-up under load fell from 3 ms to under 0.1 ms
- An idle cpu is not the best case for wake-up latency: the core has to wake
  first
- `mlockall` moves page faults to startup; the default 8 MiB memlock limit is
  smaller than a Python process. It changed no wake-up number here: the probe
  loop touches no new page
- A context switch costs about 0.8-1.6 µs on a P-core and 1.5-2.7 µs on an E-core;
  a cache line between two cores 22-71 ns, closest between HT siblings
- The idle `SCHED_OTHER` p99 tail (up to 2 ms) is not timer slack. It goes away when
  the thread is not pinned or the HT sibling is busy: mostly run-queue wait on the pinned cpu
- An unpinned blocking waiter woke on the cpu it went to sleep on 99% of the time;
  here that was mostly an E-core, for futex, `condition_variable` and `atomic::wait` alike
- `isolcpus`, `nohz_full`, cpusets and `PREEMPT_RT` remove what `SCHED_FIFO`
  cannot. They need kernel or host changes, so measure them where you may
  make those

## Exercises

1. **Find your machine's ratio.** Run `cores` on your own machine. Then change
   the workload to stream through a 64 MiB array. Does the P/E ratio grow or
   shrink, and why?
2. **Make unpinned go to an E-core.** Start six busy loops pinned to the six
   P-cores' first threads, then run `cores`. What share of unpinned runs
   lands on an E-core now?
3. **Separate the slack from the scheduler.** `wakeup --timerslack-ns 1` sets
   the slack of the timed thread. Which `SCHED_OTHER` numbers move on your
   machine, and does a busy sibling (`--busy-cpu`) move the p99?
4. **Break the RT safety net, safely.** In a container with `SYS_NICE`, run a
   `SCHED_FIFO` busy loop pinned to one cpu for 3 s and watch `top` for that
   cpu. What fraction does it get, and which file sets it?
5. **Fill in section 6 of [L21's machine model](../ai-cpp-l21/machine_model.md)**
   for your machine: timer wake jitter and the effect of pinning come from this
   lesson, context switch from `switch` and core-to-core from `core2core`.
6. **On a machine you may change**, isolate one whole core with a cpuset and
   rerun `wakeup --cpu <it>`. Then try `isolcpus` + `nohz_full`. Report the
   max, not the median.

## Lesson Files

| File | Description |
|------|-------------|
| [sched_native.cpp](sched_native.cpp) | Pinning by native handle, `SCHED_FIFO`, `mlockall`, the timed workload, the wake-up probe, the context-switch and core-to-core ping-pongs, the spin, futex, `condition_variable` and `atomic::wait` handoff |
| [sched_lab.py](sched_lab.py) | The CLI: `topology`, `pin`, `fifo`, `mlock`, `cores`, `wakeup`, `switch`, `core2core`, `handoff` |
| [cpu_topology.py](cpu_topology.py) | P/E split and power state from sysfs, read-only |
| [sched_trace.sh](sched_trace.sh) | Root only: records four sched tracepoints in a private tracefs instance while one `sched_lab.py` subcommand runs |
| [sched_trace_report.py](sched_trace_report.py) | Reads that trace: late wakeups of `l22-timed` and `l22-unpinned`, who held the cpu, where each thread started, landed and migrated |
| [CMakeLists.txt](CMakeLists.txt) | Build configuration (`NOMINSIZE` so `-O3` is not overridden) |
| [test_sched.py](test_sched.py) | Through the CLI: where a pinned thread ran, both sides of `SCHED_FIFO` and `mlockall`, sysfs parsing, the labels of every measured row |

Depends on [L6](../ai-cpp-l6/) (measurement) and [L15](../ai-cpp-l15/)
(threads). Fills the timer wake jitter, pinning, context-switch and core-to-core
rows of step 1.6 of [L21](../ai-cpp-l21/)'s machine model.

## Exercise: measure before pinning

Pinning is a claim that needs a baseline. Run it as a procedure, from the
lesson directory in the container from [Build and run](#build-and-run).

**1. Does pinning buy anything on an idle machine?**

```bash
python3 sched_lab.py topology
python3 sched_lab.py cores
```

Compare the `pinned P` and `unpinned` rows of the summary table. On a quiet
machine the unpinned thread lands on a P-core (the `core type` column says
so), and the two p50s match to within run-to-run noise. The laptop table in
Part 2 shows exactly that: 128.0 against 127.9-128.0 µs. If your p50s differ,
look at the `core type` column first: an unpinned run that was split across
core types is a placement effect, not a pinning effect. Then repeat with the
machine busy (a build running) and see whether the gap opens.

**2. What does a core pair cost?** Pick two cpus in the same cluster and two
in different clusters (`topology` lists the P and E sets; on other CPUs use
`lscpu --extended` and compare the `CORE` and cache columns). The expected
shape: a handoff between cpus in different clusters takes longer than within
one, because the cache line has to travel further.

`core2core` measures exactly this, one-way, for HT siblings, two P-cores,
P-E and E-E (Part 3). `cores --p-cpu A --e-cpu B` times the same workload on
two cpus, which shows whether the cores differ in speed, not what a handoff
between them costs.

**3. Wake a thread: condition variable or spin on a flag?** The expected
shape: a spin on a shared flag hands off faster than a condition variable
wake, and the waiting core burns 100% while it waits. `handoff --wait spin
condvar` times it (Part 3); add `futex` and `atomic` to compare the other
blocking waits. Compare p50 and p99 on your machine.

**Where to look.** The `core type` column of `cores` for where the unpinned
runs went. `p99` and `max` for the tail, not only p50. `ps -L -o tid,psr,comm`
for where a thread last ran. Report which cpus you used with every number.

**Reported on another machine, not measured in this repo.** Reported on an
Orin NX 16GB Super, JetPack 6.2, 40W, 2000 samples; not measured in this repo:
the same busy loop pinned against left to the OS differed by 1.0004x; a
core-to-core round trip was 224 ns within one cluster and 513 ns across
clusters (2.29x); a condition-variable wake took 3.5 µs against 0.16 µs
spinning on a flag, with one core waiting busy; the late wake-up after a 33 ms
sleep had p99 69 µs. Use them as the shape to expect, not as a target.
