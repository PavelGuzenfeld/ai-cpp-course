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
| Host load | 1-minute load average 1.6 at the start (desktop session running) |

The P-core figures are cpu 6, whose HT sibling is cpu 7; nothing of ours ran
on cpu 7. The E-core figures are cpu 16. These are the lab's defaults (the
middle cpu of each set), so `sched_lab.py` reproduces them without arguments.

`powersave` under `intel_pstate` active is HWP: the hardware picks the clock,
and an idle core starts slow. Every timed run in `cores` is preceded by
200 ms of the same work to let the clock rise first.

## Build and run

```bash
docker run --rm -it --cap-add=SYS_NICE --ulimit memlock=-1 \
    -v $(pwd):/workspace -w /workspace ai-cpp-course
colcon build --packages-select nanobind-l22
source install/setup.bash
cd ai-cpp-l22
python3 sched_lab.py topology
python3 sched_lab.py pin --cpu 14
python3 sched_lab.py fifo --priority 10
python3 sched_lab.py mlock
python3 sched_lab.py cores      # about 5 s
python3 sched_lab.py wakeup     # about 25 s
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
runs there. Candidates are desktop tasks holding cpu 6 for a slice, or the
cpu's sleep and clock state between wake-ups. Not isolated here.
`SCHED_FIFO` on the same idle cpu stayed under 173 µs.

**`SCHED_FIFO` under load beat `SCHED_FIFO` idle.** p50 1.2 µs against
13.3 µs. When the cpu is idle the timer has to wake a sleeping core first; with
hogs it is already awake and the FIFO thread preempts one at once. That fits
core sleep-state exit cost, which we did not measure directly. It also means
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
times the default limit. The wake-up table above ran without `mlockall`; this
lesson did not measure its effect on lateness.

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
  smaller than a Python process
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
3. **Separate the slack from the scheduler.** Add `prctl(PR_SET_TIMERSLACK, 1)`
   to the timed thread and rerun `wakeup`. Which `SCHED_OTHER` numbers move?
4. **Break the RT safety net, safely.** In a container with `SYS_NICE`, run a
   `SCHED_FIFO` busy loop pinned to one cpu for 3 s and watch `top` for that
   cpu. What fraction does it get, and which file sets it?
5. **Fill in section 6 of [L21's machine model](../ai-cpp-l21/machine_model.md)**
   for your machine: timer wake jitter and the effect of pinning come from this
   lesson; context switch and core-to-core latency are still yours to measure.
6. **On a machine you may change**, isolate one whole core with a cpuset and
   rerun `wakeup --cpu <it>`. Then try `isolcpus` + `nohz_full`. Report the
   max, not the median.

## Lesson Files

| File | Description |
|------|-------------|
| [sched_native.cpp](sched_native.cpp) | Pinning by native handle, `SCHED_FIFO`, `mlockall`, the timed workload and the wake-up probe |
| [sched_lab.py](sched_lab.py) | The CLI: `topology`, `pin`, `fifo`, `mlock`, `cores`, `wakeup` |
| [cpu_topology.py](cpu_topology.py) | P/E split and power state from sysfs, read-only |
| [CMakeLists.txt](CMakeLists.txt) | Build configuration (`NOMINSIZE` so `-O3` is not overridden) |
| [test_sched.py](test_sched.py) | Through the CLI: where a pinned thread ran, both sides of `SCHED_FIFO` and `mlockall`, sysfs parsing |

Depends on [L6](../ai-cpp-l6/) (measurement) and [L15](../ai-cpp-l15/)
(threads). Fills part of step 1.6 of [L21](../ai-cpp-l21/)'s machine model.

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

`sched_lab.py` has no subcommand that measures this. `cores --p-cpu A --e-cpu B`
times the same workload on two cpus, which shows whether the cores differ in
speed, not what a handoff between them costs. A core-to-core round-trip probe
needs new code and its own ticket.

**3. Wake a thread: condition variable or spin on a flag?** The expected
shape: a spin on a shared flag hands off faster than a condition variable
wake, and the waiting core burns 100% while it waits. The lab has no
subcommand for this either; `wakeup` measures how late a timer wake lands, not
how fast one thread wakes another. It needs a new probe and its own ticket.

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
