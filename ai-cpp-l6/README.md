# Lesson 6: Hardware-Level Latency & Throughput Measurement

Before you optimize anything, you must **measure** it. This lesson teaches you to measure
performance at the hardware level — CPU cache hierarchies, memory bandwidth, GPU async timing —
so you know exactly WHERE time is spent before changing a single line of code.

## Why Measure Before Optimizing

### Amdahl's Law

If a function takes 5% of total runtime, making it infinitely fast only saves 5%.
Amdahl's law tells us: **Speedup = 1 / ((1 - P) + P/S)** where P is the fraction
of time in the optimized section and S is the speedup factor.

If `keep_track()` in tracker_engine spends 80% of its time in inference and 10% each
in preprocess/postprocess, a 10x speedup to preprocess saves you 9% total. A 2x speedup
to inference saves you 40% total. Measure first.

### The 80/20 Rule

80% of execution time is typically spent in 20% of the code. In tracker_engine's hot loop,
the per-frame pipeline is: preprocess → inference → postprocess. You need to know which
stage dominates before optimizing any of them.

## Python Timing

### time.time() — Don't Use for Benchmarks

Wall-clock time. Resolution varies by OS (on Linux the clock is 1 ns but the float it returns steps ~240 ns, ~15ms on Windows).
Subject to NTP adjustments — the clock can jump backward.

### time.perf_counter_ns() — Use This

Monotonic, high-resolution. Returns nanoseconds as an integer. No float precision loss.
Best choice for measuring code sections in Python.

```python
import time
start = time.perf_counter_ns()
do_work()
elapsed_ns = time.perf_counter_ns() - start
```

### timeit — Use for Micro-benchmarks

Runs code many times, disables GC, returns minimum time. Good for comparing two
implementations of the same function. Not suitable for profiling a pipeline.

```python
import timeit
t = timeit.timeit("sum(range(1000))", number=10000)
```

## C++ Timing

### std::chrono::steady_clock — The Default Choice

Monotonic, not affected by system clock changes. Use this for production timing.

```cpp
auto start = std::chrono::steady_clock::now();
do_work();
auto elapsed = std::chrono::steady_clock::now() - start;
auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
```

### std::chrono::high_resolution_clock

May or may not be monotonic (implementation-defined). On most Linux systems, it's
an alias for steady_clock. On some platforms it's an alias for system_clock.
Prefer steady_clock explicitly.

### RDTSC — Cycle-Level Precision

Read Time Stamp Counter. Returns CPU cycle count. Sub-nanosecond precision.
Caveats: frequency scaling, core migration, not portable. Use for micro-benchmarks
only, never for wall-clock timing.

```cpp
#include <x86intrin.h>
uint64_t start = __rdtsc();
do_work();
uint64_t cycles = __rdtsc() - start;
```

## Cache Measurement

Modern CPUs have a memory hierarchy:

| Level | Typical Size | Typical Latency |
|-------|-------------|-----------------|
| L1    | 32-64 KB    | ~1 ns (4 cycles) |
| L2    | 256-512 KB  | ~4-7 ns         |
| L3    | 4-32 MB     | ~10-20 ns       |
| RAM   | GBs         | ~60-100 ns      |

Those are textbook figures. The point of this lesson is that you measure your
own. `cache_explorer.py` on the two platforms this course targets:

| Array size | x86-64 seq | x86-64 rand | Jetson seq | Jetson rand |
|---|---|---|---|---|
| 4 KB | 1.69 | 1.20 | 3.47 | 2.80 |
| 32 KB | 1.68 | 1.24 | 3.34 | 2.69 |
| 64 KB | 1.64 | 3.42 | 3.34 | 2.72 |
| 128 KB | 1.63 | 3.42 | 3.35 | 8.36 |
| 1 MB | 1.66 | 8.26 | 3.36 | 12.56 |
| 4 MB | 1.65 | 15.79 | 3.36 | 35.03 |
| 8 MB | 1.62 | 16.81 | 3.36 | 136.25 |
| 64 MB | 1.63 | 100.23 | 3.35 | 210.31 |
| 256 MB | 1.63 | 107.86 | 3.35 | 226.46 |

ns per access. x86-64 is an i7-12700H, pinned to a P-core with `taskset -c 0`,
g++ 16; Jetson is an Orin NX 16GB Super (Cortex-A78AE, 8 cores) on
JP6.2 / R36.4.3, power mode 40W with the CPU clock capped at 1.50 GHz,
median of 3 runs of `cache_explorer.py`'s benchmark call, in the course's
Jetson image (g++ 14.3, CUDA 12.6, Python 3.10.12).

The same benchmark on an Orin AGX (Cortex-A78AE, 12 cores, JetPack 6.2, MAXN),
which this repo measured:

| Array size | AGX seq | AGX rand |
|---|---|---|
| 4 KB | 2.58 | 2.20 |
| 32 KB | 2.56 | 2.06 |
| 64 KB | 2.56 | 2.08 |
| 128 KB | 2.57 | 7.69 |
| 1 MB | 2.58 | 10.81 |
| 4 MB | 2.59 | 23.25 |
| 8 MB | 2.58 | 145.99 |
| 64 MB | 2.58 | 223.10 |
| 256 MB | 2.57 | 241.07 |

ns per access, median of 5 runs of `run_cache_benchmark(iterations=5)`, pinned
to one core with `taskset -c 0`. Built with g++ 11.4 (`-O3 -march=native
-funroll-loops -ffast-math -std=c++2b`, the flags in `CMakeLists.txt` minus
`-flto`), compiled directly with nanobind 3.1.0 instead of through CMake, Python
3.10. Load average was 0.28 before and 0.57 after. Min to max across the 5 runs:
random 128 KB 6.61 to 10.34, 1 MB 8.62 to 12.48, 4 MB 22.20 to 34.23, 8 MB
139.99 to 149.61; sequential stayed within 2.55 to 2.73 everywhere. The
sequential column is g++ 11.4 here, so do not compare it with the g++ 16 x86-64
column above.

Cache sizes read from the board with `lscpu` and
`/sys/devices/system/cpu/cpu0/cache/index*`: L1d 64 KB per core, L2 256 KB per
core, L3 2 MB shared by cores 0 to 3 (three L3 instances, 6 MB in total). The
random cliff sits between 64 KB (2.08) and 128 KB (7.69), which matches the
64 KB L1d. Sequential is flat at 2.56 to 2.59 ns from 4 KB to 256 MB, so the
warning below applies to this board too.

For comparison, reported on an Orin NX 16GB, JetPack 6.2; not measured in this
repo: random 3.08 ns at 64 KB, 10.89 at 128 KB, 140.07 at 8 MB, 214.42 at
256 MB, sequential 3.35 flat.

Pin the run. The i7-12700H is a hybrid part and the numbers differ between its
two core types: on an E-core (`taskset -c 12`) the 4 KB row is 0.35 sequential
and 0.92 random, and 256 MB is 0.39 and 124.17. Do not read the sequential gap
as the core alone. The x86-64 sequential column is g++ 16, and the lesson
"Measuring Honestly" (ai-cpp-l23) found g++-16 reads 1.59 ns on a P-core where
g++-15 reads 0.22 ns on the same image, because g++-16 folds the `volatile`
load, add and store into one read-modify-write; on an E-core g++-16 reads 0.29.
Unpinned, the scheduler picks for you and can move the process halfway down
the table.

Two things in that table are worth more than the absolute numbers.

The random-access cliff lands in a different place. On x86 it is between 32 KB
and 64 KB; on the Orin it is between 64 KB and 128 KB, because the A78AE has a
64 KB L1d. A working set sized to fit L1 on your laptop spills to L2 on the
target, and nothing in the code changes to tell you.

The sequential column is a warning about the benchmark, not a result. On the
Orin it reads 3.3–3.5 ns at every size from 4 KB to 256 MB — a 65,536x span
(about 10^4.8), no step anywhere, including where the working set leaves L1, L2, L3
and lands in DRAM. A memory measurement that does not move when the memory it
touches changes is not measuring memory. Something else is setting the floor:
at 1.50 GHz, 3.35 ns is about 5 cycles per access, which is the cost of the
loop itself, so the prefetcher is hiding the whole hierarchy behind it.

Read that as the lesson rather than an annoyance. The random column is doing
its job precisely because it has cliffs in it; the sequential one is flat
because pointer-free striding is trivially predictable, and the honest
conclusion is that this lane bounds loop throughput, not latency. Before
quoting any number from a benchmark, check that it responds to the thing it
claims to measure — vary the work per access here and if ns/access does not
move, the loop is the answer. Exercise 5 does exactly that.

### How to Detect Cache Boundaries

1. Allocate an array of size S
2. Access every element (sequential or random)
3. Measure time per access
4. Increase S and repeat

When S exceeds L1 size, latency jumps. When it exceeds L2, another jump. This is
exactly what `cache_benchmark.cpp` does.

### Sequential vs Random Access

Sequential access benefits from hardware prefetching — the CPU predicts you'll read
the next cache line and fetches it before you ask. Random access defeats prefetching
and exposes true cache/memory latency.

### Stride Effects

Accessing every Nth byte reveals cache line structure. Stride < 64 bytes: multiple
accesses hit the same cache line. Stride = 64 bytes: one access per cache line.
Stride > 64 bytes: you skip cache lines, reducing spatial locality.

## Memory Bandwidth

Bandwidth = bytes transferred / time. Measure by reading/writing large arrays:

```cpp
size_t bytes = array_size * sizeof(int);
auto start = steady_clock::now();
for (size_t i = 0; i < array_size; ++i) sum += data[i];
auto elapsed = steady_clock::now() - start;
double gb_per_sec = bytes / elapsed_seconds / 1e9;
```

Typical values: DDR4 ~25-50 GB/s, DDR5 ~50-80 GB/s. But effective bandwidth
depends on access pattern — random access gets a fraction of peak.

## GPU Timing

### Why CPU Timers Don't Work for GPU

GPU operations are **asynchronous**. When you call a CUDA kernel or a PyTorch GPU
operation, the CPU returns immediately while the GPU is still working. A CPU timer
around a GPU call measures only the launch overhead, not the actual computation.

### torch.cuda.Event — The Correct Way

```python
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

start.record()
output = model(input_tensor)
end.record()

torch.cuda.synchronize()
elapsed_ms = start.elapsed_time(end)
```

`record()` inserts a timestamp in the GPU command stream. `elapsed_time()` returns
the time between two events in milliseconds. This measures actual GPU execution time.

### Warm-up Matters

The first GPU operation triggers CUDA context initialization, kernel compilation (for
JIT-compiled kernels), and memory allocation. Always run a few warm-up iterations
before measuring.

## Profiling Tools Overview

### [py-spy](https://github.com/benfred/py-spy) (Python)

Sampling profiler. Attaches to a running Python process without modifying code.
Shows which Python functions consume the most time. Low overhead.

```bash
py-spy top --pid <PID>
py-spy record -o profile.svg -- python my_script.py
```

### [perf stat](https://perf.wiki.kernel.org/) (Linux)

Hardware performance counters. Measures cache misses, branch mispredictions, IPC
(instructions per cycle). Tells you WHY code is slow at the hardware level.

```bash
perf stat ./my_program
# Shows: cycles, instructions, cache-misses, branch-misses
```

### `python -X perf` + `perf record` (Python 3.12+)

CPython's perf trampoline names Python frames in `perf record` output, so one
profile shows Python and C++ extension frames together.

```bash
perf record -F 999 -g -- python -X perf my_script.py
perf report --children --stdio -g none
```

`perf` is in the course image (Ubuntu `linux-tools-generic`). The kernel gates
it: the container needs `--cap-add=PERFMON --ulimit memlock=-1`. Measured on a
host with `kernel.perf_event_paranoid=4`; without those flags `perf record`
fails with `No permission to enable dummy:u event`, and with only `PERFMON` it
fails mapping pages.

Measured in the image (Python 3.14.4) on a script that calls
`sum(i * i for i in range(3_000_000))` five times. Trimmed; percentages move
between runs:

```
97.13%  25.74%  python   python3.14   [.] _PyEval_EvalFrameDefault
52.66%   0.00%  python   [JIT] tid 9  [.] py::work:/tmp/w.py
42.71%   0.00%  python   [JIT] tid 9  [.] py::work.<locals>.<genexpr>:/tmp/w.py
```

The `py::` rows are the trampoline's Python frame names.
`python -X perf -c 'import sys; print(sys.is_stack_trampoline_active())'` prints
`True`, and without the flag it prints `False`.

`profiling.sampling` is a sampling profiler in the stdlib from Python 3.15. It is
not in the course image yet.

### [nsys](https://developer.nvidia.com/nsight-systems) (NVIDIA Nsight Systems)

GPU profiler. Shows CPU/GPU timeline, kernel launches, memory transfers, synchronization.
Essential for understanding GPU pipeline stalls.

```bash
nsys profile python my_gpu_script.py
```

## Throughput vs Latency

### Latency: ms/frame

Time from input to output for a single frame. Matters for real-time systems like
tracker_engine where every frame must be processed before the next arrives.

### Throughput: frames/sec

Total frames processed per second. Can be higher than 1/latency if you pipeline
or batch operations.

### Little's Law

**L = λ × W** — the average number of items in a system (L) equals the arrival
rate (λ) times the average time each item spends in the system (W).

For a 3-stage pipeline (preprocess → inference → postprocess):
- If each stage takes 10ms, latency = 30ms
- But throughput = 1/10ms = 100 fps (pipelined)
- Pipeline has L = 3 frames in-flight at any time

### tracker_engine: Where Does Time Go?

In `keep_track()`, the hot loop looks like:
1. **Preprocess**: crop, resize, normalize (memory-bound, cache-sensitive)
2. **Inference**: neural network forward pass (compute-bound on GPU, memory-bound on CPU)
3. **Postprocess**: decode predictions, update state (usually cheap)

Measuring each stage separately tells you where to focus optimization effort.
The tools in this lesson let you do exactly that — with nanosecond precision from C++,
exposed to Python through [nanobind](https://github.com/wjakob/nanobind).

## The Harness Is Where the Bugs Are

A benchmark can be wrong in ways that look like a plausible result and are
never questioned. `harness_bugs.py` reproduces two measured bugs from this
course's source material (`gst-nvmm-cpp`), each as a runnable demo: the
wrong number first, then the fix.

### Bug 1: timing from the wrong start point

Wall-clock timing started at pipeline startup — folding in preroll plus
one-time GPU/engine warmup into every reported number. The skew is not a
constant offset: a fixed one-time cost is a large fraction of a short
clip's total and a small fraction of a long one's, so short clips look
disproportionately worse for no algorithmic reason, and cross-clip numbers
stop being comparable.

```python
run_pipeline_wrong_start(n_frames, startup_s, per_frame_s)    # clock starts before warmup
run_pipeline_correct_start(n_frames, startup_s, per_frame_s)  # clock starts at first real work
```

`TestWrongStartPointSkew` asserts the *shape* of the bug, not just that
the broken version is slower: the relative error the wrong start point
introduces at 5 frames is more than twice the relative error at 50 frames,
while the correct start point reports the same per-frame cost regardless
of length.

Measured at `startup_s=0.5`, `per_frame_s=0.01`, the skew is the same on both
platforms (Jetson: Orin NX 16GB Super, JP6.2, 40W, median of 3 runs, Python 3.10.12):

| clip length | x86-64 wrong / correct | Jetson wrong / correct | relative error |
|---|---|---|---|
| 10 frames | 60.154 / 10.074 ms | 60.119 / 10.061 ms | +497% |
| 100 frames | 15.090 / 10.175 ms | 15.066 / 10.058 ms | +50% |

Sub-millisecond agreement across the two platforms, which is the expected
result and the reason it is worth printing: this bug is arithmetic, not
hardware. The one-time cost is amortised over more frames, so the same broken
measurement makes the short clip look 6x worse than the long one while the
real per-frame cost is identical. Jetson's scheduler jitter does not blur it.

### Bug 2: an EMA of inter-arrival gaps over-reports on a bursty drain

An exponential moving average of the gaps *between* events weights every
event equally, regardless of how much wall-clock time it represents. When
a queue drains in a burst — ten items arriving almost simultaneously — the
EMA of those near-zero gaps stays low well after the burst has drained,
and the implied rate (`1 / EMA(gap)`) stays high to match. Counting events
in a fixed wall-clock window isn't fooled by this, because it weights
time, not events.

```python
timestamps = make_bursty_arrivals(burst_size=10, intra_burst_gap_s=0.001,
                                   inter_burst_gap_s=0.5, n_bursts=6)
ema_rate_estimate(timestamps, alpha=0.15)          # over-reports
count_window_rate_estimate(timestamps, window_s=0.5)  # does not
```

`TestEmaOverReportsOnBurstyDrain` pins the over-report to the 2-3x range
this course's source material measured for a real bursty drain, and
separately confirms a *steady* arrival stream doesn't trigger it at all —
the bug is specific to the burst shape, not the EMA formula in general.

### Warmup and steady state

Discarding a fixed "always skip the first 10" is a convention, not a
measurement. `choose_warmup_count()` instead looks at the data: it finds
the first point after which a run of samples all land within a tolerance
of their own median, and reports that as the warmup count. Applied to a
synthetic run with an inflated warmup hump, it finds exactly where the
hump ends; applied to already-stable data, it discards nothing.

### The one-stage-faster, system-slower case

Not reproduced here (it needs a GPU under real contention, which this
lesson's environment doesn't have), but worth stating because it inverts
the obvious choice: a compute mode that is faster in isolation for one
stage can be the wrong default for the whole system, if it monopolizes a
GPU that other stages also need. The locally optimal choice for the stage
you're benchmarking is not always the globally optimal choice for the
pipeline it lives in — pick the slower stage-level option if it leaves
the resource free for someone else's work.

### A checklist for reporting a number

Before writing a number in a commit message, a PR, or a README:

- **Hardware** — CPU/GPU model, not just "x86" or "Jetson"
- **Input size** — the shape/length that was actually measured
- **Iteration count** — how many repetitions the number is derived from
- **Warmup discarded** — how many samples, and how that count was chosen
- **Statistic used** — mean, median, p99 — and why that one, not another

A number missing any of these is not wrong, but it isn't reproducible
either, and "reproducible" is the whole point of measuring instead of
guessing.

## Build and Run

```bash
# Inside Docker container
cd /workspace
colcon build --packages-select hw_latency_measurement
source install/setup.bash

# Run the cache explorer
python3 ai-cpp-l6/cache_explorer.py

# Run the latency measurement demo
python3 ai-cpp-l6/measure_latency.py

# Run the full benchmark suite
python3 ai-cpp-l6/benchmark_measurement.py

# GPU timing (requires GPU, graceful fallback otherwise)
python3 ai-cpp-l6/gpu_timer.py
```

## Exercises

1. **Find your cache sizes**: Run `cache_explorer.py` and identify the L1, L2,
   and L3 boundaries on your machine. Compare with `lscpu | grep cache`.

2. **Stride experiment**: Modify the cache benchmark to test strides of 1, 16,
   64, 128, 256 bytes. At what stride does performance drop sharply? Why?

3. **Profile tracker_engine's hot loop**: Using the `LatencyTracker` class,
   instrument a simulated preprocess → inference → postprocess pipeline.
   Which stage dominates?

4. **GPU vs CPU timing discrepancy**: Time a PyTorch matmul using both
   `time.perf_counter_ns()` and `torch.cuda.Event`. Compare the results.
   Why are they different?

5. **Percentile analysis**: Collect 10,000 samples of a timing measurement.
   Is the distribution normal? What explains the p99 spikes?

6. **Prove the sequential lane is loop-bound**: the sequential column above is
   flat across a 65,536x span of array size. Add a second dependent operation per
   access and re-run. If ns/access barely moves, you were measuring memory; if
   it rises roughly in step, you were measuring the loop. Which is it, and
   what does that say about quoting the sequential number as a memory latency?

7. **Tile a frame across cores**: `tile_benchmark.cpp` splits a frame-sized
   buffer (12,441,600 bytes by default) into one strip per core, cuts each
   strip into N tiles, and runs 3 in-place passes over each tile with a barrier
   after every pass. It prints one row per tile count (1, 2, 4, 8, 16, 64, 256)
   with the columns `tiles`, `per_core_bytes` and `ms_per_frame`.

   ```bash
   g++ -O3 -std=c++2b -pthread tile_benchmark.cpp -o tile_benchmark
   ./tile_benchmark 12441600 $(nproc) 200
   ```

   Arguments are frame bytes, cores and frames; run it five times and take the
   median per row. Check the load first and say what else was running. Compare
   `per_core_bytes` with the L2 size from exercise 1. Expected shape: ms per
   frame falls while a tile fits the per-core L2, because passes 2 and 3 hit
   cache instead of memory, then rises again at tiny tiles because the barrier
   count grows (3 per tile per frame, so 192 at 64 tiles). Where the minimum
   lands, and whether there is a gain at all, depends on the kernel and the
   memory system: say which. Not provided: a GPU copy load running alongside,
   per-core pinning, or a one-core variant.

   Measured on an Orin AGX (JetPack 6.2, MAXN, 12 cores, CPU only, no GPU
   load, g++ 11.4 `-O3`, 200 frames, median of 5 runs, load average 0.80 before
   and 4.01 after, the after figure being this benchmark's own 12 threads):

   | Tiles per core | Per core | ms per frame |
   |---|---|---|
   | 1 | 1,036,800 B | 2.881 |
   | 2 | 518,400 B | 2.883 |
   | 4 | 259,200 B | 3.025 |
   | 8 | 129,600 B | 3.183 |
   | 16 | 64,800 B | 3.469 |
   | 64 | 16,200 B | 4.022 |
   | 256 | 4,050 B | 4.995 |

   On this board and this kernel (`+1` on every byte) the gain did not appear:
   1 and 2 tiles are the same and every smaller tile is slower, so the barrier
   cost is the only part of the expected shape that showed. Tiling not
   measured on an Orin NX here.

## What You Learned

- Always measure before optimizing (Amdahl's law)
- `time.perf_counter_ns()` is the right Python timer for benchmarks
- `std::chrono::steady_clock` is the right C++ timer
- CPU timers cannot measure GPU execution (use `torch.cuda.Event`)
- Cache boundaries are detectable by measuring access latency vs array size
- Throughput and latency are different metrics — pipelines can have high
  throughput despite high latency (Little's law)

## Lesson Files

| File | Description |
|------|-------------|
| [latency_timer.cpp](latency_timer.cpp) | RAII ScopedTimer with nanobind bindings |
| [cache_benchmark.cpp](cache_benchmark.cpp) | Cache hierarchy access pattern benchmarks |
| [measure_latency.py](measure_latency.py) | Python latency tracker with percentiles |
| [cache_explorer.py](cache_explorer.py) | Cache benchmark runner and visualizer |
| [gpu_timer.py](gpu_timer.py) | GPU timing with torch.cuda.Event wrapper |
| [profile_pipeline.py](profile_pipeline.py) | Pipeline profiling demonstration |
| [benchmark_measurement.py](benchmark_measurement.py) | Full measurement method benchmark suite |
| [harness_bugs.py](harness_bugs.py) | Wrong-start-point and bursty-EMA harness bugs, reproduced and fixed |
| [CMakeLists.txt](CMakeLists.txt) | CMake build configuration |
| [test_measurement.py](test_measurement.py) | Unit tests for timer and cache benchmarks |
| [test_integration_measurement.py](test_integration_measurement.py) | Integration tests for pipeline timing |
| [tile_benchmark.cpp](tile_benchmark.cpp) | Strip-tiled in-place passes with a barrier per pass, one row per tile count |
| [test_tile_benchmark.py](test_tile_benchmark.py) | Slice test: one row per tile count with the stated columns |
