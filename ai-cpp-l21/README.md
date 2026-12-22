# Lesson 21: Speed-of-Light Budgeting

> Two disciplines, run in order. **Part 1** builds the *machine model*: a
> measured, contention-aware description of the hardware you actually have,
> done once per platform configuration. **Part 2** turns that model into a
> per-stage floor, a budget, and the ratio that decides whether optimising a
> stage is worth starting at all.

## Goal

[L6](../ai-cpp-l6/) teaches *how* to measure. [L10](../ai-cpp-l10/) teaches
*when* to optimise — profile first. Neither answers the question that decides
whether the effort is worth starting at all:

**How fast could this possibly go on this machine, and how far away are we?**

Without that number a profiler tells you where the time went, not whether it
had to go there. You end up tuning a kernel already at 85% of what the memory
system allows, or leaving one at 8% because it "looks fine". The ceiling is
what makes the difference visible, and the ceiling is a property of your
hardware under your contention — not of the datasheet.

## Why the datasheet is the wrong number

A datasheet figure describes one consumer, no operating system, and no
neighbours. Your stage has all three. Three results already measured elsewhere
in this course, each of which would be invisible from a spec sheet:

- [L7](../ai-cpp-l7/): a neighbour launching into the legacy default stream
  costs the victim **85–89×** in p99 — and the neighbour's own numbers are
  unchanged.
- [L7J](../ai-cpp-l7j/): a 1080p resize is 41% faster on the GPU in isolation
  and only **5% faster** than the VIC once six neighbours are loading the GPU
  (25% slower in one run of six).
- [L6](../ai-cpp-l6/): the random-access cache cliff sits at a different size
  on x86 than on an Orin NX, so a working set tuned to fit L1 on a laptop
  spills to L2 on the target.

None of those are things you look up. All of them change a design.

## The machine model

[`machine_model.md`](machine_model.md) is the artifact. Copy it, fill it in
once per platform *configuration* — a power-mode change or a BSP upgrade
invalidates it — and commit it next to the code it describes.

Two rules in that template do the real work:

**Every row carries a `method:` line.** A number without its method is
folklore. Someone will read the row in six months and need to know whether it
was a median or a mean, at what size, under what load.

**Every row passes a responsiveness check.** Vary the thing the row claims to
measure and confirm the number moves. This is not paranoia — L6's sequential
cache lane reads a flat 3.3–3.5 ns/access from 4 KB to 256 MB on an Orin NX. It
does not step when the working set leaves L1, L2, L3, or lands in DRAM,
because it is bound by the loop rather than by memory. Quoted as a memory
latency it would be wrong by any amount you like. A number that does not
respond to its own variable is measuring something else.

## Step 1.8: the tax

The section of the model this lesson measures directly, because it is the one
most often left out entirely. A *tax* is the fixed cost of crossing a
boundary — a syscall, an allocation, a lock, a wake, an FFI call. It does not
scale with the work on either side, which is exactly why it disappears from
per-byte reasoning and then dominates the profile.

Build and run:

```bash
cd /workspace
colcon build --packages-select nanobind-l21
source install/setup.bash
python3 ai-cpp-l21/measure_tax.py
pytest ai-cpp-l21/ -v
```

Measured, median of 5 runs, ns per crossing, x86 on the P-cores
(`docker run --cpuset-cpus=0-11`):

| Crossing | x86-64 (i7-12700H) | Orin NX 16GB Super (JP6.2, 40W) | ratio |
|---|---|---|---|
| syscall floor (`getpid`) | 107.6 | 305.3 | 2.8× |
| `clock_gettime`, vDSO | 12.4 | 52.0 | 4.2× |
| `clock_gettime`, forced syscall | 133.1 | 381.9 | 2.9× |
| `malloc`+`free`, 64 B | 4.1 | 21.5 | 5.2× |
| `malloc`+`free`+fault, 1 MiB | 630.8 | 706.5 | 1.1× |
| mutex lock+unlock, uncontended | 2.6 | 10.9 | 4.2× |
| pipe round trip, 1 B | 629.8 | 1297.8 | 2.1× |
| socketpair round trip, 1 B | 939.8 | 2407.4 | 2.6× |
| **nanobind call, one per item** | **15.7** | **48.1** | 3.1× |
| **nanobind call, one per batch** | **0.29** | **0.85** | 2.9× |

The Orin column is the median of 5 runs in the course Jetson image (g++ 14.3, Python 3.10.12; the x86 column is g++ 16, Python 3.14, so the nanobind rows also carry the interpreter difference); the nanobind per-item range is 47.9–48.5 ns.

The same probes on an Orin AGX, JetPack 6.2, MAXN, pinned with `taskset -c 2`,
5 runs of `measure_tax.py`, median of the 5 run values with min–max, ns per
crossing. Load average 0.00 on the board before the session and 0.30 at the
first run; it was 0.69 after the fifth, which is the runs themselves. Governor
`schedutil`, 1.96 GHz on the pinned core when read after the runs; thermal
state was not read. This build is g++ 11.4 `-O3 -std=c++2b` and nanobind 3.1.0
with Python 3.10.12, compiled directly rather than through `CMakeLists.txt`,
so the nanobind rows carry the compiler and interpreter difference. The ratio
is against the x86-64 column above.

| Crossing | Orin AGX (JP6.2, MAXN) | min–max | ratio to x86-64 |
|---|---|---|---|
| syscall floor (`getpid`) | 196.39 | 196.20–196.48 | 1.8× |
| `clock_gettime`, vDSO | 42.34 | 42.33–44.88 | 3.4× |
| `clock_gettime`, forced syscall | 257.98 | 257.22–258.92 | 1.9× |
| `malloc`+`free`, 64 B | 16.42 | 16.40–16.44 | 4.0× |
| `malloc`+`free`+fault, 1 MiB | 546.01 | 542.02–547.83 | 0.87× |
| mutex lock+unlock, uncontended | 8.68 | 8.68–8.69 | 3.3× |
| pipe round trip, 1 B | 902.33 | 900.33–917.08 | 1.4× |
| socketpair round trip, 1 B | 1752.99 | 1748.76–1817.17 | 1.9× |
| **nanobind call, one per item** | **36.46** | 36.36–36.69 | 2.3× |
| **nanobind call, one per batch** | **0.5208** | 0.5197–0.5216 | 1.8× |

On the AGX the batched call removes 98.6% of the per-item cost.

`measure_tax.py` prints two decimals, so a 2.4 against a 2.6 ns mutex shows.
One run on an Intel hybrid x86 laptop, i7-12700H class, load average about 1.5,
not pinned (a format check, not a replacement for the medians above):

```
crossing                                     ns
------------------------------------------------
syscall floor (getpid)                   108.26
clock_gettime, vDSO                       12.43
clock_gettime, forced syscall            134.25
malloc+free, 64 B                          4.06
malloc+free+fault, 1 MiB                 649.04
mutex lock+unlock, uncontended             2.74
pipe round trip, 1 B                     635.92
socketpair round trip, 1 B               957.31
nanobind call, one per item               16.08
nanobind call, one per batch             0.3016
(empty Python loop, per iter)              6.23
```

Read four things out of that table.

**The taxes are 2–5× higher on the Orin NX than on the laptop (1.4–4× on the AGX, except the page-fault row), and they are
higher by more than the clock ratio.** A design that crosses boundaries
frequently does not port; it degrades by a factor you cannot recover by
optimising the work between crossings.

**The vDSO is why a timer is not a syscall.** 12.4 ns against 133.1 ns for the
identical clock read. `clock_gettime` in a hot loop is fine; the same call
forced through the kernel is not. Measure before assuming a libc call is
cheap, and before assuming it is expensive.

**Faulting pages in is most of what a "big allocation" costs.** 64 bytes is
4.1 ns because the allocator has it on a free list. A megabyte touched once
per page is 630.8 ns, and that cost is per-frame if you allocate per-frame —
which is [L7](../ai-cpp-l7/)'s anti-pattern 2 priced.

**The lever on that fault cost is the page size.** A 6 MiB frame is
1536 faults at 4 KiB and 3 at 2 MiB. Two ways to get 2 MiB pages: transparent
huge pages (`madvise(p, n, MADV_HUGEPAGE)` on a 2 MiB-aligned region, subject
to `/sys/kernel/mm/transparent_hugepage/enabled`), or an explicit
`mmap(..., MAP_ANONYMOUS | MAP_HUGETLB, ...)`, which fails unless huge pages
are reserved (`vm.nr_hugepages`). Fewer faults also means fewer TLB entries
for a large buffer. This lesson does not measure it: `measure_tax.py` has no
huge-page row, and the saving on the Orin's kernel configuration is untested.
Add the row before you quote a number.

**The FFI crossing is the one that changes designs.** 15.7 ns per call becomes
0.29 ns per item when 200000 items go through one call: batching removes
**98%** of the per-item cost on both x86 and the Orin. A tracker that
calls into native code once per bounding box and one that calls once per frame
are not the same program with different constants — they are different
machines.

### Measuring a crossing without fooling yourself

The FFI row is easy to get wrong, so `measure_tax.py` does three things
deliberately:

- It measures the **same total work** both ways — `noop_batch(n)` loops `n`
  times inside C++ — so the difference is the boundary, not the body.
- It reports the **empty Python loop** alongside, because at 8.2 ns/iter on
  x86 the interpreter is half of the 15.8 ns difference. A "crossing cost"
  that silently includes the driving loop is not a crossing cost.
- It takes a **median of repeats**, not a single run or a mean.

If the per-call and per-batch numbers do *not* diverge, the probe is broken —
the compiler has hoisted something, or the body is dominating. `work_per_call`
is in the module for exactly that comparison: give the call a big enough body
and the crossing stops mattering, which is the other half of the rule.

### Pre-faulting: warming memory, not caches

[L2](../ai-cpp-l2/README.md#cache-warming-the-hft-pattern-that-usually-backfires)
warms CPU caches and mostly loses. The page-fault row above is the same
question one level down: a fresh page costs a fault on first touch, and you
can pay it before the hot path instead of inside it. `measure_tax.py` prints
the table below; `anon_first_touch` and `file_first_touch` in `tax_bench.cpp`
are the probes. The page-size lever is in the huge-page paragraph above and is
not repeated here.

Measured on an Intel hybrid x86 laptop (i7-12700H class), inside
`docker run --cpuset-cpus=0` (one P-core thread), governor `powersave`
(intel_pstate, turbo on, read from `/sys`), kernel 7.0, g++ 16 `-O3`, Python
3.14. Host load average was 0.98 when the run started and 1.49 when it ended.
5 repeats, min-max, ms for the whole region, 4 KiB pages, one write (anonymous)
or read (file) per page. "Warm-up" is the `mmap` call plus the mode's extra
work; "touch" is the first pass over the region afterwards.

Anonymous memory, fresh `mmap` each repeat:

| Region | Mode | Warm-up (ms) | Hot-path touch (ms) | Touch ns/page |
|---|---|---|---|---|
| 64 KiB | cold | 0.001–0.005 | 0.009–0.016 | 573.5 |
| 64 KiB | `MAP_POPULATE` | 0.006–0.010 | ~0.000 | 3.1 |
| 64 KiB | touch pass | 0.011–0.020 | ~0.000 | 1.4 |
| 64 KiB | `MADV_WILLNEED` | 0.003–0.005 | 0.009–0.011 | 574.1 |
| 64 MiB | cold | 0.004–0.006 | 13.461–15.025 | 821.6 |
| 64 MiB | `MAP_POPULATE` | 8.453–8.590 | 0.157–0.173 | 9.6 |
| 64 MiB | touch pass | 13.607–14.174 | 0.168–0.201 | 10.2 |
| 64 MiB | `MADV_WILLNEED` | 0.008–0.011 | 13.659–14.063 | 833.7 |

`MADV_WILLNEED` on anonymous memory is a no-op for pages that were never
faulted: `mincore` reports 0 of 16384 pages resident after it, and the touch
costs the same as cold. Do not use it to pre-fault. (1 MiB was measured too:
cold 633 ns/page, `MAP_POPULATE` warm-up 0.082–0.095 ms against 0.162–0.214 ms
for the cold touch.)

File-backed, `mmap` of a file, only that file's pages dropped with `fsync` +
`posix_fadvise(DONTNEED)` before each repeat (`mincore` confirmed 0 resident
for the cold rows; nothing system-wide is dropped):

| Region | Mode | Warm-up (ms) | Hot-path touch (ms) | Touch ns/page |
|---|---|---|---|---|
| 64 MiB | cold page cache | 0.012–0.015 | 29.219–40.986 | 1783.4 |
| 64 MiB | already resident | 0.007–0.009 | 0.700–0.771 | 42.7 |
| 64 MiB | `MAP_POPULATE` | 27.547–47.927 | 0.173–0.209 | 10.6 |

Lead time: the same file, hint first, then sleep, then touch. Same 5 repeats
and min–max. "Resident" is `mincore` just before the touch, of 16384 pages.
Kernel 7.0, g++ 16.0.1, Python 3.14.4, governor `powersave`, intel_pstate
`active`, turbo on, EPP `balance_performance`, on CPU 4 (P-core). The file is
created fresh on overlayfs (docker's root filesystem, host disk behind it)
in a scratch directory that is removed afterwards.

| Region | Mode | Warm-up (ms) | Hot-path touch (ms) | Touch ns/page | Resident |
|---|---|---|---|---|---|
| 64 MiB | `MADV_WILLNEED`, lead 0 ms | 0.046–0.060 | 31.314–36.037 | 1911.2 | 0 |
| 64 MiB | `MADV_WILLNEED`, lead 1 ms | 0.055–0.077 | 28.679–32.692 | 1750.4 | 32 |
| 64 MiB | `MADV_WILLNEED`, lead 5 ms | 0.056–0.072 | 28.403–35.018 | 1733.6 | 32 |
| 64 MiB | `MADV_WILLNEED`, lead 20 ms | 0.051–0.065 | 30.103–40.834 | 1837.3 | 32 |
| 64 MiB | `MADV_WILLNEED`, lead 50 ms | 0.052–0.068 | 32.551–39.193 | 1986.7 | 32 |
| 64 MiB | `MADV_WILLNEED`, lead 100 ms | 0.047–0.068 | 38.673–43.550 | 2360.4 | 32 |
| 64 MiB | `MADV_WILLNEED`, lead 250 ms | 0.045–0.055 | 38.387–46.335 | 2342.9 | 32 |
| 64 MiB | `readahead(2)`, lead 0 ms | 0.048–0.058 | 25.998–29.140 | 1586.8 | 0 |
| 64 MiB | `readahead(2)`, lead 1 ms | 0.053–0.059 | 26.833–35.910 | 1637.7 | 32 |
| 64 MiB | `readahead(2)`, lead 5 ms | 0.052–0.116 | 29.932–59.700 | 1826.9 | 32 |
| 64 MiB | `readahead(2)`, lead 20 ms | 0.125–0.171 | 56.166–67.744 | 3428.1 | 32 |
| 64 MiB | `readahead(2)`, lead 50 ms | 0.088–0.149 | 48.744–55.759 | 2975.1 | 32 |
| 64 MiB | `readahead(2)`, lead 100 ms | 0.074–0.148 | 62.575–168.898 | 3819.3 | 32 |
| 64 MiB | `readahead(2)`, lead 250 ms | 0.136–0.149 | 122.407–149.054 | 7471.1 | 32 |

Read it:

- **Cold first touch is about 570–830 ns per page, and the 64 MiB region is
  worse per page than 64 KiB.** At 64 MiB that is 13–15 ms in the hot path.
- **After `MAP_POPULATE` or a touch pass the hot path pays 1.4–10 ns per
  page.** The cost did not vanish; it moved to the warm-up column.
- **`MAP_POPULATE` is cheaper than a touch pass on anonymous memory**: 8.5 ms
  against 13.6 ms for 64 MiB, because the kernel faults the range in one call
  instead of one trap per page. A touch pass costs the same as the cold touch
  it replaces. At 64 KiB the totals overlap: populate 6–10 µs, touch pass 11–20 µs,
cold 10–21 µs.
- **A resident file is 40× cheaper to touch than a cold one** (0.7 ms against
  29 ms), and the warm-up that gets it there, `MAP_POPULATE`, costs what the
  cold touch cost: 27.5–47.9 ms. It buys moving the disk wait out of the hot
  path and nothing else.
- **`MADV_WILLNEED` and `readahead` return in 0.05 ms, and no lead time up to
  250 ms made the touch cheap on this 64 MiB file.** `mincore` shows 32 of
  16384 pages (128 KiB) resident after any lead from 1 ms up, and the touch
  never drops below 26 ms, the cold cost, and reaches 169 ms for
  `readahead` (100 ms lead). Why the hint stops at 128 KiB is not measured here.
  Do not count on either hint to pre-fault a large file.
  Repeated on an Intel hybrid x86 laptop, i7-12700H class, once with the file
  in an ext4 scratch directory bind-mounted into docker and once on overlayfs
  the same session (3 repeats, medians, `posix_fadvise(DONTNEED)` eviction,
  CPU 0, host load 0.7 one-minute average at start): both show 32 of 16384
  pages resident from a 1 ms lead up, and neither touch drops below the cold
  one (ext4 34.7 ms, overlayfs 31.9 ms). The slowdown with a long lead is not
  the same on both. `readahead` with a 250 ms lead touched in 41.7 ms
  (36.0–48.8) on ext4 against 119.2 ms (97.0–147.7) on overlayfs, and
  `MADV_WILLNEED` at that lead 44.9 ms (39.4–75.3) on ext4 against 35.2 ms
  (32.1–35.9). The 100+ ms `readahead` touches are an overlayfs result, not a
  page-cache one. CPU 0 `scaling_cur_freq` sampled every 10 ms from the host
  swung 0.4–4.6 GHz on both and was not tied to the leads. xfs was not tested.

**The cost, tied to L2's rule.** [L2](../ai-cpp-l2/README.md#when-cache-warming-actually-pays)
says warm only when the warm-up is amortised outside the hot path and
*warm_up_bytes << hot_path_bytes*; for pages that means the hot path must touch
most of what you warmed, and the warm-up runs before the deadline. With the
min values above, the warm-up cost per page divided by the first-touch cost it
removes is the fraction of the warmed region the hot path has to use for the
warm-up to pay in total CPU time:

| Region | `MAP_POPULATE` | Touch pass |
|---|---|---|
| anon 64 KiB | 0.66 | 1.2 |
| anon 1 MiB | 0.51 | 1.0 |
| anon 64 MiB | 0.64 | 1.0 |
| file 64 MiB | 0.95 | not measured |

Below 1 it is a win on total time as well as latency; at 1 it only moves the
cost. A touch pass can therefore never beat the cold touch on total time, and
is worth it only when the warm-up has time the hot path does not. For
`MAP_POPULATE` of anonymous memory the hot path has to use about two thirds of
the region. A region used once per run is warmed once: the break-even is the
fraction above, not a count of repeats, and a buffer you free and
re-`mmap` every frame has to be warmed every frame.

**What not to do.** Do not warm more than the hot path uses. A 64 MiB
`MAP_POPULATE` to serve a hot path that touches 4 MiB pays 8.5 ms to save
about 0.8 ms (4/64 of the 13.5 ms cold touch), a 16× backwards ratio of the
kind `cache_warming_fails.cpp` shows. Warm the
pages the hot path will touch and no others, and keep the buffer alive
instead of re-allocating it. Keeping pages from being evicted afterwards
(`mlockall`) is a scheduling-lesson topic and is not covered here.

**Jetson (ARM).** Same probes, same modes, 64 MiB, 5 repeats, min-max, ms. Each
board ran natively with the `tax_bench.cpp` probe code in a plain C++ driver
(g++ 11.4 `-O3`, nanobind and Python not used), pinned with `taskset -c 0`,
kernel 5.15.148-tegra, 4 KiB pages, governor `schedutil` at its maximum
frequency, THP `enabled` set to `always` and `defrag` to `madvise` (all read from `/sys` and `uname`).
Orin NX 16GB Super, JetPack 6.2: power mode 40W, load average 0.00 at start
and 0.08 at end. Orin AGX, JetPack 6.2: power mode MAXN, load average 0.04 at
start and 0.12 at end. File rows use a fresh file on the boards' ext4 root
filesystem. `jetson_clocks` needs root, so its state was not read. The x86
table above is unchanged. Each cell is warm-up / touch, then touch ns/page.

| Mode | Orin NX 16GB Super | Orin AGX |
|---|---|---|
| anon cold | 0.003–0.009 / 7.342–7.710 (448.1) | 0.002–0.009 / 16.891–17.587 (1031.0) |
| anon `MAP_POPULATE` | 7.151–7.302 / 0.195–0.198 (11.9) | 15.261–15.380 / 0.208–0.220 (12.7) |
| anon touch pass | 7.370–7.427 / 0.181–0.190 (11.1) | 16.881–17.019 / 0.210–0.218 (12.8) |
| anon `MADV_WILLNEED` | 0.021–0.022 / 7.354–7.404 (448.9) | 0.011–0.015 / 16.672–16.931 (1017.6) |
| file cold | 0.024–0.027 / 43.881–46.935 (2678.3) | 0.019–0.022 / 43.126–47.691 (2632.2) |
| file resident | 0.011–0.012 / 4.918–4.966 (300.2) | 0.010–0.013 / 4.230–4.371 (258.2) |
| file `MAP_POPULATE` | 43.099–47.648 / 0.222–0.232 (13.6) | 44.952–47.099 / 0.206–0.214 (12.6) |
| file `MADV_WILLNEED` | 0.349–0.359 / 42.941–48.035 (2620.9) | 0.127–0.134 / 38.918–46.483 (2375.4) |
| file `readahead(2)` | 0.335–0.387 / 42.962–47.377 (2622.2) | 0.132–0.140 / 40.502–47.145 (2472.0) |

`mincore` agreed with the x86 findings on both boards: 0 of 16384 pages
resident after anonymous `MADV_WILLNEED`, `readahead` and file `MADV_WILLNEED`,
and all 16384 after `MAP_POPULATE`. The cold anonymous touch on the AGX costs
2.3× the NX per page (1031 against 448 ns) with the same kernel and page size;
a later run did not reproduce it (see below). On both boards `MAP_POPULATE` and the touch pass
cost about what the cold touch cost, so the warm-up only moves the fault out of
the hot path. A resident file is 9× (NX) and 10× (AGX) cheaper to touch than
a cold one.

Cold anonymous touch by region size, Orin AGX, JetPack 6.2, MAXN, same driver,
`taskset -c 0`, 7 repeats per size (the 64 MiB rows: three processes, 21
repeats), one write per 4 KiB page. Faults are `ru_minflt` over the touch
pass. `AnonHugePages` is read from `/proc/self/smaps_rollup` right after the
touch. Load average 0.16 at start, no containers running.

| Region | Touch ns/page | Faults per pass | AnonHugePages after touch |
|---|---|---|---|
| 64 KiB | 1136–2054 | 16 (24 on the first pass) | 0 kB |
| 1 MiB | 1043–1468 | 256 (264 on the first pass) | 0 kB |
| 64 MiB | 922–1091 | 7697 (up to 9749) | 34816 kB, 17 of 32 possible 2 MiB pages |
| 64 MiB, `madvise(MADV_NOHUGEPAGE)` | 1416–1436 | 16384 | 0 kB |

THP backed only part of the 64 MiB region on the AGX: 17 huge-page faults plus
7680 4 KiB faults. Regions under 2 MiB cannot get a huge page, so 64 KiB and
1 MiB are all 4 KiB faults. With THP the 64 MiB touch is about a third
cheaper per page than with it disabled on the mapping (about 960 against 1430
ns). Per-page cost is 0.9–1.5 µs at every size, so the AGX figure is not a
large-region effect. The NX was re-run in the next subsection. Only the AGX had `MemFree` read (about 0.5 GB of 56 GB, the rest
page cache). The NX runs at 1.50 GHz and the AGX at 1.96 GHz, so the clock does
not explain the AGX being slower.

Not measured on the boards: 64 KiB-page kernels and a second session.

#### THP and region sizes

Same driver on both boards, `taskset -c 0`, 5 repeats, one
write per page. Each cell is first-touch ns/page, `ru_minflt` over the first
pass, second-touch ns/page on the same pages, then process `AnonHugePages` in kB
read after the touch. `measure_tax.py` prints it, or `tax_bench.cpp` built with
`-DTAX_BENCH_STANDALONE` prints the tagged lines and
`python3 fault_table.py < lines.txt` renders them. An unreadable value prints
`n/a`.

| Region, mode | Orin NX 16GB Super | Orin AGX |
|---|---|---|
| 64 KiB cold | 1436.0-2602.1 / 16-18 / 6.0-14.0 / 0 | 1154.0-1808.0 / 16-18 / 4.0-8.0 / 0 |
| 64 KiB `MAP_POPULATE` | 22.0-28.0 / 0 / 6.0-8.0 / 0 | 18.0-20.0 / 0 / 2.0-6.0 / 0 |
| 1 MiB cold | 1258.5-1499.9 / 256 / 5.5-5.9 / 0 | 1060.8-1686.1 / 256 / 5.0-6.0 / 0 |
| 1 MiB `MAP_POPULATE` | 9.5-10.8 / 0 / 3.5-5.6 / 0 | 8.9-10.1 / 0 / 2.8-3.0 / 0 |
| 64 MiB cold | 444.6-450.1 / 543 / 12.0-12.2 / 63488 | 436.5-439.8 / 543 / 12.1-12.4 / 63488 |
| 64 MiB `MAP_POPULATE` | 11.8-12.0 / 0 / 8.0-8.6 / 63488 | 12.0-12.4 / 0 / 7.3-7.9 / 63488 |

`THP enabled: always, system AnonHugePages: 231424 kB` on the Orin NX 16GB
Super, JetPack 6.2, and `THP enabled: always, system AnonHugePages: 808960 kB`
on the Orin AGX, JetPack 6.2.

In these runs the 64 MiB cold touch is 436.5-439.8 ns/page on the AGX and
444.6-450.1 on the NX, so the 2.3× gap of the earlier table (1031.0 against
448.1) is not reproduced. Both boards report 543 minor faults for the 64 MiB
cold region and 63488 kB of `AnonHugePages`, so THP backed it with THP mode
`always`, against the 16384 faults a 4 KiB page-by-page touch would take. The
64 KiB and 1 MiB cold regions take 16-18 and 256 minor faults with no huge
pages, and the 1 MiB cold touch is 1060.8-1686.1 ns/page on the AGX and
1258.5-1499.9 on the NX. The earlier table's THP state was not recorded, so
whether it explains the 1031 is not measured. One session per board, 5
repeats, `taskset -c 0`.

Not measured on x86: a non-`powersave` governor, swap-backed or NUMA memory, and
the lead-time case for `WILLNEED`.

## Part 2: from a machine model to a budget

The model is an input, not a deliverable. What it buys you is a *floor* per
stage, and a ratio that says whether optimising that stage is worth starting.

[`sol.py`](sol.py) is the arithmetic; it has no timing in it at all.

### The three floors, and why SOL is their max

```python
compute_floor = ops    / measured_sustained_rate_of_that_unit
memory_floor  = bytes  / bandwidth_available_under_this_graph's_contention
tax_floor     = crossings * measured_cost_per_crossing
node_sol      = max(three) + dispatch + completion
```

`max`, not sum. The floors overlap in time — bytes stream while operations
issue — so adding them would assert that a stage cannot overlap its own
memory traffic with its own compute, which is the opposite of what the
hardware does. Dispatch and completion *are* serial with the work, so those
add.

`ops` and `bytes` are **compulsory** work, counted off the algorithm rather
than off the code. A re-read your implementation happens to do is not
compulsory; it is a design cost, and it gets its own node. That distinction
is what makes the hidden nodes visible.

### Naming the regime is most of the value

Which floor won decides what a fix would even look like, and the three demand
completely different fixes. A tax-bound stage does not get faster because you
optimised the work between crossings — you have to cross less often. `sol.py`
returns the regime alongside the number, and `verdict()` gives a different
instruction for each.

### Budgets are a fraction of SOL, never of the deadline

Budgeting against the deadline hides headroom: a stage sitting at 10% of its
floor still "fits the frame" and nobody looks at it again. 60–80% of SOL is
the usual band, lower for dispatch-dominated nodes.

### Decide by ratio

- **≥ 70%** — at the floor. Only the *graph* can improve it; stop tuning.
- **≤ 30%** — real headroom. Check overhead-bound causes first, because a
  roofline cannot see dispatch, sync or small-work effects.
- **> 100%** — impossible, and the most important case. Nothing beats its own
  speed of light, so a stage that measures faster than its SOL means **the
  machine model is wrong**, not that the stage is excellent. An overstated op
  count, a rate measured on the wrong unit, or work the hardware is not
  actually doing. `verdict()` reports this as `IMPOSSIBLE` rather than as a
  triumph, because celebrating it is how a broken model survives.

### The worked example

[`budget_tracker.py`](budget_tracker.py) budgets one frame of a
preprocess → inference → postprocess → publish loop against an Orin NX model
built from [L6](../ai-cpp-l6/)'s cache numbers and Part 1's tax table:

```
node                           regime     SOL ms  meas ms  of SOL
preprocess                     memory      0.548    3.000     18%
inference                      compute    17.530    9.000    195%
postprocess                    compute     0.033    1.200      3%
publish (one sendto per box)   tax         0.035    4.000      1%
```

Three things to read out of it.

**`publish` is at 1% of its floor and is tax-bound** — one `sendto` per
detection, 100 crossings a frame. A faster serializer buys nothing here; one
message per frame buys everything. That node is the whole reason the tax
table exists.

**`postprocess` at 3% looks similar and is not** — it is compute-bound, so
the fix is a different one, and the regime column is what tells you.

**`inference` reads 195%, which is impossible**, and the example ships that
way on purpose. Either the 7 GFLOP op count or the 400 GFLOP/s sustained rate
is wrong. Until you know which, every other row derived from that machine
model is suspect too. Finding out is Exercise 5 — and noticing it at all is
the habit the lesson is really trying to build.

## What this lesson does not cover

Part 1 lists eight measurement steps. Three are already measured by artifacts
elsewhere in this course, and the template cross-references them rather than
duplicating:

| Step | Covered by |
|---|---|
| 1.1 inventory of units | [L7J](../ai-cpp-l7j/) engine map; device-node census |
| 1.2 memory system | [L6](../ai-cpp-l6/) `cache_explorer.py` |
| 1.5 contention | [L7](../ai-cpp-l7/) stream probe, [L7J](../ai-cpp-l7j/) engine sweep |
| 1.8 tax | this lesson, `measure_tax.py` |

Step 1.6, the scheduling substrate, is measured in [L22](../ai-cpp-l22/) on one
Intel hybrid x86 laptop, i7-12700H class: timer wake jitter, the effect of
pinning, the effect of `mlockall` on wake-up lateness, context-switch latency
(pipe and futex) and core-to-core latency (HT siblings, P-P, P-E, E-E). Still
open: any non-x86 part (Jetson), the cause of the 1.4-2.7 ms idle `SCHED_OTHER`
wake-up p99 (L22 rules out timer slack but not the core's idle state), and
runs with `isolcpus`, `nohz_full` or `PREEMPT_RT`.

Still unmeasured, and left as template sections to fill rather than shipped
benchmarks: 1.3 handoff matrix, 1.4 isolated per-unit throughput, 1.7 power
and thermal. Shipping seven half-working
benchmarks would violate this lesson's own `method:` rule on its first page.

From Part 2, step 10 — **gating merges on the budget** — is not implemented
here. `sol.py` gives you the ratio a gate would need, but wiring it into CI so
an over-budget change cannot merge is [L12](../ai-cpp-l12/)'s subject, and the
check only survives if it is automated. `measurements.csv` and
`budget_revisions.md` are likewise conventions to adopt rather than code to
ship: a revision log is only worth anything if a human writes the reason.

## What You Learned

- A machine model is measured, not looked up: datasheets describe one
  consumer, no OS and no neighbours, and you have all three
- Every row needs a `method:` line and a responsiveness check — a number that
  does not move when you vary its own variable is measuring something else
- A tax is a fixed per-crossing cost, so it vanishes from per-byte reasoning
  and then shows up as the profile
- Boundary costs are 2–5× higher on a Jetson than on a laptop, by more than
  the clock ratio, so crossing-heavy designs do not port
- Batching at an FFI boundary removed 98% of the per-item cost: cross less
  often rather than speeding up the work between crossings
- Report the driving loop's own cost next to any per-call measurement, or the
  number is partly the interpreter
- A stage's SOL is the **max** of its compute, memory and tax floors, not
  their sum — the floors overlap; only dispatch and completion are serial
- Naming the regime matters more than the number: a tax-bound stage does not
  improve when you speed up the work between its crossings
- Budget against SOL, not against the deadline, or a stage at 10% of its
  floor will keep "fitting the frame" and never get looked at
- Measuring *faster* than SOL is impossible, so it means the machine model is
  wrong — it is the one result you must never accept as good news

## Exercises

1. **Fill in `machine_model.md` for your own machine.** Every row gets a
   `method:` line. Stop at the first row you cannot justify and say why.
2. **Break the FFI measurement on purpose.** Give `work_per_call` a large
   enough `inner` that the crossing is noise. At what body size does batching
   stop being worth it on your machine? That threshold, not the 98% figure, is
   the number your design needs.
3. **Find a row that fails its responsiveness check.** Take any figure in your
   model, vary the quantity it claims to measure, and confirm it moves. L6's
   sequential lane is the worked example of one that does not.
4. **Price one real crossing.** Pick a stage in code you own that crosses a
   boundary per item — per box, per detection, per row — and compute what
   moving to one crossing per frame would save, using your own table. Then
   measure it and compare against your estimate.

5. **Find the broken row.** `budget_tracker.py` reports `inference` at 195%
   of SOL, which cannot happen. Work out whether the op count or the
   sustained rate is wrong, fix that input, and say which other rows in the
   table you should now distrust.

6. **Re-derive after fusing.** Fuse `preprocess` into `inference` — one node,
   no intermediate tensor written and re-read. Recompute the SOL. The raw
   time drops; does the *ratio* drop as much? Comparing a new measurement
   against the old ceiling is the silent failure mode this lesson exists to
   prevent.

7. **Budget a stage you own.** Build the `Machine` from your own
   `machine_model.md`, write the nodes for one real pipeline, and check
   `fits_window`. If the floor alone does not fit the deadline, no
   implementation will — say what you would change about the *graph*.

## Lesson Files

| File | Description |
|------|-------------|
| [machine_model.md](machine_model.md) | The artifact: a fill-in machine model with its rules |
| [tax_bench.cpp](tax_bench.cpp) | Per-crossing cost measurements (syscall, alloc, lock, IPC, FFI, first-touch page faults) |
| [measure_tax.py](measure_tax.py) | Fills the tax table; owns the FFI-crossing measurement and the pre-fault table |
| [fault_table.py](fault_table.py) | Renders the tagged `PREFAULT_FAULT` and `THP_SYSTEM` lines as the fault table; stdlib only |
| [test_fault_table.py](test_fault_table.py) | Fixture-text tests for that table, `n/a` handling included |
| [CMakeLists.txt](CMakeLists.txt) | Build configuration (`NOMINSIZE` so `-O3` is not overridden) |
| [test_tax.py](test_tax.py) | Asserts the orderings the lesson claims, not absolute values |
| [sol.py](sol.py) | Part 2: the three floors, regime, budget, ratio and verdict |
| [budget_tracker.py](budget_tracker.py) | Part 2 worked example: one frame of a tracker loop |
| [test_sol.py](test_sol.py) | Exact-value tests for the SOL arithmetic and its thresholds |

Depends on [L6](../ai-cpp-l6/) (measurement) and [L10](../ai-cpp-l10/)
(profiling). [L7J](../ai-cpp-l7j/) is recommended for the Jetson lane. Sits
before [L17](../ai-cpp-l17/): you cannot falsify a claim about "fast enough"
without a ceiling to falsify it against.
