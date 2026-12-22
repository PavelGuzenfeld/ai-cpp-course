# Lesson 23: Same Hardware, New Toolchain

## Goal

The course moved from an Ubuntu 22.04 image to an Ubuntu 26.04 one: g++ 13 to
g++ 16, Python 3.10 to 3.14, glibc 2.35 to 2.43, and the host kernel moved
too. Re-measured on the same laptop, some numbers went the wrong way:

| Lesson | Row | Before | After |
|---|---|---|---|
| L21 | `malloc`+`free`+fault, 1 MiB | 603.6 ns | 630.8 ns |
| L21 | pipe round trip, 1 B | 602.7 ns | 629.8 ns |
| L21 | socketpair round trip, 1 B | 914.0 ns | 939.8 ns |
| L21 | mutex lock+unlock, uncontended | 2.3 ns | 2.6 ns |
| L6 | sequential access | 0.4-0.7 ns | 1.6 ns |
| L7 | pageable 16 MB round trip | 4.32 ms | 5.90 ms |

Others improved in the same move (L21's 64 B `malloc` 6.2 to 4.1 ns). Those
"before" and "after" numbers are single medians, unpinned in the old run, on
different kernels. None of them is a proven compiler regression yet.

An upgrade is a new configuration, not a free speedup and not a free
slowdown. This lesson is the method for telling a real regression from a
changed measurement:

1. **Record** the configuration with every number.
2. **Pin and repeat.** Compare ranges, not single numbers.
3. **Change one variable at a time**: compiler, flags, libc, interpreter, core.
4. **Say what you could not vary.** Here that is the kernel.

Then it applies the method to five of the rows above. Two vanish, one is not
distinguishable from drift, one is the compiler, and one (mutex) moves only
inside the Python module and is not proven.

## The machine and the two configurations

| | |
|---|---|
| CPU | Intel i7-12700H, hybrid. P-cores `0-11` (`/sys/devices/cpu_core/cpus`), E-cores `12-19` (`/sys/devices/cpu_atom/cpus`) |
| Power | on AC, `intel_pstate` active, governor `powersave`, EPP `balance_performance`, `no_turbo` 0. Read from sysfs, not changed |
| Kernel | 7.0.0-48-generic, for **both** images |
| Old image | `edge-ai-performance-aware-course:u2204`, from [`course/legacy/Dockerfile.ubuntu2204`](../course/legacy/Dockerfile.ubuntu2204): Ubuntu 22.04.5, g++ 13.4.0 (also g++ 11, clang 19), Python 3.10.12, glibc 2.35 |
| New image | `edge-ai-performance-aware-course:full-run`, a local Ubuntu 26.04 build of the course image (`ab.sh` defaults to `edge-ai-performance-aware-course`, the tag the root README builds; pass `NEW_IMAGE=` for another): Ubuntu 26.04.1, g++ 16.0.1 and 15.2.0, clang 23, Python 3.14.4, glibc 2.43 |
| Pinning | `docker run --cpuset-cpus=6` and the harness's `--cpu 6` (P-core); `16` for the E-core rows |
| Load | 1-minute load average 0.69-0.94 at every gate, no other container running |
| Repeats | 7 per row, after 1 discarded warm-up run |

The legacy Dockerfile pins every git clone to a commit. Those pins were chosen
on 2026-09-17 from upstream, not recovered from the image the old numbers came
from. "Old image" here means a rebuilt 22.04 image, not the original one.

## Build and run

From the repository root, on the host (Docker is the only thing it needs):

```bash
docker build -f course/legacy/Dockerfile.ubuntu2204 -t edge-ai-performance-aware-course:u2204 .
docker build -t edge-ai-performance-aware-course -f Dockerfile .
bash ai-cpp-l23/ab.sh build      # every artifact, both images, into build/l23
bash ai-cpp-l23/ab.sh measure    # about 3 minutes on a quiet machine
bash ai-cpp-l23/ab.sh report
```

`ab.sh` takes `OLD_IMAGE`, `NEW_IMAGE`, `P_CPU`, `E_CPU` and `REPEATS` from
the environment. Before every row it waits until the load average is at or
below 1.0 and no container is running, for up to 30 minutes, then skips the
row and says so.

The harness itself runs inside a container, in either image:

```bash
python3 ai-cpp-l23/toolchain_ab.py config --cpu 6 --artifact build/l23/u2204/g++-13/l21/tax_bench.so
python3 ai-cpp-l23/toolchain_ab.py matrix
python3 ai-cpp-l23/toolchain_ab.py run --cpu 6 --artifact <binary> --flags=-O2 \
    --metric total --repeats 7 --out results.json -- <binary>
python3 ai-cpp-l23/toolchain_ab.py report --baseline <label> results.json
pytest -v -rs ai-cpp-l23
```

## Part 1: Record the configuration

A number without its configuration cannot be compared with anything. `config`
prints what `run` stores with every sample:

```
$ python3 ai-cpp-l23/toolchain_ab.py config --cpu 6 --artifact build/l23/u2204/g++-13/l21/tax_bench.so
image: Ubuntu 26.04.1 LTS
compiler: GCC: (Ubuntu 13.4.0-6ubuntu1~22~ppa2) 13.4.0
flags: not stated
python: 3.14.4
libc: glibc 2.43
kernel: 7.0.0-48-generic (the host's: no image changes it)
pinning: cpu 6 (P-core)
power: governor powersave, energy_performance_preference balance_performance, intel_pstate active, no_turbo 0
load: 2.12 (1-minute)
```

Three things in it are worth copying into your own harness.

**The compiler comes from the artifact, not from `PATH`.** GCC and clang write
their version into the `.comment` section (`readelf -p .comment <file>`). The
run above is in the new image, and the module it names was built in the old
one. A clang binary lists clang and the GCC that built the C runtime objects.

**The kernel is not the image's.** A container shares the host kernel. Both
images report 7.0.0-48 here.

**Load is part of the record.** `run` refuses a run when the 1-minute load
average is above `--max-load` (1.0), and an unpinned one. It records the load
before and after. The sample above read 2.12 while other containers were
measuring on the same laptop; that is why `ab.sh` waits.

`-march=native` is a measurement too. `g++-16 -march=native -E -v` run on cpu
6 passes `--param l1-cache-size=48`; on cpu 18, an E-core, it passes `32`.
On a hybrid part, where you built decides what you built. `ab.sh` builds on
the P-core it measures on.

## Part 2: The one-variable matrix

Two images give you fewer independent variables than you think. `matrix`
builds every comparison these two images allow and computes what each one
changes:

```
$ python3 ai-cpp-l23/toolchain_ab.py matrix
```

| variable | status |
|---|---|
| compiler | isolated by: g++-15 vs g++-16 (same image), g++-16 vs clang++-23, g++-13 vs clang++-19, g++-13 binary vs g++-16 binary both run in the new image |
| flags | isolated by: `-O2` vs `-O3`, vs `-O2 -march=x86-64-v3`, vs both, per compiler |
| python | **not isolated: moves only with the image** |
| libc | isolated by: the same g++-13 binary run in the old image, then in the new |
| kernel | **cannot vary here: both images run on the host kernel** |
| core | isolated by: P-core vs E-core, all else held |

and the comparison the ticket made:

| comparison | differs in | isolated |
|---|---|---|
| module g++-13 in u2204 vs module g++-16 in full-run | compiler, python, libc | no |

How the bridges work:

- **libc.** A dynamically linked binary built by g++-13 in the old image runs
  unchanged in the new one (`ldd` shows the new `libstdc++.so.6` and libc).
  Same machine code, new runtime.
- **compiler across versions.** That g++-13 binary in the new image against a
  g++-16 binary in the new image. Same runtime, new code.
- **Not for modules.** A nanobind module is built for one Python ABI
  (`cpython-310` vs `cpython-314`). It cannot cross images, so for modules
  only compilers inside one image can be compared.

What stays unattributed:

- **The kernel.** The ticket's old L21 numbers ran on an older kernel. No
  container can bring it back. Anything the kernel changed in page faults,
  pipes or sockets is invisible to this matrix.
- **The interpreter.** Python 3.10 exists only in the old image and 3.14 only
  in the new. Its effect is always mixed with libc, nanobind and the compiler.
- **The original image.** Rebuilt, with re-chosen pins (see above).

## Part 3: The ticket's rows, measured

Every table below is `ab.sh report`: median of 7, range min-max, pinned to
cpu 6 unless it says E. A verdict is "not distinguishable" when the two
ranges overlap or touch.

Each table has the old configuration measured **twice**, first and last. If
the old configuration does not agree with itself, nothing else in the table
can be read as a regression.

### L21 tax rows, through the lesson's own module

`measure_tax.py`, built per compiler with L21's CMake (`-O3`). Each sample is
already the median of 5 calls inside the script.

| Row | old g++-13 | new g++-15 | new g++-16 | old again | verdict, old vs new g++-16 |
|---|---|---|---|---|---|
| `malloc`+`free`+fault, 1 MiB | 602.4 (589.8-640.1) | 617.1 (602.4-673.9) | 612.6 (605.2-626.7) | 605.3 (590.9-681.3) | not distinguishable |
| pipe round trip, 1 B | 618.7 (614.7-631.6) | 628.0 (625.3-668.1) | 624.3 (621.1-643.5) | 622.3 (618.8-707.4) | not distinguishable |
| socketpair round trip, 1 B | 907.1 (901.8-916.0) | 954.5 (946.4-984.1) | 938.2 (928.3-963.4) | 932.5 (919.4-1036.2) | slower, **but old vs old again is "slower" too** |
| mutex lock+unlock | 2.4 (2.4-2.4) | 2.6 (2.6-3.9) | 2.6 (2.6-2.6) | 2.4 (2.3-2.7) | slower, **but old again overlaps new** |
| `malloc`+`free`, 64 B | 5.8 (5.6-5.8) | 4.0 (4.0-4.1) | 4.0 (4.0-4.2) | 5.8 (5.6-9.4) | faster |

ns. Same rows through a standalone copy of the loops ([tax_probe.cpp](tax_probe.cpp)),
which is what makes the libc bridge possible:

| Row | g++-13, old image | same binary, new image | g++-16, new image | g++-13, old image again |
|---|---|---|---|---|
| `malloc`+`free`+fault, 1 MiB | 621.9 (604.1-636.4) | 627.6 (597.5-642.7) | 606.1 (588.2-642.3) | 631.0 (607.6-708.0) |
| pipe round trip, 1 B | 624.5 (617.0-706.2) | 624.5 (621.6-724.7) | 636.9 (626.9-665.1) | 616.4 (608.6-660.9) |
| socketpair round trip, 1 B | 908.6 (898.0-939.8) | 929.2 (916.7-934.1) | 931.2 (918.0-963.2) | 906.4 (900.5-918.3) |
| mutex lock+unlock | 2.4 (2.3-2.4) | 2.4 (2.3-2.5) | 2.4 (2.3-2.4) | 2.4 (2.3-2.7) |
| `malloc`+`free`, 64 B | 5.8 (5.7-5.9) | **4.1 (4.0-5.3)** | 4.1 (4.0-4.6) | 5.7 (5.7-7.0) |

Read it row by row.

**Page fault and pipe: the regression does not survive.** On one kernel,
pinned, the old and the new image overlap in both the module and the probe.
The ticket's 603.6 to 630.8 and 602.7 to 629.8 came with a kernel change and
unpinned runs; this matrix cannot say which. Not a compiler regression.

**socketpair: not proven.** The module's old-vs-new is "slower" by 3-5%, but
the old configuration measured again at the end is also "slower" than
itself. An earlier full run the same evening gave old 907.9 (902.2-929.1),
new g++-16 954.2 (946.2-969.0) and old again 911.1 (905.5-920.4), which
looks like a real 5%. The probe, the same loops, overlaps in every column.
Two runs disagree, so the honest verdict is: not distinguishable from drift
with 7 repeats. More repeats, or interleaving per repeat, would be the next
step.

**64 B `malloc`: libc, isolated, and an improvement.** The same g++-13
machine code drops from 5.8 to 4.1 ns when it runs on glibc 2.43. The
compiler does not move it (g++-16 is 4.1 too).

**mutex: not proven, and not the loop.** In the module the medians hold:
2.3-2.4 old against 2.6 new in all eight rows of both runs. The ranges do not:
old again (2.3-2.7) touches new g++-16 (2.6-2.6), and the first old row of
the earlier run (2.3-3.2) does too. By the rule this lesson uses, that is not
distinguishable. What we can say: the loop is not the cause. `objdump -d` of
`mutex_uncontended_ns` in the g++-13 and g++-16 modules shows the same loop,
a call to `pthread_mutex_lock@plt`, a test, a call to `pthread_mutex_unlock@plt`.
The probe, compiled with the same compilers and run on the same libcs, is 2.4
everywhere. What the probe does not have is the process around the loop:
Python 3.14 and nanobind, the one variable these images cannot move alone.
0.2 ns is also about one cycle at P-core clocks, small enough for code
alignment to move. Not isolated.

### L6 sequential access

`cache_benchmark.benchmark_sequential`, built with L6's CMake
(`-O3 -march=native -funroll-loops -ffast-math -flto`):

| Config | 32 KB, ns/access | 64 MB, ns/access |
|---|---|---|
| old g++-13, P-core | 0.22 (0.21-0.22) | 0.30 (0.30-0.32) |
| new g++-16, P-core | **1.59 (1.42-1.61)** | **1.56 (1.55-1.57)** |
| old g++-13, E-core | 0.29 (0.29-0.30) | 0.40 (0.39-0.43) |
| new g++-16, E-core | 0.29 (0.29-0.29) | 0.39 (0.39-0.40) |
| new g++-15, P-core | 0.22 (0.21-0.22) | 0.30 (0.30-0.32) |
| old again g++-13, P-core | 0.22 (0.22-0.22) | 0.31 (0.30-0.32) |

**This one is the compiler, isolated.** g++-15 and g++-16 in the same image,
same libc, same Python, same core: 0.22 against 1.59 ns. 7×. And only on
the P-core: on the E-core g++-13 and g++-16 agree.

The disassembly says what changed (`objdump -d` on the module). The loop is
`sink += data[i]` on a `volatile int`. g++-13 and g++-15 emit a load, an add,
and a store per element:

```
mov    0x1c(%rsp),%esi
add    ...,%esi
mov    %esi,0x1c(%rsp)
```

g++-16 folds them into one read-modify-write instruction:

```
add    %edx,0x1c(%rsp)
```

Fewer instructions, and 7× slower on this P-core. Why the P-core handles one
form so much better than the other was not measured here. Either way, this
lane measures how the compiler spells a `volatile` update, which is what
[L6](../ai-cpp-l6/) already warns: the sequential column is the loop, not the
memory.

And the ticket's "0.4-0.7 ns before" matches neither old row here (0.22-0.31
P, 0.29-0.43 E). The old table came from `run_cache_benchmark(iterations=5)`,
unpinned; this used fixed iteration counts. Not reproduced; the cause was not
measured.

### L12: does `-O3 -march=x86-64-v3` lose to `-O2`?

[L12](../ai-cpp-l12/)'s `polynomial_flags.cpp`, split so each flag moves alone:

| Flags | g++-13, old image | g++-13 binary, new image | g++-15 | g++-16 |
|---|---|---|---|---|
| `-O2` | 0.43 (0.43-0.45) | 0.43 (0.43-0.44) | 0.43 (0.43-0.44) | 0.44 (0.43-0.47) |
| `-O3` | 0.43 (0.43-0.45) | 0.43 (0.43-0.45) | 0.43 (0.43-0.44) | 0.43 (0.43-0.44) |
| `-O2 -march=x86-64-v3` | 0.43 (0.43-0.44) | 0.43 (0.43-0.44) | 0.43 (0.43-0.43) | 0.43 (0.43-0.43) |
| `-O3 -march=x86-64-v3` | 0.43 (0.43-0.44) | 0.43 (0.43-0.44) | 0.43 (0.43-0.44) | 0.43 (0.43-0.43) |

ns per iteration. clang++-19 and clang++-23 at `-O2`: 0.89 (0.89-0.90) each.

**L12's "slower on GCC 13" does not reproduce** here, pinned: every GCC cell
overlaps every other. The program prints two decimals, so a difference under
0.01 ns is invisible by construction. GCC 14 is in neither image, so that half
of the claim is unmeasured. Without `-ffast-math` the sum stays a serial
`vaddss` chain in every GCC build; the vector FMAs that `-march` adds sit
beside it and do not shorten it.

clang at `-O2` is 2× slower than GCC, on both clang versions. That is a
compiler difference, isolated, but not a regression: nothing changed between
them.

### Not measured

- **L7 pageable 16 MB round trip.** Needs the GPU; not measured in this lesson.
- **L16's 1080p copy** (11.1 to 4.16 ms, an improvement). Not re-measured.
- **The kernel**, for any row. See Part 2.
- **Matrix rows not run:** clang modules, g++-13 against clang++-19 as
  modules, and a binary P-core against E-core. `matrix` lists what the images
  allow, not what was measured.
- The E-core L6 rows run the module built on the P-core (`-march=native` reads
  the core it compiles on, see Part 1).

## Part 4: The procedure

1. **Record** image, compiler (from the artifact), flags, Python, libc,
   kernel, core and load with every number. `toolchain_ab.py run` does it.
2. **Pin** to one core, and say which type. On a hybrid part an unpinned
   number has a hidden variable worth 30% to 7× (the L6 rows above).
3. **Gate on load.** Refuse a run above 1.0, record the load before and after.
4. **Repeat**, at least 5, after a warm-up. Keep min, median and max.
5. **Measure the old configuration twice**, first and last. If it disagrees
   with itself, stop: you are measuring drift.
6. **Change one variable**, using the matrix: compiler inside one image, flags
   with one compiler, libc by running the same binary in both images, core
   by pinning.
7. **Compare ranges.** Overlap or touch means not distinguishable, whatever
   the medians say.
8. **Bisect** what moves. Whole image, then compiler, then flags. When it is
   the compiler, read the disassembly of the hot loop.
9. **Write down what you could not vary**, next to the number.

## What you cannot conclude

- That the new compiler is slower, from a whole-image comparison. It changed
  three variables here, and the kernel is a fourth you cannot hold.
- That a row regressed, when the old configuration measured twice disagrees
  with itself (socketpair).
- That Python 3.14 made something slower. It never moves alone in these
  images, and the mutex row is not even distinguishable.
- That an old number from another kernel is reproducible. The page-fault and
  pipe rows agree today; the kernel they were measured on is gone.
- Anything about the original image. This one was rebuilt with re-chosen pins.
- Anything about the Jetson, another x86 part, or a different power setting.
- A difference smaller than the benchmark prints (0.01 ns for L12, 0.1 ns for
  L21).

## What You Learned

- An upgrade changes several variables at once; measure it as a new
  configuration
- A container changes compiler, libc and Python, never the kernel
- `.comment` names the compiler that built an artifact; `-march=native`
  depends on the core the compiler ran on
- A dynamically linked binary from the old image isolates libc; a Python
  module cannot cross images
- Of five ticket regressions, two vanished pinned on one kernel, one could
  not be told from drift, one was the compiler (g++-16's read-modify-write on
  a `volatile`, 7× on a P-core only), and the mutex row is not proven
- The 64 B `malloc` speedup is glibc 2.43, isolated

## Exercises

1. **Interleave.** Change `ab.sh` to run one repeat of each configuration per
   round instead of seven in a row. Does socketpair settle?
2. **Bisect the L6 codegen.** Write the sequential loop with an explicit load,
   add and store into a `volatile` in inline asm. Does g++-16 on the P-core
   drop back to 0.22 ns?
3. **Add a compiler.** Put g++-13 into the new image's Dockerfile (or g++-15
   into the old). Which row of the matrix turns from "not isolated" into
   "isolated"?
4. **Python alone.** Build Python 3.10 from source in the new image, rebuild
   `tax_bench` against it, and rerun the mutex row. Is the 0.2 ns the
   interpreter?
5. **Your own upgrade.** Take one number from your own project that moved
   after an upgrade. Fill in the configuration record for both sides. How many
   variables changed?

## Lesson Files

| File | Description |
|------|-------------|
| [toolchain_ab.py](toolchain_ab.py) | The harness: `config`, `run` (pinned, load-gated, repeated), `matrix`, `report` |
| [ab.sh](ab.sh) | Host side: builds every artifact in both images, waits for a quiet machine, runs the plan |
| [tax_probe.cpp](tax_probe.cpp) | A standalone copy of five L21 tax loops, so one binary can run in both images |
| [test_toolchain_ab.py](test_toolchain_ab.py) | Through the CLI: the configuration record, the load gate, the matrix, the range verdicts |

Depends on [L6](../ai-cpp-l6/) (measurement), [L12](../ai-cpp-l12/)
(flags) and [L22](../ai-cpp-l22/) (pinning, P vs E; the harness reads core
types and power state through its `cpu_topology.py`).
