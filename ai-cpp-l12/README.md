# Lesson 12: Compiler Flags & clang-tidy — Enforcing Performance in CI

## Goal

Pick the right compiler flags, wire `clang-tidy` into CMake and GitHub Actions,
and turn the performance patterns from earlier lessons into *build failures*
when a teammate regresses them.

L6 taught you to measure. L8 taught you to move work to compile time. This
lesson teaches you to make the fast path the *only* path.

## Background: three concentric rings

Every production C++ codebase has three layers of enforcement:

1. **Source-level opt-ins** — `__builtin_*` intrinsics, `[[likely]]`/`[[unlikely]]`,
   `std::popcount`, `std::byteswap`. One programmer types the right call and
   the compiler emits the right instruction. Covered in L8.
2. **Project-level flags** — `-O2`, `-march=x86-64-v3`, `-ffast-math`,
   `-Wpessimizing-move`. Every file in the binary inherits these. Covered here.
3. **Team-level guardrail** — `clang-tidy` configured via `.clang-tidy`, run on
   every PR via CI. Catches regressions before they merge. Covered here.

## Part A: Compiler flags that matter

### A.1 Optimisation levels (`-O0` … `-Ofast`)

| Flag | Purpose | Use when |
|------|---------|----------|
| `-O0` | No optimisation, every variable on stack | Debugging with `gdb` |
| `-Og` | `-O1` with debugger-friendly choices | Dev builds |
| `-O2` | Production default | Everything that ships |
| `-O3` | + larger inlining budget, + loop unrolling | Hot paths; measure first |
| `-Os` | Smallest code, avoids text growth | Embedded, i-cache-bound |
| `-Ofast` | `-O3 -ffast-math -fno-signed-zeros` ... | Breaks IEEE-754 for speed; deprecated since clang 19, spell out `-O3 -ffast-math` |

`-O2` is the right default for 95% of production code. `-O3` is *not always
faster* — the bigger inlining and unrolling budgets can overflow the i-cache
in large binaries.

### A.2 Microarchitecture levels (`-march`)

By default, GCC targets the lowest-common-denominator `x86-64` ISA (SSE2, no
AVX). On any server or workstation made since 2013 this leaves real silicon
idle.

| Level | Roughly | Features |
|-------|---------|----------|
| `x86-64` | 2003 | SSE2 |
| `x86-64-v2` | Nehalem (2008) | SSE3, SSSE3, SSE4.1, SSE4.2 |
| `x86-64-v3` | Haswell (2013) | AVX, AVX2, BMI1, BMI2, FMA |
| `x86-64-v4` | Skylake-X (2017) | AVX-512 |
| `native` | This CPU | Whatever `-march=native` detects |

**AVX-512 is not a given on a modern desktop.** `x86-64-v4` needs AVX-512,
and Intel [fused it off](https://www.intel.com/content/www/us/en/support/articles/000089918/processors.html)
on Alder Lake mobile and most desktop parts, so the course's i7-12700H cannot
run a v4 binary. AMD went the other way:
[Zen 4 is its first core with AVX-512](https://www.phoronix.com/review/amd-zen4-avx512/1),
and [GCC 16](https://gcc.gnu.org/gcc-16/changes.html) adds `-march=znver6`
with more AVX-512 extensions on top of Zen 5. A v4 build runs on a Ryzen 7000
and not on an Alder Lake laptop; build for `x86-64-v3` if it has to run on both.

Intel's next client generation, Nova Lake, is
[announced with AVX10.2 and APX](https://www.phoronix.com/news/Nova-Lake-Does-AVX10.2-APX).
GCC 16 has `-march=novalake`, which
[enables AVX10.1, AVX10.2 and APX_F](https://gcc.gnu.org/gcc-16/changes.html).
GCC 16 also ships `std::simd` as
[experimental C++26 support](https://gcc.gnu.org/gcc-16/changes.html), a
portable alternative to picking an ISA by hand.

| Target | On the reference machine (i7-12700H) |
|--------|--------------------------------------|
| `x86-64-v3` | Measured, see below |
| `x86-64-v4` (AVX-512) | Unmeasured: no AVX-512 on this CPU |
| AVX10.2, APX (`-march=novalake`) | Unmeasured: no such hardware |
| `std::simd` (GCC 16) | Unmeasured: not benchmarked in this lesson |

**A gotcha worth measuring yourself:** `-march=x86-64-v3` *without*
`-ffast-math` buys nothing over `-O2` on a float reduction, because AVX2
FMA-scheduled without associativity doesn't help a sequential sum. An older
claim here said it came out slower on g++ 13. It did not reproduce on an
Intel hybrid x86 laptop, i7-12700H class. Pinned to a P-core (cpu 6), 5 runs,
g++ 13 and g++ 16 both read median 0.44 ns/iter (range 0.43-0.44) for `-O3
-march=x86-64-v3` and for `-O2`. Unpinned, `-O3 -march=x86-64-v3` read median
0.44 (0.44-0.45) and `-O2` 0.44-0.47. Measure on your machine, pin the core,
name the compiler. `polynomial_flags.cpp` in this lesson reproduces it.

**`-march` is an ISA name, not a speed knob, and it does not travel.** Every
value in the table above is x86-only. Hand `x86-64-v3` to an aarch64 compiler
and you do not get a slower binary or a warning — you get no binary:

```
cc1plus: error: unknown value 'x86-64-v3' for '-march'
cc1plus: note: valid arguments are: armv8-a armv8.1-a ... armv9.3-a native
```

This lesson's own `CMakeLists.txt` shipped that bug and it took building on a
Jetson to find it, because CI only ever ran x86. It now picks the baseline
from `CMAKE_SYSTEM_PROCESSOR` — `x86-64-v3` on x86-64, `armv8.2-a+simd` on
aarch64, and nothing at all on anything else, with a warning rather than a
guess.

That last branch is the part worth copying. A wrong `-march` is not a
portability nuisance you paper over with `if(x86) ... endif()`; the flag
encodes an assumption about the silicon, so a target you have not thought
about deserves the conservative default and a message saying so. `native` has
the same problem one level up: it bakes in the machine that ran the compiler,
which is the build agent, not the device.

### A.3 `-ffast-math` — the 2× that ships with a warning

`-ffast-math` bundles six sub-flags, most importantly:

- `-fassociative-math` — sums can reorder (unlocks reduction SIMD)
- `-ffinite-math-only` — assume no NaN/Inf
- `-fno-signed-zeros` — treat `-0 == 0`

When it pays: isolated compute kernels where inputs are bounded.
When it doesn't: anywhere `NaN` has a real meaning, or sums must match
bit-for-bit across runs.

### A.4 `-fno-exceptions` / `-fno-rtti`

Chromium and LLVM both ship with both disabled. The runtime speed gain is
small; the *binary size* reduction is 10–25%, which reduces i-cache pressure
across the whole application. Caveat: a library compiled with exceptions
cannot safely be linked against code compiled without them.

### A.5 Warning flags that catch performance bugs

| Flag | Catches |
|------|---------|
| `-Wpessimizing-move` | `return std::move(local);` — defeats NRVO |
| `-Wrange-loop-construct` | `for (auto x : vec)` — silent copy |
| `-Wexit-time-destructors` | Globals with non-trivial destructors |
| `-Wglobal-constructors` | Globals with non-trivial constructors |
| `-Wswitch-enum` | Missing case in `switch` over enum |
| `-Wnrvo` (GCC 14+) | Spot where NRVO would have fired but didn't |

Add them to your `-Wall -Wextra -Werror` stack. Every warning is a bug that
doesn't land.

### A.6 `-flto` — link-time optimisation

Normally each `.cpp` is optimised alone, so a call into another `.cpp` cannot
be inlined. `-flto` keeps the compiler's intermediate form in the object
files and runs the optimiser again at link time over the whole program
(GCC manual, "Optimize Options", `-flto`). That is why L1, L2 and L6 pass it:
their kernels are called from other translation units. Pass it at compile
**and** link time:

```bash
g++ -O2 -flto -std=c++23 polynomial_flags.cpp -o poly_lto
```

Measured in `edge-ai-performance-aware-course:latest` (GCC 16), 7 runs of `polynomial_flags.cpp`
pinned to a P-core (cpu 6): 0.43-0.46 ns/iter with `-flto`, 0.47-0.50 without.
That file is one translation unit, so there is nothing to inline across and the
cause of the gap is not isolated; the cross-file gain is unmeasured here.

### A.7 PGO — instrument, run, rebuild

Profile-guided optimisation lets the compiler see which branches and calls
are hot instead of guessing (GCC manual, `-fprofile-generate`,
`-fprofile-use`).

```bash
g++ -O2 -fprofile-generate -std=c++23 polynomial_flags.cpp -o poly
./poly
g++ -O2 -fprofile-use -std=c++23 polynomial_flags.cpp -o poly
```

- The run writes `poly-polynomial_flags.gcda` next to the binary. The name
  derives from `-o`, so use the same `-o` in both builds. Otherwise GCC warns
  `-Wmissing-profile` and optimises without the profile.
- Run the instrumented binary on a realistic workload. A profile from the
  wrong input optimises for the wrong path.
- Rebuild the profile after every source change.

Measured in `edge-ai-performance-aware-course:latest` (GCC 16), 5 runs: 0.43-0.44 ns/iter with
the profile, 0.43-0.44 without. This kernel is a branch-free loop, so PGO has
nothing to learn; the gain on branchy code is unmeasured here.

## Part B: clang-tidy — the guardrail

`clang-tidy` ships with LLVM, has ~400 named checks, and is the team-level
way to enforce the patterns from earlier lessons. The `.clang-tidy` file in
this directory is a drop-in config you can use on any project.

### B.1 The checks that matter for performance

| Check | Catches | Earlier lesson |
|-------|---------|----------------|
| `performance-unnecessary-value-param` | Non-trivial type by value, used as const-ref | L4 string_view |
| `performance-unnecessary-copy-initialization` | Silent copy from const-returning member | L5 buffers |
| `performance-for-range-copy` | `for (auto x : ...)` over non-trivial container | — |
| `performance-inefficient-vector-operation` | `emplace_back` in loop without `reserve` | L5 pre-alloc |
| `performance-noexcept-move-constructor` | Missing `noexcept` — vector falls back to copy | L5 buffers |
| `performance-move-const-arg` | `std::move` on const — silently copies | — |
| `modernize-use-emplace` | `push_back(T{args...})` — use `emplace_back` | L5 |
| `modernize-pass-by-value` | `const T&` in ctor for a will-own member | L5 |
| `bugprone-implicit-widening-of-multiplication-result` | Overflow before widening | L11 |

### B.2 CMake integration (two lines)

```cmake
find_program(CLANG_TIDY_EXE clang-tidy REQUIRED)
set(CMAKE_CXX_CLANG_TIDY
    ${CLANG_TIDY_EXE}
    -warnings-as-errors=*
    --extra-arg=-std=c++23)
```

CMake then invokes `clang-tidy` as part of every `add_library` /
`add_executable` target. No custom targets, no `.tidy` files. Opt a target
*out* with `set_target_properties(<tgt> PROPERTIES CXX_CLANG_TIDY "")`.

### B.3 The `dirty_code.cpp` ↔ `clean_code.cpp` exercise

`dirty_code.cpp` deliberately contains five `performance-*` / `modernize-*`
violations. `clean_code.cpp` is the fixed version. Run:

```bash
clang-tidy dirty_code.cpp -- -std=c++23
```

and watch five errors fire. Apply the fixes yourself, then compare against
`clean_code.cpp`.

No `--warnings-as-errors=*` on that line, and none in `CMAKE_CXX_CLANG_TIDY`
either. `.clang-tidy`'s `WarningsAsErrors` already names which checks are
errors; the flag overrides it and promotes everything, including a
`readability-identifier-naming` complaint about `constexpr int N` in
`polynomial_flags.cpp` that has nothing to do with this exercise. The config
file is the policy. A flag that quietly outranks it is how you end up with a
build that fails on a naming nit and a reviewer who turns the whole thing off.

### B.4 The GitHub Actions workflow

`.github/workflows/clang-tidy.yml` is a minimal job that runs `clang-tidy` on
the files a PR changed. Drop it into any project:

```yaml
name: clang-tidy
on: [pull_request]
jobs:
  lint:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@v4
        with: { fetch-depth: 0 }
      - run: sudo apt-get update && sudo apt-get install -y clang-tidy-19
      - run: cmake -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
      - run: |
          git diff --name-only --diff-filter=AM origin/main...HEAD \
            | grep -E '\.(cpp|h|hpp)$' \
            | xargs -r clang-tidy-19 -p build --warnings-as-errors=*
```

## Exercises

1. **Flag matrix.** Run `./run_benchmarks.sh`, which builds
   `polynomial_flags.cpp` three ways — `-O2`, `-O3` plus your architecture's
   baseline, and that again with `-ffast-math` — picking the `-march` value
   from `uname -m`. Check whether the middle build regresses on your CPU and
   compiler: on the i7-12700H class laptop it matches `-O2` with g++ 13 and
   g++ 16, as it does on an Orin NX. Document the crossover point,
   and the architecture and compiler you measured it on.
2. **clang-tidy fixes.** Run clang-tidy on `dirty_code.cpp`, list every
   warning, fix them one by one until the build passes. Compare your fix to
   `clean_code.cpp`.
3. **Enable the guardrail on L4.** Copy `.clang-tidy` into `ai-cpp-l4/`, add
   the CMake stanza to `L4/CMakeLists.txt`, and run the build. Fix any
   violations it surfaces (expect 1–3).
4. **Wire up CI.** Copy `.github/workflows/clang-tidy.yml` to your own
   project. Open a deliberately bad PR (insert `for (auto x : vec)` for a
   vector of strings) and confirm CI fails.

## References

This lesson compiles patterns from two blog posts:

- *C++ Low-Latency Patterns, Benchmarked* — the 15 patterns these tools
  enforce.
- *C++ Low-Latency, Enforced: __builtin_*, Compiler Flags, and clang-tidy* —
  the full writeup with nanobench numbers for every technique.

Both at [pavelguzenfeld.com](https://pavelguzenfeld.com/).

## Files in this directory

| File | Purpose |
|------|---------|
| `polynomial_flags.cpp` | Auto-vectorisable kernel for the flag-matrix exercise |
| `dirty_code.cpp` | Deliberately contains 5 `performance-*` violations |
| `clean_code.cpp` | The fixed version — use to check your work |
| `.clang-tidy` | Drop-in config enabling `performance-*` + `modernize-*` |
| `CMakeLists.txt` | Builds all three binaries with `CMAKE_CXX_CLANG_TIDY` wired in |
| `run_benchmarks.sh` | Compiles `polynomial_flags.cpp` three ways and times each |
| `clang-tidy.yml` | GitHub Actions workflow template (copy to `.github/workflows/`) |
