# Lesson 12: Compiler Flags and clang-tidy -- Enforcing Performance in CI

## Video 12.1: Three Rings of Enforcement (~8 min)

### Slides
- Slide 1: The goal -- Pick the right compiler flags, wire `clang-tidy` into CMake and GitHub Actions, and turn the performance patterns from earlier lessons into build failures when a teammate regresses them.
- Slide 2: Where we are -- L6 taught you to measure. L8 taught you to move work to compile time. This lesson makes the fast path the only path.
- Slide 3: Ring 1, source-level opt-ins -- `__builtin_*` intrinsics, `[[likely]]`/`[[unlikely]]`, `std::popcount`, `std::byteswap`. One programmer types the right call. Covered in L8.
- Slide 4: Ring 2, project-level flags -- `-O2`, `-march=x86-64-v3`, `-ffast-math`, `-Wpessimizing-move`. Every file in the binary inherits them.
- Slide 5: Ring 3, team-level guardrail -- `clang-tidy` configured via `.clang-tidy` and run on every PR in CI. Catches regressions before they merge.

### Key Takeaway
- Source-level calls depend on one programmer remembering; flags and clang-tidy apply to everyone.

## Video 12.2: Optimisation Levels and Microarchitecture (~12 min)

### Slides
- Slide 1: The levels -- `-O0` for gdb, `-Og` for dev builds, `-O2` the production default, `-O3` for hot paths (measure first), `-Os` for embedded and i-cache-bound code, `-Ofast` breaks IEEE-754 and is deprecated since clang 19.
- Slide 2: `-O3` is not always faster -- Bigger inlining and unrolling budgets can overflow the i-cache in large binaries. `-O2` is the right default for 95% of production code.
- Slide 3: `-march` levels -- `x86-64` (SSE2), `x86-64-v2` (SSE4.2), `x86-64-v3` (AVX2, BMI2, FMA), `x86-64-v4` (AVX-512), `native` (whatever this CPU has).
- Slide 4: AVX-512 is not a given -- Intel fused it off on Alder Lake, so the i7-12700H cannot run a v4 binary. Zen 4 is AMD's first core with AVX-512. Build for `x86-64-v3` if it must run on both.
- Slide 5: `-march` does not travel -- `x86-64-v3` on an aarch64 compiler is `error: unknown value`, not a slower binary. The lesson's CMake picks the baseline from `CMAKE_SYSTEM_PROCESSOR` and warns on anything unknown.
- Slide 6: `native` bakes in the build agent -- It encodes the machine that ran the compiler, not the device that runs the binary.

### Key Takeaway
- A `-march` value is an assumption about the silicon. For a target you have not thought about, use the conservative default.

## Video 12.3: -ffast-math, -flto and PGO (~12 min)

### Slides
- Slide 1: What `-ffast-math` bundles -- `-fassociative-math` (sums can reorder, unlocks reduction SIMD), `-ffinite-math-only` (assume no NaN/Inf), `-fno-signed-zeros` (`-0 == 0`).
- Slide 2: When it pays -- Isolated compute kernels with bounded inputs. When it does not: anywhere NaN has a meaning, or sums must match bit-for-bit across runs.
- Slide 3: Measure the gotcha yourself -- `-march=x86-64-v3` without `-ffast-math` buys nothing over `-O2` on a float reduction. `polynomial_flags.cpp` reproduces the effect.
- Slide 4: `-flto` -- Keeps the intermediate form in the object files and re-optimises at link time, so calls across `.cpp` files can inline. Pass it at compile and link time.
- Slide 5: PGO -- `-fprofile-generate`, run on a realistic workload, then `-fprofile-use`. Use the same `-o` in both builds or GCC warns `-Wmissing-profile` and ignores the profile. Rebuild the profile after every source change.
- Slide 6: Honest limits -- The lesson's kernel is one translation unit and branch-free, so the cross-file LTO gain and the PGO gain on branchy code are unmeasured here.

### Key Takeaway
- Each flag is a trade. Know what it assumes, and measure on your compiler and CPU.

## Video 12.4: Warning Flags and -fno-exceptions (~6 min)

### Slides
- Slide 1: Warnings that catch performance bugs -- `-Wpessimizing-move` (`return std::move(local);` defeats NRVO), `-Wrange-loop-construct` (silent copy in range-for), `-Wnrvo` (GCC 14+).
- Slide 2: Global state -- `-Wexit-time-destructors` and `-Wglobal-constructors` flag globals with non-trivial destructors or constructors.
- Slide 3: `-fno-exceptions` and `-fno-rtti` -- Chromium and LLVM disable both. The speed gain is small; the binary shrinks 10-25%, easing i-cache pressure.
- Slide 4: The caveat -- A library compiled with exceptions cannot safely be linked against code compiled without them.

### Key Takeaway
- Add the performance warnings to your `-Wall -Wextra -Werror` stack so every warning is a bug that does not land.

## Video 12.5: clang-tidy as the Guardrail (~12 min)

### Slides
- Slide 1: The performance checks -- `performance-unnecessary-value-param`, `performance-unnecessary-copy-initialization`, `performance-for-range-copy`, `performance-inefficient-vector-operation`, `performance-noexcept-move-constructor`, `performance-move-const-arg`.
- Slide 2: Modernize and bugprone -- `modernize-use-emplace`, `modernize-pass-by-value`, `bugprone-implicit-widening-of-multiplication-result` (overflow before widening, from L11).
- Slide 3: CMake integration -- `find_program(CLANG_TIDY_EXE clang-tidy REQUIRED)` and `set(CMAKE_CXX_CLANG_TIDY ...)`. Every target is linted. Opt one out with `set_target_properties(<tgt> PROPERTIES CXX_CLANG_TIDY "")`.
- Slide 4: The config is the policy -- `.clang-tidy`'s `WarningsAsErrors` names which checks are errors. Passing `--warnings-as-errors=*` overrides it and promotes everything, including naming nits.
- Slide 5: GitHub Actions -- `clang-tidy.yml` runs `clang-tidy-19` on files changed in the PR, using `git diff --name-only --diff-filter=AM origin/main...HEAD`.

### Live Demo
- Run `clang-tidy dirty_code.cpp -- -std=c++23` and watch five violations fire. Fix them, then compare with `clean_code.cpp`.

### Key Takeaway
- A regression that fails CI never reaches review. The `.clang-tidy` file, not an ad hoc flag, decides what fails.
