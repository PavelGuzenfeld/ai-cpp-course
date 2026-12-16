# Lesson 12 Quiz: Compiler Flags and clang-tidy

## Q1: Why does the lesson call `-O3` "not always faster" than `-O2`, the production default?

- a) `-O3` disables inlining to keep the binary small
- b) `-O3` turns on `-ffast-math`, which changes results
- c) `-O3` has larger inlining and loop-unrolling budgets, which can overflow the i-cache in large binaries
- d) `-O3` only works on aarch64

**Answer: c)** The README lists `-O3` as "+ larger inlining budget, + loop unrolling" and says those bigger budgets can overflow the i-cache in large binaries. That is why `-O3` is for hot paths and "measure first". `-ffast-math` is part of `-Ofast`, not `-O3`.

## Q2: A team builds with `-march=x86-64-v4` and ships to a laptop with an i7-12700H. What happens?

- a) The binary cannot run, because `x86-64-v4` needs AVX-512 and the i7-12700H has none
- b) The binary runs, but slower than an `x86-64-v3` build
- c) The compiler silently falls back to `x86-64-v3`
- d) The binary runs, but only on the E-cores

**Answer: a)** The README states that `x86-64-v4` needs AVX-512, that Intel fused it off on Alder Lake, and that the course's i7-12700H "cannot run a v4 binary". Its advice for a binary that must run on both Ryzen 7000 and Alder Lake is to build for `x86-64-v3`.

## Q3: What happens when you pass `-march=x86-64-v3` to a compiler targeting aarch64?

- a) A warning, then a slower binary
- b) The flag is ignored and the build succeeds
- c) The compiler picks `armv8.2-a+simd` for you
- d) A compile error: `unknown value 'x86-64-v3' for '-march'`, so there is no binary

**Answer: d)** The README shows the `cc1plus` error and says you get "no binary", not a warning or a slower one. The lesson's `CMakeLists.txt` now picks `x86-64-v3` on x86-64, `armv8.2-a+simd` on aarch64, and nothing with a warning on any other `CMAKE_SYSTEM_PROCESSOR`.

## Q4: Which `-ffast-math` sub-flag lets the compiler reorder a floating-point sum so a reduction can use SIMD?

- a) `-ffinite-math-only`
- b) `-fassociative-math`
- c) `-fno-signed-zeros`
- d) `-fno-exceptions`

**Answer: b)** The README lists `-fassociative-math` as "sums can reorder (unlocks reduction SIMD)". `-ffinite-math-only` assumes no NaN/Inf and `-fno-signed-zeros` treats `-0 == 0`. `-fno-exceptions` is unrelated to `-ffast-math`.

## Q5: Why does the lesson's `clang-tidy dirty_code.cpp -- -std=c++23` command leave out `--warnings-as-errors=*`?

- a) clang-tidy does not accept that flag on the command line
- b) The flag makes clang-tidy skip the `performance-*` checks
- c) `.clang-tidy`'s `WarningsAsErrors` already names which checks are errors, and the flag overrides it and promotes every warning, including naming nits unrelated to the exercise
- d) CMake adds the flag automatically, so repeating it is redundant

**Answer: c)** The README says "The config file is the policy" and that the flag "quietly outranks it", so a `readability-identifier-naming` complaint about `constexpr int N` in `polynomial_flags.cpp` would fail the build too. A build that fails on a naming nit is how a team ends up turning the whole check off.

## Q6: How must `-flto` be passed for link-time optimisation to work?

- a) At compile time and at link time
- b) At link time only
- c) At compile time only
- d) Only together with `-fprofile-use`

**Answer: a)** The README says `-flto` keeps the compiler's intermediate form in the object files and re-runs the optimiser at link time over the whole program, so it must be passed at compile **and** link time. Its example is `g++ -O2 -flto -std=c++23 polynomial_flags.cpp -o poly_lto`.

## Q7: You build with `-fprofile-generate -o poly`, run `./poly`, then rebuild with `-fprofile-use -o poly_pgo`. GCC warns `-Wmissing-profile`. What went wrong?

- a) The instrumented binary was run on too small a workload
- b) `-fprofile-use` needs `-O3`
- c) The profile is older than the source file
- d) The `.gcda` file name derives from `-o`, so the second build looked for a different name and optimised without the profile

**Answer: d)** The README says the run writes `poly-polynomial_flags.gcda` and "the name derives from `-o`, so use the same `-o` in both builds". Otherwise GCC warns `-Wmissing-profile` and optimises without the profile.
