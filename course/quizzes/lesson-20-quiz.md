# Lesson 20 Quiz: Numerical Robustness in Stateful Pipelines

## Q1: Why does one non-finite sample permanently wedge `NaiveFilter`, while a stateless function would be wrong only once?

- a) The filter's `alpha_` is overwritten with `nan` and never restored
- b) The `nan` is written into `mean_`, and every later `update()` computes `finite * finite + finite * nan`, which is still `nan`
- c) `std::isfinite` is called on every sample and throws on the second one
- d) A `double` that has held `nan` can no longer store a finite value

**Answer: b)** `finite + nan == nan` for every finite operand, so once `mean_` holds `nan` each later update reads it and writes `nan` back. The lesson's test replays 1000 frames with one poisoned sample at frame 900, and the naive filter is `nan` from frame 900 onward.

## Q2: What is the fix the lesson applies in `CoastingFilter`?

- a) Detect the NaN and log it, then write it into the state anyway
- b) Reset `mean_` to `0.0` whenever a bad sample arrives
- c) Return early when `!std::isfinite(x)`, holding the previous state instead of writing a non-finite value into it
- d) Clamp every sample to the range `[-745, 745]` before updating

**Answer: c)** The fix is deciding what to do once the NaN is detected: coast, and leave `mean_` unchanged. The test confirms `CoastingFilter` keeps its value across a `nan` and also discards infinity. Resetting to a default is a different policy, left as exercise 2.

## Q3: A mode-probability normaliser computes `exp(log_likelihood)` for each mode and divides by the sum. For a heavy-tailed outlier it returns `nan`. What happened?

- a) `exp` returned `inf` for the most negative term
- b) Every term underflowed to exactly `0.0`, so the normalisation divided by a sum of `0.0`
- c) `std::log` was called on a negative number
- d) The terms overflowed past the maximum double and wrapped around to negative

**Answer: b)** `exp(x)` underflows to exactly `0.0` in double precision below roughly `-745`. The lesson's inputs `[-800, -820, -900]` are all below that threshold, so `naive_likelihood_sum` returns exactly `0.0` and the later division produces `nan`.

## Q4: Why does `log_sum_exp` stay finite on `[-800, -820, -900]`?

- a) It uses `float` instead of `double`, which has a wider exponent range
- b) It skips every term below `-745`
- c) It subtracts the largest log-likelihood before exponentiating, so the largest term is `exp(0) = 1` and the sum cannot underflow
- d) It sorts the inputs and adds the smallest first

**Answer: c)** The code computes `max_ll + std::log(sum)` where `sum` accumulates `exp(x - max_ll)`. The maximum contributes exactly `1`, so `sum >= 1` and the log is always defined.

## Q5: `assert(dim > 0 && "dimension must be positive")` guards `validate_dimension`. A Release build is run with `-1`. What happens, and why?

- a) It aborts with exit 134, because `assert` is always active
- b) It aborts only on aarch64, because x86-64 ignores the assertion
- c) It throws `std::invalid_argument` from the assert macro
- d) It prints `validated dimension: -1` and exits 0, because `assert` compiles to nothing under `-DNDEBUG`, which a CMake `Release` build defines by default

**Answer: d)** `assert_example_ndebug` silently accepts the negative dimension and exits 0, while `assert_example_checked` aborts with `SIGABRT` (exit 134). The lesson states both variants behave identically on x86-64 and aarch64.

## Q6: The same `-O2` build executes `static_cast<int>(NaN)` on x86-64 and on aarch64. What does each print, and what explains it?

- a) -2147483648 on x86-64 (`cvttsd2si` returns `INT_MIN`) and 0 on aarch64 (`fcvtzs` saturates NaN to 0)
- b) 0 on both, because NaN converts to zero by the C++ standard
- c) 0 on x86-64 and -2147483648 on aarch64
- d) 2147483647 on both, because a NaN is treated as positive overflow

**Answer: a)** Only the `-Inf` row of the lesson's table agrees across the two machines. The lesson calls the aarch64 result the dangerous one: a NaN that arrives as a plausible-looking 0 travels, while `INT_MIN` tends to blow up quickly.

## Q7: Your UBSan build of `ubsan_example` does not trap the NaN-to-int cast. What does the lesson say to check?

- a) That `-fsanitize=undefined` is not enough, because `float-cast-overflow` is not in GCC's default group and must be requested explicitly
- b) That the build type is `Release`, because UBSan only reports in optimised code
- c) That `-ffast-math` is enabled, because UBSan needs it to see floating-point values
- d) That `-fsanitize-recover` is set, otherwise the process continues silently

**Answer: a)** `CMakeLists.txt` lists `float-cast-overflow` on its own for that reason. With `-fno-sanitize-recover` the report is a hard stop that aborts the process, not a print-and-continue.

## Q8: Why does this lesson's module not enable `-ffast-math`, even though L1 and L2 ship it by default?

- a) `-ffast-math` makes `exp` underflow at a smaller threshold
- b) `-ffast-math` disables `assert` the same way `-DNDEBUG` does
- c) `-ffast-math` is not supported on aarch64
- d) `-ffast-math` lets the compiler assume no NaNs or infinities, so `std::isfinite` and `x != x` checks can be optimised away, reintroducing the bug the lesson fixes

**Answer: d)** The NaN-detection code depends on IEEE 754 semantics being honoured. Mixing the two silently removes the exact finiteness checks the lesson relies on.
