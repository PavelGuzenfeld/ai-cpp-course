# Lesson 20: Numerical Robustness in Stateful Pipelines

## Video 20.1: NaN Poisoning of Persistent State (~8 min)

### Slides
- Slide 1: Stateless vs stateful -- In a stateless function a NaN is one wrong answer for one call. In a filter, a tracker, or any recurrent model the bad value is written into the state, and every subsequent step reads it.
- Slide 2: Why it never recovers -- `nan != nan`, and `finite + nan == nan` for every finite operand. After one non-finite sample, every later `update()` computes `finite * finite + finite * nan`, which is still `nan`.
- Slide 3: The naive filter -- `mean_ = alpha_ * x + (1 - alpha_) * mean_` with no check on `x`. One bad frame wedges it permanently.
- Slide 4: Coast, do not update -- `if (!std::isfinite(x)) return;` holds the previous state. The fix is deciding what to do once you detect the NaN, not detecting it.
- Slide 5: The evidence -- `test_integration_robustness.py` replays a 1000-frame stream with one poisoned sample at frame 900. The naive filter is `nan` from frame 900 onward; the coasting filter is unaffected.

### Key Takeaway
- Persistent state is where a single non-finite value becomes permanent. Decide the recovery policy for what you write into state, not just what you detect.

## Video 20.2: Underflow That Looks Like a NaN Bug (~8 min)

### Slides
- Slide 1: Underflow to zero -- `exp(x)` underflows to exactly `0.0` in double precision below roughly `-745`.
- Slide 2: The hidden division by zero -- A mode-probability normalisation that computes `exp(log_likelihood)` directly can see every mode underflow for a heavy-tailed outlier, then divide by a sum of `0.0` and produce `nan` from code that never looked like it could.
- Slide 3: Log-sum-exp -- Subtract the maximum log-likelihood before exponentiating, then add it back after the log: `max_ll + std::log(sum)`. The largest term is `exp(0) = 1`, so the sum never underflows.
- Slide 4: Real inputs, not synthetic edge values -- `test_robustness.py` feeds both functions `[-800, -820, -900]`. `naive_likelihood_sum` returns exactly `0.0`; `log_sum_exp` stays finite.

### Key Takeaway
- Stay in log space and subtract the maximum. The exponent threshold is per term, so a sum of ordinary-looking terms can still underflow.

## Video 20.3: assert Is Not a Guard (~6 min)

### Slides
- Slide 1: A check that reads like a guard -- `assert(dim > 0 && "dimension must be positive");` in `validate_dimension`.
- Slide 2: What NDEBUG does -- `assert` compiles to nothing under `-DNDEBUG`, which is what a CMake `Release` build defines by default. The precondition can ship with no check at all.
- Slide 3: Built twice -- `assert_example.cpp` produces `assert_example_checked` and `assert_example_ndebug`. Given `-1`, the checked build aborts with `SIGABRT` (exit 134); the NDEBUG build prints `validated dimension: -1` and exits 0.
- Slide 4: Portable -- Both variants behave identically on x86-64 and on aarch64 (Orin NX, JP6.2).

### Key Takeaway
- `assert` is a debug-only check. A guard that must survive Release needs a real branch that returns or throws.

## Video 20.4: UB From a Float-to-Int Cast (~10 min)

### Slides
- Slide 1: Not a large number -- A non-finite `double` reaching `static_cast<int>` is undefined behaviour.
- Slide 2: Catch it with UBSan -- Build `ubsan_example` with `-DENABLE_SANITIZERS=ON`. `float-cast-overflow` is not part of GCC's default `-fsanitize=undefined` group, so `CMakeLists.txt` lists it on its own.
- Slide 3: A hard stop -- `-fno-sanitize-recover` makes the report abort the process instead of printing and continuing.
- Slide 4: Two machines, two wrong answers -- Compiled `-O2` with no sanitizer, `(int)NaN` is -2147483648 on x86-64 (i7-12700H) and 0 on aarch64 (Orin NX, JP6.2).
- Slide 5: Why they differ -- x86-64 lowers the cast to `cvttsd2si`, which returns `INT_MIN` for every invalid conversion. aarch64 lowers it to `fcvtzs`, which saturates: NaN to 0, positive overflow to `INT_MAX`. Only the `-Inf` row agrees.
- Slide 6: The 0 is the dangerous one -- A NaN that arrives as `INT_MIN` tends to blow up quickly. A NaN that arrives as a plausible-looking 0 travels.

### Key Takeaway
- Never rely on what an invalid cast returns. Check finiteness first, and run UBSan with `float-cast-overflow` requested explicitly.

## Video 20.5: -ffast-math and NaN Handling (~5 min)

### Slides
- Slide 1: Where it is already on -- L1 and L2 ship `-ffast-math` by default for their SIMD and cache-locality benchmarks.
- Slide 2: What it permits -- The compiler may assume no NaNs and no infinities appear, so `std::isfinite` and `x != x` checks can be optimised away.
- Slide 3: Why this module leaves it off -- The NaN-detection code depends on IEEE 754 semantics being honoured. Mixing the two silently reintroduces the bug this lesson fixes.
- Slide 4: Denormals -- Neither x86-64 nor aarch64 flushes denormals to zero at `-O2`. Flush-to-zero on aarch64 is an FPCR setting you get from `-ffast-math`.

### Key Takeaway
- Finiteness checks and `-ffast-math` do not mix. Keep fast-math out of any module whose correctness depends on detecting NaN.
