# Lesson 18: Golden Oracles and Sanitizers on a Real Project

## Video 18.1: Golden Oracles and Derived Tolerances (~10 min)

### Slides
- Slide 1: The problem -- Numerical kernels have no closed-form answer you can write in a test. Checking the C++ against a transcription of the same C++ loop proves nothing.
- Slide 2: Golden oracle -- A reference implementation that is not the code under test. In production: a well-known CV library for a hand-written kernel, an fp32 CPU runtime for fp16 accelerated inference (matched to IoU 0.97-0.996, not exact equality).
- Slide 3: box_blur against NumPy -- `test_validation.py` checks `box_blur()` against a NumPy version that sums the window in a different order (`np.pad` plus slicing), not a copy of the C++ loop.
- Slide 4: Derived tolerance -- `tolerance = eps32 * (2 * radius + 1) ** 2 * 5`. float32 machine epsilon, times the terms summed per pixel, times a 5x margin for summation-order disagreement.
- Slide 5: Why derive it -- A tolerance that is not derived is a hole sized to whatever the implementation happened to produce.

### Key Takeaway
- A golden oracle is a second, independent implementation, and its tolerance comes from a derivation, not from a number that happens to pass.

## Video 18.2: Choosing the Metric (~8 min)

### Slides
- Slide 1: Linear stages -- max-abs-diff is the right metric for `box_blur`.
- Slide 2: Thresholded stages -- A hard nonlinearity flips pixels on ~1e-4 float drift. A value correct to eleven decimal places can still land on the wrong side of the cutoff.
- Slide 3: threshold_mask test -- A few pixels are placed within float32 rounding distance of the threshold and compared against a float64 oracle. Those pixels may disagree; nothing else may.
- Slide 4: The assertion -- `disagreeing_pixels <= set(boundary_pixels)`. Demanding an exact mask match would fail on every run for a reason unrelated to correctness.

### Key Takeaway
- For a thresholded stage, use mask-disagreement rate bounded to the known boundary pixels.

## Video 18.3: ASan and UBSan on a Python Extension (~12 min)

### Slides
- Slide 1: Why L11's example does not carry over -- A standalone binary never meets `dlopen`. A nanobind module is loaded into the interpreter by `dlopen`.
- Slide 2: The dlopen trap -- `python3 -c 'import filter_native'` fails with "ASan runtime does not come first in initial library list". `python3` was never linked against ASan, so the runtime arrives too late.
- Slide 3: The fix -- `LD_PRELOAD=$(g++-16 -print-file-name=libasan.so)`, not a CMake flag.
- Slide 4: detect_leaks=0 -- Preloading ASan instruments the interpreter's own startup allocations, which CPython never frees before `exit()`. LeakSanitizer reports hundreds as leaks regardless of your code.
- Slide 5: What stays armed -- Heap-buffer-overflow, use-after-free and the other detectors still run. Only the outstanding-at-exit check is off.
- Slide 6: Third-party findings -- Fix your own code, never suppress it. A known external issue gets a named, tagged suppression entry saying which library and why, never a suite-wide disable.

### Key Takeaway
- Sanitizers on a dlopen'd extension need `LD_PRELOAD`, and the leak check is narrowed by name, not blanket-disabled.

## Video 18.4: TSan and the GIL-Release Bug (~12 min)

### Slides
- Slide 1: The TSan lane -- Build with `-DENABLE_TSAN=ON`, preload `libtsan.so`, run pytest.
- Slide 2: The stress test -- `test_integration_validation.py` calls `box_blur`, `threshold_mask` and `parse_record` from 8 Python threads. Each releases the GIL for its C++ work, so the execution is concurrent, not GIL-serialized.
- Slide 3: Docker and ASLR -- Under the default seccomp profile TSan fails with "unable to disable ASLR". Run the TSan lane with `--security-opt seccomp=unconfined`.
- Slide 4: The bug the tests caught -- `nb::call_guard<nb::gil_scoped_release>()` released the GIL for the whole body. The returned `nb::capsule` and `nb::ndarray` are Python objects, built with the GIL released. The interpreter crashed.
- Slide 5: The fix -- A manually scoped `nb::gil_scoped_release` around only the pure-compute loop, ending before any Python object is constructed.

### Key Takeaway
- Release the GIL only around pure compute, and let a concurrent test prove it.

## Video 18.5: Fuzzing: Two Harnesses, One Real (~8 min)

### Slides
- Slide 1: The parser -- `record_parser.hpp` reads a header (magic, version, length, checksum). A parser that trusts `length` without checking the bytes left in the buffer is an overrun waiting to happen.
- Slide 2: The deterministic sweep -- The parametrized corpus in `test_validation.py` always runs the same fixed cases. It catches regressions and never goes deeper. A smoke test, not a fuzzer.
- Slide 3: The real fuzzer -- `fuzz/fuzz_parser.cpp`, built as `fuzz_parser_libfuzzer`, links `record_parser.hpp` directly under `-fsanitize=fuzzer,address,undefined` and requires clang.
- Slide 4: Coverage guidance -- libFuzzer mutates inputs and reinterprets raw bytes as header fields, finding length and checksum boundary cases nobody enumerated by hand.

### Key Takeaway
- The sweep catches regressions; the fuzzer finds what you did not think to write.
