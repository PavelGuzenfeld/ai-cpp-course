# Lesson 18 Quiz: Golden Oracles and Sanitizers

## Q1: What makes a reference implementation a valid golden oracle for `box_blur()`?

- a) It is the same C++ loop rewritten with different variable names
- b) It is the previous commit of `filter_native.cpp`
- c) It is a second, independent implementation, such as a NumPy version using `np.pad` and slicing that sums the window in a different order
- d) It is a hand-picked list of expected output values taken from a run of the code

**Answer: c)** The README states the oracle is "not the code under test". A transcription of the C++ loop shares its mistakes, so it cannot catch them.

## Q2: In `tolerance = eps32 * (2 * radius + 1) ** 2 * 5`, what does the factor of 5 account for?

- a) A margin for the two implementations disagreeing on summation order
- b) The number of threads used by the test
- c) The float64 to float32 conversion of the threshold
- d) The pixels near the threshold that are allowed to disagree

**Answer: a)** `eps32` is float32 machine epsilon, `(2 * radius + 1) ** 2` is the number of terms summed per pixel, and the 5x is a margin for summation-order disagreement. The tolerance is derived, not picked to pass.

## Q3: Why is max-abs-diff the wrong metric for `threshold_mask()`?

- a) It cannot compare boolean arrays of different sizes
- b) It is too slow for large images
- c) NumPy does not support it for float32 inputs
- d) A hard nonlinearity flips pixels on tiny float drift, so a value correct to many decimals can land on the wrong side of the cutoff

**Answer: d)** The README quotes "a hard nonlinearity flips pixels on ~1e-4 float drift". The test uses mask-disagreement rate bounded to the known boundary pixels: `disagreeing_pixels <= set(boundary_pixels)`.

## Q4: Why does `python3 -c 'import filter_native'` fail on an ASan build, and what fixes it?

- a) The CMake flag `-DENABLE_SANITIZERS=ON` was not passed; rebuild with it
- b) `python3` was never linked against ASan and the runtime does not come first when the `.so` is `dlopen`'d; preload it with `LD_PRELOAD`
- c) ASan cannot instrument C++ code called from Python; switch to Valgrind
- d) The module needs `ASAN_OPTIONS=detect_leaks=1`; set it before importing

**Answer: b)** ASan's runtime must be loaded first to intercept every allocation. The README's fix is `LD_PRELOAD=$ASAN_LIB`, "not a CMake flag".

## Q5: Why does the lesson run ASan with `ASAN_OPTIONS=detect_leaks=0`?

- a) It turns off ASan entirely so the tests run faster
- b) `box_blur` and `parse_record` are known to leak, and the setting hides them
- c) Preloading ASan instruments the interpreter's own startup allocations, which CPython never frees before `exit()`, so LeakSanitizer reports hundreds of leaks unrelated to the lesson's code
- d) TSan and ASan cannot both be enabled unless leak detection is off

**Answer: c)** Only the "nothing outstanding at exit" check is off. Heap-buffer-overflow, use-after-free and the other detectors stay armed.

## Q6: What went wrong when `box_blur` used `nb::call_guard<nb::gil_scoped_release>()` for its whole body?

- a) The returned `nb::capsule` and `nb::ndarray` are Python objects, and they were built while the GIL was released, which crashed the concurrent-threads test
- b) The GIL was never released, so the 8 threads ran one at a time
- c) The compute loop read the input array after Python freed it
- d) `call_guard` is not supported by nanobind

**Answer: a)** The fix is a manually scoped `nb::gil_scoped_release` around only the pure-compute loop, ending before any Python object is constructed.

## Q7: The TSan lane fails to start in Docker with "unable to disable ASLR". What does the lesson prescribe?

- a) Add `-DENABLE_SANITIZERS=ON` to the build
- b) Set `ASAN_OPTIONS=detect_leaks=0`
- c) Build with clang instead of g++
- d) Run the container with `--security-opt seccomp=unconfined`

**Answer: d)** TSan needs to disable ASLR for its fixed shadow-memory layout, and Docker's default seccomp profile blocks that.
