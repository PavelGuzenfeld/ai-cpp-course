# Lesson 15: Threading and Atomics -- What the GIL Was Hiding

## Video 15.1: Data Races and the Publish Sequence (~10 min)

### Slides
- Slide 1: What the GIL hid -- One thread runs Python bytecode at a time, so a race between two Python threads is rarely a memory-corruption problem. C++ has no such guarantee.
- Slide 2: Data race vs race condition -- A data race is two threads touching the same memory, at least one a write, with no ordering between them: undefined behaviour. A race condition is an outcome that depends on timing, and can happen with no data race at all (two well-synchronized threads racing for a lock).
- Slide 3: SpscRing push -- Write `buffer_[head]` first, then `head_.store(next, std::memory_order_release)`. The consumer's `acquire` load of `head_` is guaranteed by the C++ memory model to see everything the producer wrote before the matching `release` store.
- Slide 4: The bug -- `BrokenSpscRing` stores the head first and writes the slot second. A consumer that sees the new head reads whatever was in that slot on a previous lap of the ring.
- Slide 5: Reproducing it on every run -- `BrokenSpscRing::push` adds a deliberate 20 microsecond delay between the two statements. Not realistic, but it widens the race window so the bug does not depend on timing luck.

### Key Takeaway
- Write the data, then publish the index. Reversing that order is the bug, not the choice of memory order.

## Video 15.2: volatile, atomics and locks (~8 min)

### Slides
- Slide 1: volatile is not atomic -- `volatile` only stops the compiler from eliding or reordering accesses relative to other volatile accesses. It says nothing about inter-thread visibility or ordering, and gives no atomicity for multi-byte types.
- Slide 2: std::atomic -- The only standard tool that gives both atomicity and a specified ordering with other threads: `memory_order_relaxed`, `acquire`, `release`, `seq_cst`.
- Slide 3: Why SpscRing needs no mutex -- One producer and one consumer touch different indices: push moves `head_`, pop moves `tail_`.
- Slide 4: When a lock is the honest answer -- With more than one producer or consumer that stops being true. `head_.load(relaxed)` followed by `head_.store()` is not a read-modify-write. A lock-free structure retrofitted for multiple writers without redesign is how these bugs ship.

### Key Takeaway
- A lock-free structure is correct only for the concurrency shape it was designed for (SPSC, MPMC, ...).

## Video 15.3: nb::gil_scoped_release and Free-Threading (~10 min)

### Slides
- Slide 1: The fake concurrency -- A C++ call that does not release the GIL blocks every other Python thread for its entire duration.
- Slide 2: The release -- `nb::gil_scoped_release release;` inside `busy_wait_ms` lets a background Python thread run while C++ sleeps.
- Slide 3: Measured, 3.14.4 with the GIL -- A Python thread counting during a 200 ms `busy_wait_ms`: 158k-242k counts while held, 7.1M-7.4M released, a ratio of 31-47.
- Slide 4: Measured, 3.14.11t with the GIL off -- 3.32M-3.38M held against 3.30M-3.38M released, a ratio of 0.98-1.01. There is no GIL to release, so the measurement flattens.
- Slide 5: Keep the release anyway -- `test_concurrency.py` skips the 5x assertion when the GIL is off and asserts the ratio stays between 0.5 and 2. The module still has to behave on a GIL build.
- Slide 6: The FREE_THREADED flag -- `concurrency_native` passes `FREE_THREADED` to `nanobind_add_module`. Without it a free-threaded CPython turns the GIL back on at import and warns.

### Key Takeaway
- `nb::gil_scoped_release` is what makes a C++ call concurrent with Python on a GIL build. Free-threaded builds make it a no-op, so keep it for both.

## Video 15.4: ThreadSanitizer (~6 min)

### Slides
- Slide 1: Deterministic detection -- TSan reports the race regardless of whether the host's memory model happens to reorder visibly.
- Slide 2: Build -- `cmake ../ai-cpp-l15 -DENABLE_TSAN=ON -DCMAKE_BUILD_TYPE=Debug`, then `make tsan_race_demo`.
- Slide 3: Run -- `./tsan_race_demo correct` passes with no warning. `./tsan_race_demo broken` prints `WARNING: ThreadSanitizer: data race`.
- Slide 4: Docker flags -- Run the container with `--security-opt seccomp=unconfined --cap-add SYS_PTRACE`, or TSan exits with "FATAL: ThreadSanitizer: encountered an incompatible memory layout".
- Slide 5: One sanitizer per binary -- TSan cannot be combined with ASan/UBSan, which is why L11's `asan_example` and L20's `ubsan_example` are separate targets.

### Live Demo
- Run `tsan_race_demo correct`, then `broken`, and read the race report. Then change one `acquire`/`release` to `relaxed` in the correct ring and see which one flips it.

### Key Takeaway
- A data race is undefined behaviour whether or not it ever produces a visibly wrong answer. TSan finds it without waiting for bad luck.
