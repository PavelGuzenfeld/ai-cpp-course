# Lesson 15 Quiz: Threading and Atomics

## Q1: What defines a data race?

- a) Two threads whose outcome depends on timing, even if both use locks correctly
- b) Two threads running the same function at the same time
- c) Two threads accessing the same memory, at least one writing, with no ordering between them -- undefined behaviour
- d) Any program that uses more than one thread without `std::atomic`

**Answer: c)** The lesson defines a data race as unordered access to the same memory with at least one write, and calls it undefined behaviour. Option a) is a race condition, which can happen with no data race at all.

## Q2: In `SpscRing::push`, what is the correct publish sequence?

- a) Store the new head with release, then write the slot
- b) Write the slot, then store the new head with a release store
- c) Write the slot and the head in either order, as long as both are atomic
- d) Write the slot, then load the tail with acquire

**Answer: b)** The producer writes `buffer_[head]` first and publishes the index second. A consumer that observes the new head with an acquire load is then guaranteed to see the slot write. Reversing the order is exactly what `BrokenSpscRing` does.

## Q3: Why does `BrokenSpscRing::push` contain a 20 microsecond `sleep_for` between its two statements?

- a) To make the ring behave like a realistic slow producer
- b) To give the consumer time to drain the ring so it never fills
- c) To satisfy the release memory order
- d) To widen the race window so the bug reproduces on every run instead of depending on timing luck

**Answer: d)** The README says the delay is not realistic. It exists so the stale-slot read happens deterministically in the tests.

## Q4: Why is `volatile` not a substitute for `std::atomic` in shared state?

- a) `volatile` only orders accesses relative to other volatile accesses and gives no inter-thread visibility, ordering, or multi-byte atomicity
- b) `volatile` is slower than `std::atomic` on every platform
- c) `volatile` variables cannot be read by more than one thread
- d) `volatile` forces `memory_order_seq_cst` but not atomicity

**Answer: a)** `std::atomic<T>` is the only standard tool that gives both atomicity and a specified memory-ordering relationship with other threads. `volatile` gives neither.

## Q5: Why does `SpscRing` work without a mutex, and what breaks it?

- a) It uses `seq_cst` everywhere, which makes any number of threads safe
- b) The producer and consumer touch different indices (`head_` and `tail_`), but a second producer breaks that, because `head_.load(relaxed)` then `head_.store()` is not a read-modify-write
- c) The ring is read-only after construction, so no synchronization is needed
- d) The GIL serializes all access to the ring

**Answer: b)** One producer and one consumer never contend for the same operation. With more than one producer or consumer a lock, or a proper MPMC structure, is the honest answer.

## Q6: On CPython 3.14.4 with the GIL, a Python thread counts while `busy_wait_ms` runs for 200 ms. How does the count compare with the GIL held versus released?

- a) About the same, 0.98-1.01 times
- b) About 2x more when released
- c) 31-47x more when released
- d) 5x fewer when released

**Answer: c)** The README's table records 158k-242k counts held and 7.1M-7.4M released, a ratio of 31-47. The 0.98-1.01 ratio in option a) is the free-threaded 3.14.11t build, where there is no GIL to release.

## Q7: On a free-threaded build (3.14.11t, GIL off), why does the test assert a held/released ratio between 0.5 and 2 instead of the 5x check?

- a) `nb::gil_scoped_release` is broken on free-threaded builds
- b) The background thread is paused while C++ code runs
- c) The module forces the GIL back on at import
- d) There is no GIL to release, so held and released runs make about the same progress

**Answer: d)** The measured ratio is 0.98-1.01. The release is still kept in the code because the same module has to behave on a GIL build. The `FREE_THREADED` flag on `nanobind_add_module` is what stops the GIL from being turned back on at import.
