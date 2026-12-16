# Lesson 21: Speed-of-Light Budgeting

## Video 21.1: The Machine Model (~8 min)

### Slides
- Slide 1: The question -- How fast could this stage possibly go on this machine, and how far away are we? A profiler says where the time went, not whether it had to go there.
- Slide 2: Why the datasheet is the wrong number -- A datasheet describes one consumer, no operating system, no neighbours. Your stage has all three. L7: a neighbour in the legacy default stream costs the victim 85-89x in p99. L7J: a 1080p resize is 41% faster on the GPU in isolation and only 5% faster than the VIC with six neighbours loading the GPU.
- Slide 3: The artifact -- `machine_model.md`, filled in once per platform configuration. A power-mode change or a BSP upgrade invalidates it. Commit it next to the code it describes.
- Slide 4: Two rules -- Every row carries a `method:` line (median or mean, what size, what load). Every row passes a responsiveness check: vary the quantity the row claims to measure and confirm the number moves.
- Slide 5: A row that fails -- L6's sequential cache lane reads a flat 3.3-3.5 ns/access from 4 KB to 256 MB on an Orin NX. It is bound by the loop, not by memory, so it must not be quoted as a memory latency.

### Key Takeaway
- A machine model is measured, not looked up, and a number that does not respond to its own variable is measuring something else.

## Video 21.2: The Tax of Crossing Boundaries (~12 min)

### Slides
- Slide 1: What a tax is -- The fixed cost of crossing a boundary: a syscall, an allocation, a lock, a wake, an FFI call. It does not scale with the work on either side, so it vanishes from per-byte reasoning and then dominates the profile.
- Slide 2: The table -- `measure_tax.py`, median of 5 runs, x86 on the P-cores of an i7-12700H against an Orin NX 16GB Super. Syscall floor (`getpid`) 107.6 ns vs 305.3 ns. `malloc`+`free` of 64 B 4.1 ns vs 21.5 ns. Uncontended mutex 2.6 ns vs 10.9 ns.
- Slide 3: The vDSO -- `clock_gettime` through the vDSO is 12.4 ns on x86; forced through a syscall it is 133.1 ns. A timer in a hot loop is fine; the same call through the kernel is not.
- Slide 4: Big allocations are page faults -- 64 B is on a free list. A megabyte touched once per page is 630.8 ns on x86, per frame if you allocate per frame.
- Slide 5: Jetson is worse -- Taxes are 2-5x higher on the Orin NX than on the laptop, by more than the clock ratio. A crossing-heavy design does not port.
- Slide 6: The FFI crossing -- Batching 200000 items through one call removes 98% of the per-item cost on both x86 and the Orin. A tracker that calls native code once per box and one that calls once per frame are different machines.

### Key Takeaway
- Cross boundaries less often; optimising the work between crossings does not recover the tax.

## Video 21.3: Measuring a Crossing Honestly, and Pre-Faulting (~10 min)

### Slides
- Slide 1: Three deliberate choices in `measure_tax.py` -- Same total work both ways (`noop_batch(n)` loops inside C++). The empty Python loop is reported alongside. Median of repeats, not a single run or a mean.
- Slide 2: A broken probe -- If per-call and per-batch numbers do not diverge, the compiler hoisted something or the body dominates. `work_per_call` gives the call a body large enough that the crossing stops mattering.
- Slide 3: Pre-faulting -- Warm memory, not caches. Pay the first-touch fault before the hot path instead of inside it. Measured on an i7-12700H class laptop, one P-core thread, 4 KiB pages.
- Slide 4: Anonymous 64 MiB -- Cold touch is 13.461-15.025 ms in the hot path. `MAP_POPULATE` warm-up is 8.453-8.590 ms; a touch pass costs 13.607-14.174 ms, the same as the cold touch it replaces.
- Slide 5: `MADV_WILLNEED` does not pre-fault anonymous memory -- `mincore` reports 0 of 16384 pages resident after it, and the touch costs the same as cold.
- Slide 6: Do not warm more than the hot path uses -- A 64 MiB `MAP_POPULATE` serving a 4 MiB hot path pays 8.5 ms to save about 0.8 ms.

### Key Takeaway
- Pre-faulting moves the cost, it does not remove it; it pays only when the warm-up has time the hot path does not.

## Video 21.4: From Machine Model to Budget (~12 min)

### Slides
- Slide 1: Three floors -- `compute_floor = ops / measured_sustained_rate`, `memory_floor = bytes / bandwidth_under_contention`, `tax_floor = crossings * measured_cost_per_crossing`.
- Slide 2: SOL is the max, not the sum -- `node_sol = max(three) + dispatch + completion`. The floors overlap in time; dispatch and completion are serial with the work, so they add.
- Slide 3: Compulsory work -- `ops` and `bytes` are counted off the algorithm, not the code. A re-read your implementation happens to do is a design cost and gets its own node.
- Slide 4: Name the regime -- Compute, memory and tax demand different fixes. A tax-bound stage gets faster only by crossing less often. `sol.py` returns the regime and `verdict()` gives a different instruction for each.
- Slide 5: Budget a fraction of SOL, never of the deadline -- 60-80% of SOL is the usual band. Budgeting against the deadline hides headroom.
- Slide 6: Decide by ratio -- At 70% or more, only the graph can improve it. At 30% or less, there is real headroom; check overhead-bound causes first. Above 100% is impossible: the machine model is wrong, and `verdict()` reports `IMPOSSIBLE`.
- Slide 7: The worked example -- `budget_tracker.py` budgets preprocess, inference, postprocess and publish. `publish` is tax-bound (one `sendto` per detection): one message per frame buys everything. `inference` ships over 100% of SOL on purpose, as Exercise 5.

### Key Takeaway
- Measuring faster than the speed of light is never good news; it means the machine model is wrong.
