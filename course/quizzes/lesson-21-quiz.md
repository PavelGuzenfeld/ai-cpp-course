# Lesson 21 Quiz: Speed-of-Light Budgeting

## Q1: How does `sol.py` combine a node's compute, memory and tax floors?

- a) It adds all three, because every cost is paid in sequence
- b) It takes the minimum of the three, because the fastest unit sets the pace
- c) It takes the max of the three and then adds dispatch and completion
- d) It averages the three and scales by the deadline

**Answer: c)** The floors overlap in time, since bytes stream while operations issue, so summing them would claim a stage cannot overlap its own memory traffic with compute. Dispatch and completion are serial with the work, so those are added on top of the max.

## Q2: On the x86 i7-12700H, `clock_gettime` through the vDSO measures 12.4 ns and the forced-syscall version 133.1 ns. What does this show?

- a) The vDSO runs the clock read in user space, so a timer in a hot loop is not a syscall while the same call forced through the kernel is
- b) The vDSO caches the previous timestamp, so its value is stale
- c) The forced syscall is slower only because the Orin NX clock is slower
- d) Both calls enter the kernel and differ only by compiler flags

**Answer: a)** The lesson uses this pair to show that the identical clock read differs by about an order of magnitude depending on whether it crosses into the kernel. `clock_gettime` in a hot loop is fine; the forced syscall is not.

## Q3: A stage measures at more than 100% of its speed of light. What should you conclude?

- a) The stage is exceptionally well optimised and the budget can be tightened
- b) The profiler overhead is inflating the measurement
- c) The compiler hoisted work out of the stage, so the number can be ignored
- d) The machine model is wrong: an overstated op count, a rate measured on the wrong unit, or work the hardware is not doing

**Answer: d)** Nothing beats its own speed of light, so the result is impossible. `verdict()` reports `IMPOSSIBLE` rather than a triumph, because celebrating it is how a broken model survives, and every other row derived from that model becomes suspect.

## Q4: Why does the lesson say a budget is a fraction of SOL and never a fraction of the deadline?

- a) The deadline is not known until the stage ships
- b) A stage at 10% of its floor still fits the frame, so a deadline-based budget hides the headroom and nobody looks at it again
- c) SOL is always larger than the deadline, so it is the safer bound
- d) Deadlines are measured on x86 and SOL on the Jetson

**Answer: b)** Budgeting against the deadline lets a badly under-performing stage pass. The lesson gives 60-80% of SOL as the usual band, lower for dispatch-dominated nodes.

## Q5: In the worked example, `publish` is tax-bound because it makes one `sendto` per detection. Which change helps it?

- a) Switch to a faster serializer
- b) Move the stage to a faster core
- c) Send one message per frame so there are far fewer crossings
- d) Raise the sustained compute rate in the machine model

**Answer: c)** The lesson states that a faster serializer buys nothing for a tax-bound node, while one message per frame buys everything. A tax-bound stage improves only by crossing less often, which is why the regime column matters more than the number.

## Q6: On the x86 laptop (i7-12700H class), what does `madvise(MADV_WILLNEED)` do for never-touched anonymous memory?

- a) It populates all pages in one call, the same as `MAP_POPULATE`
- b) It populates only the first 128 KiB
- c) It populates pages lazily in the background over the next few milliseconds
- d) Nothing: `mincore` reports 0 of 16384 pages resident, and the first touch costs the same as cold

**Answer: d)** For anonymous memory that was never faulted, `MADV_WILLNEED` is a no-op, so it must not be used to pre-fault. The 128 KiB, 32-page figure in the lesson belongs to file-backed `MADV_WILLNEED` and `readahead`, not anonymous memory.

## Q7: For 64 MiB of anonymous memory on the x86 laptop, `MAP_POPULATE` warm-up takes 8.5 ms and a touch pass takes 13.6 ms. Why is `MAP_POPULATE` cheaper?

- a) The kernel faults the range in one call instead of taking one trap per page
- b) `MAP_POPULATE` uses 2 MiB pages and a touch pass does not
- c) A touch pass writes the data to disk
- d) `MAP_POPULATE` skips zeroing the pages

**Answer: a)** The lesson attributes the gap to one kernel call versus one trap per page. A touch pass costs the same as the cold touch it replaces, so it can never beat the cold touch on total time.

## Q8: Why can the sequential cache lane in L6 (3.3-3.5 ns/access from 4 KB to 256 MB on an Orin NX) not be quoted as a memory latency?

- a) The Orin NX has no L3 cache
- b) The measurement is too noisy to use
- c) It does not step when the working set leaves L1, L2 or L3, so it is bound by the loop rather than by memory and fails its responsiveness check
- d) Sequential reads are always faster than random reads, so the number is a lower bound

**Answer: c)** A row must move when you vary the quantity it claims to measure. A flat number across 4 KB to 256 MB is measuring the loop, so quoting it as memory latency would be wrong by any amount.
