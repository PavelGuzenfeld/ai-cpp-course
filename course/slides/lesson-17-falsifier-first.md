# Lesson 17: Falsifier-First -- A Measured "Don't Build It" Is a Result

## Video 17.1: The Cheapest Experiment First (~8 min)

### Slides
- Slide 1: The step before profiling -- L10 teaches "profile before you optimise". This lesson comes earlier: run a cheap experiment before you commit to building the thing at all.
- Slide 2: A falsified claim is a completed result -- "The claim was wrong" backed by a number is a deliverable, not a failure. The highest-leverage habit is ordering the cheapest disconfirming experiment before the design doc, the multi-day build, and the accelerator port.
- Slide 3: The claim under test -- "std::sort is always faster than a hand-rolled insertion sort." It sounds obviously true: `O(n log n)` against `O(n^2)`. Stated as "always", it is the kind of plausible claim that is false.
- Slide 4: Falsifiable versus vague -- "std::sort is better" cannot be wrong. "std::sort is always faster" can, so it can be tested.

### Key Takeaway
- State the claim so that one measurement can break it, then run the cheapest experiment that could.

## Video 17.2: The Falsifier in Action (~10 min)

### Slides
- Slide 1: The harness -- `falsifier_native.cpp` times both algorithms; `falsifier.py` sweeps n from 4 to 8192, takes the median of each timing, and finds where the claim breaks.
- Slide 2: The verdict table -- one row per n with the median `std::sort` time, the median insertion sort time, and the winner. The decision line reads FALSIFIED below a threshold, CONFIRMED, or REFUTED.
- Slide 3: Hardware-dependent crossover -- The exact threshold varies by machine, which is why the verdict names a threshold instead of a universal answer. On one measured run it landed at n=128.
- Slide 4: Why it sits above libstdc++'s own cutoff -- libstdc++'s introsort falls back to insertion sort at 16 elements mid-partition. Calling `std::sort` still pays for partition setup and recursion machinery, so the crossover for the wrapped call sits higher than the library's internal one.
- Slide 5: The authors ran this falsifier too -- Both numbers point the same way: insertion sort wins in the small-n regime, which is why libstdc++ has that fallback at all.

### Key Takeaway
- Even a textbook "obviously better" algorithm has a regime where it loses; the defensible claim is "faster above roughly n=N".

## Video 17.3: Ordering the Falsifier and Writing the Verdict (~10 min)

### Slides
- Slide 1: Step 1 -- State the claim as something that can be wrong.
- Slide 2: Step 2 -- Write the kill criterion before measuring. Written after the measurement, it is a rationalization.
- Slide 3: Step 3 -- Run the cheapest version first: a sweep over array sizes, not a multi-day integration.
- Slide 4: Step 4 -- Ship the verdict either way. "We are not rewriting the small-buffer path" is a deliverable, not an absence of one.
- Slide 5: Step 5 -- Record a re-entry trigger. A verdict with no stated condition for revisiting it is folklore, not a decision.
- Slide 6: The `verdict_template.md` shape -- Claim, Kill Criterion, Measurement, Decision, Re-entry Trigger. Decision is one of CONFIRMED, FALSIFIED, or REFUTED.
- Slide 7: Worked example on hardware -- "Unified memory always removes the copy" was falsified on an Orin NX: false below about 1M elements, true above it (`verdict_unified_memory.md`, probe in `unified_memory_probe.cu`).

### Key Takeaway
- A verdict has five parts: claim, kill criterion, measurement, decision, and a re-entry trigger that says when to look again.
