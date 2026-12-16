# Lesson 17 Quiz: Falsifier-First

## Q1: Why is "std::sort is always faster than a hand-rolled insertion sort" a usable claim for a falsifier, while "std::sort is better" is not?

- a) "Always faster" is shorter and easier to type into a benchmark
- b) "Better" cannot be measured on a CPU, only on a GPU
- c) "Always faster" names a condition that one counterexample would prove wrong; "better" cannot be proven wrong by any measurement
- d) "Always faster" is already known to be true, so the experiment is cheap

**Answer: c)** The lesson says a falsifiable claim names a condition that would prove it wrong. "X is better" is not one; "X is always faster than Y" is, because a single size where Y wins breaks it.

## Q2: The crossover landed at n=128 on one measured run. Why does the verdict name a threshold instead of stating 128 as a universal answer?

- a) The exact crossover is hardware-dependent, so the defensible claim is a threshold rather than a universal answer
- b) The harness only ever measures n=128
- c) The median is meaningless below n=128
- d) Insertion sort always wins below 128 on every machine

**Answer: a)** The README states the exact crossover is hardware-dependent, and that this is why the verdict names a threshold instead of a universal answer. 128 is the result of one measured run.

## Q3: libstdc++'s introsort falls back to insertion sort at 16 elements, yet the measured crossover for calling `std::sort` was well above that. What explains the gap?

- a) The 16-element threshold only applies to `std::stable_sort`
- b) Insertion sort gets slower as the array grows past 16
- c) The timer cannot resolve differences below 128 elements
- d) Calling `std::sort` still pays for partition setup and recursion machinery that a bare insertion sort loop does not, so the wrapped call's crossover sits higher than the library's internal one

**Answer: d)** The README explains that the wrapped call pays for partition setup and recursion, while the library's own fallback happens mid-partition after that cost is already paid. Both numbers point the same way: insertion sort wins in the small-n regime.

## Q4: In the ordering the lesson teaches, when must the kill criterion be written?

- a) After the measurement, once you know what the data looks like
- b) Before measuring, because written afterward it is just a rationalization
- c) Only when the result is surprising
- d) At the same time as the verdict, in the Decision section

**Answer: b)** Step 2 is "write the kill criterion before measuring", and `verdict_template.md` warns that a kill criterion written after the measurement is just a rationalization.

## Q5: What does the lesson say about a verdict with no re-entry trigger?

- a) It is invalid and the experiment must be rerun
- b) It is acceptable if the measurement used the median
- c) It is folklore, not a decision, because nobody can later tell whether the decision is still valid
- d) It is only a problem for CONFIRMED verdicts

**Answer: c)** Step 5 and the "What You Learned" list both say a verdict needs a re-entry trigger, or it is folklore: a new library version, different hardware, or a different input distribution are the kinds of change that would make it worth re-checking.

## Q6: What did the worked verdict on an Orin NX conclude about "unified memory always removes the copy, so it will be faster than an explicit copy path"?

- a) The claim is true at every size tested
- b) The claim is false above about 1M elements and holds below it
- c) The claim was REFUTED at every size tested
- d) The claim is false below about 1M elements and holds above it

**Answer: d)** Exercise 3 and `verdict_unified_memory.md` report FALSIFIED below about 1M elements, with the claim holding above it. The narrower claim is the deliverable.
