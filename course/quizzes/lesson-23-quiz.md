# Lesson 23 Quiz: Same Hardware, New Toolchain

## Q1: An L21 row got slower after the image moved from Ubuntu 22.04 to 26.04. What does the lesson say a whole-image comparison can conclude?

- a) That the new compiler is slower, because g++ 13 became g++ 16
- b) That glibc is the cause, because it changed the most
- c) Nothing about the compiler alone: it changed compiler, Python and libc together, and the host kernel is a fourth variable you cannot hold
- d) That the row regressed, if the new median is higher than the old median

**Answer: c)** The whole-image comparison differs in compiler, Python and libc, and both images run on the host kernel, which cannot be varied here. The lesson lists "the new compiler is slower, from a whole-image comparison" under what you cannot conclude.

## Q2: Why does the harness pin every run with `--cpuset-cpus` and `--cpu` on an i7-12700H?

- a) Pinning makes the benchmark faster
- b) Pinning lets the harness skip the warm-up run
- c) Pinning removes the need to record the kernel
- d) On a hybrid part, an unpinned number hides which core type ran it, and the lesson puts that hidden variable at 30% to 7x

**Answer: d)** P-cores are `0-11` and E-cores `12-19`. Part 4 of the lesson says an unpinned number on a hybrid part has a hidden variable worth 30% to 7x, so every run is pinned to one core and the core type is stated.

## Q3: In the socketpair row, old vs new g++-16 reads "slower" by 3-5%, but the old configuration measured again at the end is also "slower" than the first old run. What is the honest verdict?

- a) A real regression, because the new median is higher in both runs
- b) Not distinguishable from drift with 7 repeats, because old does not agree with itself
- c) A real improvement, because old-again is slower than old
- d) A libc regression, because the probe overlaps in every column

**Answer: b)** The lesson measures the old configuration twice for this reason: if it disagrees with itself, you are measuring drift. The probe, which runs the same loops, overlaps in every column, and an earlier run gave a different picture. The lesson's next step is more repeats or interleaving per repeat.

## Q4: The same g++-13 binary runs in the old image and then in the new image, and the 64 B `malloc`+`free` row drops from 5.8 to 4.1 ns. Which variable does this isolate?

- a) The compiler, because g++-13 produced the code
- b) The libc and runtime, because the machine code is identical and only the runtime underneath changed
- c) The kernel, because the image changed
- d) The Python interpreter, because the module was rebuilt

**Answer: b)** A dynamically linked binary built by g++-13 runs unchanged in the new image, so the machine code is the same and only the runtime differs. g++-16 on the new image is also 4.1 ns, so the compiler does not move it. The kernel is the same host kernel for both images.

## Q5: In the L6 sequential-access lane, which comparison lets the lesson call the slowdown the compiler, isolated?

- a) g++-15 against g++-16 in the same image, with the same libc, the same Python and the same P-core
- b) The old image against the new image, with 7 repeats each
- c) The P-core against the E-core with the same compiler
- d) A module built on the E-core against one built on the P-core

**Answer: a)** Only the compiler differs between g++-15 and g++-16 in the new image, and the result was 0.22 against 1.59 ns on the P-core. On the E-core the g++-13 and g++-16 rows agree. The disassembly then shows g++-16 emitting one read-modify-write on a `volatile` where g++-13 and g++-15 emit load, add and store.

## Q6: Two timing ranges overlap, but the new median is higher than the old median. By the rule this lesson uses, what is the verdict?

- a) Slower, because medians decide
- b) Faster, because the minimum of the new range is lower
- c) Not distinguishable, because overlapping or touching ranges mean no verdict whatever the medians say
- d) Inconclusive until the repeat count is doubled to 14

**Answer: c)** Part 4 says to compare ranges, and that overlap or touch means not distinguishable, whatever the medians say. The mutex row is an example: the medians hold at 2.3-2.4 old against 2.6 new, but the old-again range touches the new g++-16 range.

## Q7: Why does `ab.sh` build on the same P-core it measures on?

- a) `-march=native` reads the core the compiler runs on, so on a hybrid part where you built decides what you built
- b) E-cores cannot run a compiler
- c) Building on a P-core makes the binary run on E-cores too
- d) Docker only allows builds on cpu 6

**Answer: a)** The lesson shows `g++-16 -march=native -E -v` passing `--param l1-cache-size=48` on cpu 6 and `32` on an E-core. The E-core L6 rows run a module built on the P-core, which the lesson lists under what was not measured.
