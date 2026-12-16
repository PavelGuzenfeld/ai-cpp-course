# Lesson 23: Same Hardware, New Toolchain

## Video 23.1: An Upgrade Is a New Configuration (~8 min)

### Slides
- Slide 1: What moved -- The course image went from Ubuntu 22.04 to 26.04: g++ 13 to g++ 16, Python 3.10 to 3.14, glibc 2.35 to 2.43, and the host kernel moved too. Re-measured on the same laptop, some rows went the wrong way and some improved.
- Slide 2: Why the old numbers are weak -- The "before" and "after" figures are single medians, unpinned in the old run, on different kernels. None of them is a proven compiler regression yet.
- Slide 3: The method -- Record the configuration with every number. Pin and repeat, and compare ranges instead of single numbers. Change one variable at a time: compiler, flags, libc, interpreter, core. Say what you could not vary.
- Slide 4: The record -- `toolchain_ab.py config` prints image, compiler, flags, Python, libc, kernel, pinning, power state and load. The compiler is read from the artifact's `.comment` section (`readelf -p .comment <file>`), not from `PATH`.

### Key Takeaway
- An upgrade is not a free speedup and not a free slowdown. Measure it as a new configuration.

## Video 23.2: Pinning, Hybrid Cores and Load (~9 min)

### Slides
- Slide 1: The machine -- An i7-12700H is hybrid. P-cores are `0-11`, E-cores `12-19`. The harness pins with `docker run --cpuset-cpus=6` and `--cpu 6` for a P-core, and `16` for the E-core rows.
- Slide 2: Why pin -- On a hybrid part an unpinned number has a hidden variable: which core type ran it. The lesson puts it at 30% to 7x across the L6 rows.
- Slide 3: Load is part of the record -- `run` refuses a run when the 1-minute load average is above `--max-load` (1.0), and refuses an unpinned one. It records the load before and after.
- Slide 4: `-march=native` is a measurement too -- `g++-16 -march=native -E -v` passes `--param l1-cache-size=48` on cpu 6 and `32` on an E-core. Where you built decides what you built, so `ab.sh` builds on the P-core it measures on.

### Key Takeaway
- Pin to one core, say which type, gate on load, and build on the core you measure on.

## Video 23.3: The One-Variable Matrix (~10 min)

### Slides
- Slide 1: Two images, fewer variables than you think -- `toolchain_ab.py matrix` lists every comparison the two images allow and what each one isolates.
- Slide 2: What is isolated -- Compiler (g++-15 vs g++-16 in one image), flags (`-O2` vs `-O3` vs `-march=x86-64-v3`), libc (the same g++-13 binary run in the old image, then the new), and core (P vs E).
- Slide 3: What is not -- Python moves only with the image. The kernel cannot vary: both images run on the host kernel. A nanobind module is built for one Python ABI, so it cannot cross images.
- Slide 4: The libc bridge -- A dynamically linked g++-13 binary from the old image runs unchanged in the new one. Same machine code, new runtime. That is why `tax_probe.cpp` exists.

### Key Takeaway
- Choose the comparison that changes exactly one variable, and write down the ones you cannot hold.

## Video 23.4: Reading the Verdicts (~12 min)

### Slides
- Slide 1: The rule -- Compare ranges. Overlap or touch means not distinguishable, whatever the medians say. Seven repeats after one discarded warm-up run.
- Slide 2: Measure the old configuration twice -- First and last. If old does not agree with itself, you are measuring drift. Socketpair is the example: old vs new reads "slower", but old vs old again is "slower" too.
- Slide 3: Page fault and pipe -- Pinned on one kernel, old and new overlap. The regression does not survive.
- Slide 4: 64 B `malloc` -- The same g++-13 machine code drops from 5.8 to 4.1 ns on glibc 2.43. The compiler does not move it. That is libc, isolated, and an improvement.
- Slide 5: L6 sequential access -- g++-15 and g++-16 in the same image, same libc, same Python, same core: 0.22 against 1.59 ns, and only on the P-core. The disassembly shows g++-16 folding load, add and store on a `volatile` into one read-modify-write instruction. Why the P-core is slower with it was not measured.
- Slide 6: Mutex and L12 flags -- The mutex row is not proven: the loop is identical in the g++-13 and g++-16 modules, and the probe shows no change. L12's "slower on GCC 13" does not reproduce pinned, and the GCC 14 half is unmeasured.

### Key Takeaway
- Of five ticket regressions, two vanished when pinned on one kernel, one could not be told from drift, one was the compiler, and the mutex row is not proven.

## Video 23.5: What You Cannot Conclude (~6 min)

### Slides
- Slide 1: Not from a whole-image comparison -- It changed three variables here, and the kernel is a fourth you cannot hold.
- Slide 2: Not when old disagrees with old -- A row cannot be called regressed.
- Slide 3: Not about Python alone -- Python 3.14 never moves alone in these images.
- Slide 4: Not about the original image -- This one was rebuilt with re-chosen pins, on a different day.
- Slide 5: Not beyond this machine -- Not the Jetson, another x86 part, or a different power setting.

### Key Takeaway
- Write down what you could not vary next to the number.
