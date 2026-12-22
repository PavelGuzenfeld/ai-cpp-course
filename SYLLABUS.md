# Course Syllabus

## Who This Course Is For

AI and computer vision developers who:
- Write Python daily (numpy, OpenCV, PyTorch)
- Have to run in real time on edge hardware such as an NVIDIA Jetson
- Want to know how fast the hardware could go before tuning anything
- Have little or no C++ experience

## Learning Paths

Times are for the lessons alone. Exercises and builds come on top.

### Path A: Edge AI on Jetson (4 days, 22 hours)

From a Python pipeline to measured placement and deployment on an Orin.
L7J and the L24 measurement need a board. The rest runs in Docker.

```
Day 1: Python, bindings, measurement
  L1 SIMD (1h) → L4 Nanobind (1.5h) → L5 Python Optimization (1.5h) → L6 Measurement (1.5h)

Day 2: Find the ceiling
  L10 Profiling Workflow (1.5h) → L21 Speed-of-Light Budgeting (2h) → L7J GPU Jetson (1.5h)

Day 3: Timing you can trust
  L3 Shared Memory (1h) → L15 Threading (1.5h) → L22 CPU Affinity (1.5h) → L8 Compile-Time Concepts (1.5h)

Day 4: Place and deploy
  L12 Compiler Flags (1h) → L23 Toolchain A/B (1.5h) → L24 Engine Placement (1.5h) → L9 Packaging (1h) → L25 Deployment Checklist (1h)
```

**You'll learn**: what limits each stage, which engine it should run on, and how
to prove a change helped.

### Path B: Python-Only (4-6 hours)

No C++ build required. Focus on optimizing Python itself.

```
L5 Python Optimization (1.5h)
  └─> L10 Profiling Workflow (1.5h)
        └─> L6 Measurement (partial — Python timing only) (1h)
              └─> Capstone baseline benchmark (0.5h)
```

**You'll learn**: `__slots__`, numpy views, pre-allocated buffers, thread pools,
the complete profile-optimize-measure workflow, Amdahl's law.

### Path C: C++ Integration (2-3 days)

Move Python hot paths to C++ and CUDA.

```
Day 1: Foundations
  L1 SIMD (1h) → L2 Cache (1.5h) → L5 Python Optimization (1.5h)

Day 2: C++ Bindings + Measurement
  L4 Nanobind (1.5h) → L6 Measurement (1.5h) → L3 Shared Memory (1h)

Day 3: Advanced + Production
  L7 GPU Desktop (1.5h) or L7J GPU Jetson (1.5h) → L8 Compile-Time Concepts (1.5h) → L9 Packaging (1h)
  Optional: L12 Compiler Flags & clang-tidy (1h)
```

### Path D: Complete Course (8 days, about 38 hours)

Every lesson and the capstone, in an order that respects the prerequisites.

```
Day 1: L1, L4, L5, L2
Day 2: L6, L3, L8, L9
Day 3: L10, L7, L7J (skip L7J without a Jetson)
Day 4: L11, L12, L13, L14, L17
Day 5: L15, L16, L18
Day 6: L19, L20, L21, L22
Day 7: L23, L24, L25
Day 8: Capstone project
```

### Path E: "I Have a Specific Problem"

| Problem | Go to |
|---------|-------|
| "My Python loop is slow" | [L1](ai-cpp-l1/) (SIMD), [L5](ai-cpp-l5/) (Python opt) |
| "Too many allocations per frame" | [L5](ai-cpp-l5/) (pre-alloc), [L4](ai-cpp-l4/) (C++ buffer pool) |
| "GPU inference is slow (desktop)" | [L7](ai-cpp-l7/) (fused kernels, pinned memory, CUDA IPC) |
| "GPU inference is slow (Jetson)" | [L7J](ai-cpp-l7j/) (unified memory, power modes, DLA) |
| "How do I measure what's slow?" | [L6](ai-cpp-l6/) (measurement), [L10](ai-cpp-l10/) (workflow) |
| "Is this stage worth optimising further?" | [L21](ai-cpp-l21/) (machine model, speed-of-light ceiling) |
| "Which core did my benchmark run on?" / "My periodic thread wakes up late" | [L22](ai-cpp-l22/) (affinity, hybrid cores, SCHED_FIFO) |
| "I upgraded the compiler and a number got worse" | [L23](ai-cpp-l23/) (one variable at a time, ranges, bisect) |
| "Which engine should each pipeline stage run on?" | [L24](ai-cpp-l24/) (stage-alone timings on GPU, DLA, VIC, CPU) |
| "My Jetson container will not build or run" | [L25](ai-cpp-l25/) (JetPack pin, base image, slim runtime check) |
| "How do I ship this to production?" | [L9](ai-cpp-l9/) (packaging) |
| "I keep getting segfaults in C++" | [L11](ai-cpp-l11/) (memory safety) |
| "My state machine is string-based" | [L8](ai-cpp-l8/) (variant + visit) |
| "I need inter-process communication" | [L3](ai-cpp-l3/) (shared memory) |
| "How do I enforce perf patterns in CI?" | [L12](ai-cpp-l12/) (flags, clang-tidy, GitHub Actions) |
| "Which compiler flags actually matter?" | [L12](ai-cpp-l12/) (-O, -march, -ffast-math) |
| "How do I make std:: names from __builtin_*?" | [L8](ai-cpp-l8/) §Builtin Wrappers |

## Lesson Details

| # | Lesson | Time | Prerequisites | Build Required |
|---|--------|------|---------------|----------------|
| [L1](ai-cpp-l1/) | SIMD & Environment | 1h | None | Docker + colcon |
| [L2](ai-cpp-l2/) | Image Processing & Cache | 1.5h | L1 | Docker + colcon (ASan overrun lane optional) |
| [L3](ai-cpp-l3/) | Shared Memory & IPC | 1h | L1, L4 | Docker + colcon |
| [L4](ai-cpp-l4/) | Nanobind Framework | 1.5h | L1 | Docker + colcon |
| [L5](ai-cpp-l5/) | Python Optimization | 1.5h | None | **None** (pure Python) |
| [L6](ai-cpp-l6/) | Hardware Measurement | 1.5h | L4 (for C++ timer) | Docker + colcon |
| [L7](ai-cpp-l7/) | GPU — Desktop/Server | 1.5h | L4, L6 | Docker + colcon + CUDA (optional) |
| [L7J](ai-cpp-l7j/) | GPU — Jetson/Edge | 1.5h | L4, L6 | Jetson + JetPack 6.x |
| [L8](ai-cpp-l8/) | Compile-Time Concepts | 1.5h | L4 | Docker + colcon |
| [L9](ai-cpp-l9/) | Production Packaging | 1h | L4 | Docker |
| [L10](ai-cpp-l10/) | Profiling Workflow | 1.5h | L5, L6 | **None** (pure Python) |
| [L11](ai-cpp-l11/) | Memory Safety | 1h | L4 | Docker + colcon |
| [L12](ai-cpp-l12/) | Compiler Flags & clang-tidy | 1h | L6, L8 | Docker (g++ + clang-tidy) |
| [L13](ai-cpp-l13/) | Ownership of a C Handle | 1h | L4 | Docker + colcon |
| [L14](ai-cpp-l14/) | Mocking a Vendor C API | 1h | L4 | Docker + colcon |
| [L15](ai-cpp-l15/) | Threading and Atomics | 1.5h | L3, L4 | Docker + colcon (TSan lane optional) |
| [L16](ai-cpp-l16/) | Zero-Copy IPC Across Processes | 1.5h | L3, L15 | Docker + colcon |
| [L17](ai-cpp-l17/) | Falsifier-First | 1h | None | **None** (falsifier_native optional) |
| [L18](ai-cpp-l18/) | Golden Oracles and Sanitizers | 1.5h | L4, L11 | Docker + colcon (ASan/UBSan/TSan lanes optional, TSan needs `--security-opt seccomp=unconfined`) |
| [L19](ai-cpp-l19/) | Linking Changes Semantics | 1h | L4, L9 | Docker + colcon (static build's test fails on purpose, see README) |
| [L20](ai-cpp-l20/) | Numerical Robustness | 1h | L4 | Docker + colcon (UBSan lane optional) |
| [L21](ai-cpp-l21/) | Speed-of-Light Budgeting | 2h | L6, L10 | Docker + colcon (L7J recommended for the Jetson lane) |
| [L22](ai-cpp-l22/) | CPU Affinity, Hybrid Cores and Real-Time Scheduling | 1.5h | L6, L15 | Docker + colcon (`--cap-add=SYS_NICE --ulimit memlock=-1` for the RT half) |
| [L23](ai-cpp-l23/) | Same Hardware, New Toolchain | 1.5h | L6, L12, L22 | Docker, both course images (`edge-ai-performance-aware-course:u2204` from `course/legacy/`) |
| [L24](ai-cpp-l24/) | Stage-by-Engine Placement on the Orin AGX | 1.5h | L7J, L23 | Jetson Orin AGX or Orin NX for the measurement; the table parser runs in Docker |
| [L25](ai-cpp-l25/) | Jetson Deployment Checklist | 1h | L9, L23 | Docker; the check script needs no board |
| [Cap](capstone/) | Capstone Project | 3-4h | All | Docker + `pip install .` (not colcon — a standalone pip package) |

## Assessment

Use `assessment/pre_assessment.py` before starting and `assessment/post_assessment.py`
after completing the course to measure your growth.

## Getting Started

```bash
docker build -t edge-ai-performance-aware-course -f Dockerfile .
docker run -it -v $(pwd):/workspace edge-ai-performance-aware-course
cd /workspace
colcon build
source install/setup.bash
```

Then follow your chosen learning path above.
