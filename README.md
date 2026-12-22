# edge-ai-performance-aware-course

**Performance-aware Edge AI for AI/CV Developers**

[![Version](https://img.shields.io/badge/version-0.4.1-blue.svg)](VERSION)

A hands-on course for AI and computer vision developers whose pipelines have to
run in real time on edge hardware. Work out how fast the hardware could go,
measure where the time really goes, then fix what matters: move Python hot paths
to C++ or CUDA, and choose which Jetson engine runs each stage.

You start from Python, with no C++ experience needed. The Jetson placement
results were measured on an Orin AGX and an Orin NX, and the scripts are included.

Real-world examples of Python code with measurable performance bottlenecks.
Batteries included.

## Lesson Overview

| Lesson | Topic | Key Concepts |
|--------|-------|--------------|
| [L1](ai-cpp-l1/) | SIMD & Environment Setup | `std::execution::unseq`, [pybind11](https://github.com/pybind/pybind11), C++ vs Python perf |
| [L2](ai-cpp-l2/) | Image Processing & Cache Awareness | Cache hierarchy, parallel STL, [OpenCV](https://opencv.org/) C++, stride vs width, ASan |
| [L3](ai-cpp-l3/) | Shared Memory & IPC | [nanobind](https://github.com/wjakob/nanobind) intro, POSIX shm, lock-free patterns |
| [L4](ai-cpp-l4/) | Nanobind Framework | Zero-copy ndarray, C++ BoundingBox, buffer pools |
| [L5](ai-cpp-l5/) | Python Optimization | `__slots__`, numpy views, pre-allocated buffers, thread pools |
| [L6](ai-cpp-l6/) | Hardware-Level Measurement | `perf_counter_ns`, cache benchmarks, GPU timing |
| [L7](ai-cpp-l7/) | GPU Programming — Desktop/Server | Fused CUDA kernels, pinned memory, CUDA IPC, PCIe optimization |
| [L7J](ai-cpp-l7j/) | GPU Programming — Jetson/Edge | Unified memory, power modes, DLA offload, edge deployment |
| [L8](ai-cpp-l8/) | Compile-Time Concepts | C++20 concepts, constexpr LUTs, variant state machines |
| [L9](ai-cpp-l9/) | Going to Production | [scikit-build-core](https://github.com/scikit-build/scikit-build-core) packaging, type stubs, Docker distribution |
| [L10](ai-cpp-l10/) | Profiling-Driven Optimization | The full workflow: profile → identify → optimize → measure |
| [L11](ai-cpp-l11/) | Memory Safety Without Sacrifice | `std::span`, `std::optional`, [ASAN](https://clang.llvm.org/docs/AddressSanitizer.html)/[UBSAN](https://clang.llvm.org/docs/UndefinedBehaviorSanitizer.html), smart pointers |
| [L12](ai-cpp-l12/) | Compiler Flags & clang-tidy | `-O2`/`-O3`/`-march`/`-ffast-math`, codegen diffs, [clang-tidy](https://clang.llvm.org/extra/clang-tidy/) in CMake, `.clang-tidy` as the policy |
| [L13](ai-cpp-l13/) | Ownership of a C Handle | RAII, move-only types, `= delete` copy, `release()`, the borrowed-pointer double-free |
| [L14](ai-cpp-l14/) | Mocking a Vendor C API | Layout-exact mocks, `static_assert(offsetof(...))`, skip-vs-stub, one impl/two headers |
| [L15](ai-cpp-l15/) | Threading and Atomics | `std::atomic`, memory_order, SPSC ring, `nb::gil_scoped_release`, TSan |
| [L16](ai-cpp-l16/) | Zero-Copy IPC Across Processes | `SCM_RIGHTS` fd passing, shared pages, copy-vs-zero-copy benchmark |
| [L17](ai-cpp-l17/) | Falsifier-First | Kill criteria, cheapest disconfirming experiment first, verdict docs |
| [L18](ai-cpp-l18/) | Golden Oracles and Sanitizers | Independent oracles, mask-disagreement rate, `dlopen`/`LD_PRELOAD`, libFuzzer |
| [L19](ai-cpp-l19/) | Linking Changes Semantics | Static vs shared, ODR, `nm`/`ldd`, `RTLD_LOCAL`, `_GLIBCXX_USE_CXX11_ABI` |
| [L20](ai-cpp-l20/) | Numerical Robustness in Stateful Pipelines | NaN poisoning, coast-don't-update, log-sum-exp, `assert` under `NDEBUG`, UBSan |
| [L21](ai-cpp-l21/) | Speed-of-Light Budgeting | Machine model, `method:` lines, the tax table, FFI crossing cost; then compute/memory/tax floors, budgets as a fraction of SOL, the measured/SOL ratio |
| [L22](ai-cpp-l22/) | CPU Affinity, Hybrid Cores and Real-Time Scheduling | `sched_setaffinity`, pinning a `std::thread`, P-core vs E-core, `SCHED_FIFO`, `mlockall`; `isolcpus`, `nohz_full`, `PREEMPT_RT` explained |
| [L23](ai-cpp-l23/) | Same Hardware, New Toolchain | Pin, repeat, change one variable, bisect; a regression vs a changed measurement; what the kernel leaves unattributed |
| [L24](ai-cpp-l24/) | Stage-by-Engine Placement on the Orin AGX | FP16 TensorRT engines on GPU and DLA, VPI resize and convert on CPU/GPU/VIC, stage-alone timing, median and range over repeats |
| [L25](ai-cpp-l25/) | Jetson Deployment Checklist | JetPack pins, compiler caps, base image, slim runtime, benchmark protocol; a static check script |
| [**Capstone**](capstone/) | **Build a Fast Tracker** | **Reimplement my_pipeline bottlenecks, package as pip library** |

## Course Progression — the core path

The dependency spine, not the whole course. L12–L25 are self-contained and hang
off it wherever the table above says they do; take them in any order once you
have L4 and L6.

```
L1 SIMD ──> L2 Cache ──> L3 Shared Memory ──> L4 Nanobind
                                                    │
L8 Concepts <── L7 GPU (Desktop) <── L6 Measurement <── L5 Python Opt
    │           L7J GPU (Jetson)
L9 Packaging ──> L10 Profiling Workflow ──> L11 Memory Safety
                                                    │
                                              Capstone Project
```

## Quick Start

Everything runs inside Docker -- no environment pollution.

```bash
# Clone. L3's seven components are submodules -- without --recurse-submodules
# those directories come out empty and L3 builds nothing.
git clone --recurse-submodules https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course
cd edge-ai-performance-aware-course

# Build the development image
docker build -t edge-ai-performance-aware-course -f Dockerfile .

# Run the container
docker run -it -v $(pwd):/workspace edge-ai-performance-aware-course

# For GPU lessons (L7): build and run the GPU image
docker build -t edge-ai-performance-aware-course:gpu -f Dockerfile.gpu .
docker run -it --gpus all -v $(pwd):/workspace edge-ai-performance-aware-course:gpu

# For Jetson (L7J): build on Jetson hardware
docker build -t edge-ai-performance-aware-course:jetson -f course/jetson/Dockerfile.jetson .
docker run -it --runtime nvidia -v $(pwd):/workspace edge-ai-performance-aware-course:jetson

# Inside the container: build all lessons
cd /workspace
colcon build
source install/setup.bash
```

## Testing

All tests run inside the Docker container:

```bash
# Inside the container:

# Run every lesson directory's suite (all 24)
./tests/run_all_tests.sh

# Run Python-only tests (no build required)
pytest ai-cpp-l5/ -v

# Run tests for a specific lesson (after building)
pytest ai-cpp-l4/ -v
pytest ai-cpp-l8/ -v
```

## Course Resources

| Document | Purpose |
|----------|---------|
| [SYLLABUS.md](SYLLABUS.md) | Learning paths, time estimates, prerequisites |
| [CHEATSHEET.md](CHEATSHEET.md) | Single-page reference for all key patterns |
| [TROUBLESHOOTING.md](TROUBLESHOOTING.md) | Common mistakes and their fixes |
| [assessment/](assessment/) | Pre/post course quiz to measure growth |

## License

See [LICENSE](LICENSE) for details.
