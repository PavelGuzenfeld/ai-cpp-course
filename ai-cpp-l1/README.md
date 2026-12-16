# Lesson 1: SIMD Vector Operations — Your First C++ Speedup

## Goal

Take a simple operation — summing two vectors element-wise — and see how much
faster C++ with SIMD is compared to pure Python. By the end you will have built
a C++ shared library callable from Python and measured the performance gap.

## Prerequisites

- Python experience (numpy, lists, timeit)
- Docker installed (see the repo README)
- No C++ experience required — this lesson introduces the basics

## Background: Why Python Is Slow for Loops

Python's `for` loop processes one element at a time. Each iteration involves:
1. Fetch the next item from the iterator (Python object)
2. Unbox the int from a Python object (28 bytes → 8 bytes)
3. Perform the addition
4. Box the result back into a Python object
5. Append to the result list (may trigger reallocation)

For 1 million elements, that is 5 million Python interpreter operations.

**SIMD** (Single Instruction, Multiple Data) processes 4, 8, or 16 elements in a
single CPU instruction. A 256-bit AVX register holds eight 32-bit integers. One
`vpaddd` instruction adds all eight pairs simultaneously.

## The C++ Code: `portable_simd_sum_vectors.cpp`

```cpp
#include <algorithm>
#include <execution>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
using IntArray = py::array_t<int, py::array::c_style | py::array::forcecast>;

auto portable_simd_sum_vectors(const IntArray& a, const IntArray& b) -> IntArray
{
    if (a.size() != b.size())
        throw std::runtime_error("Vectors must be the same size");

    IntArray result(a.size());

    std::transform(std::execution::unseq,
                   a.data(), a.data() + a.size(),
                   b.data(),
                   result.mutable_data(),
                   [](int x, int y) { return x + y; });

    return result;
}

PYBIND11_MODULE(portable_simd_sum_vectors, m) {
    m.def("portable_simd_sum_vectors",
          &portable_simd_sum_vectors,
          "SIMD sum of two int32 arrays");
}
```

### Key Concepts

| Concept | What It Does |
|---------|-------------|
| `py::array_t<int>` | A view of a NumPy buffer: C++ reads and writes the array's memory directly, no copy |
| `std::transform` | Applies a function to each element pair — like `map(f, a, b)` |
| `std::execution::unseq` | Tells the compiler it can use SIMD instructions |
| `PYBIND11_MODULE` | Creates a Python-importable `.so` from C++ ([pybind11](https://github.com/pybind/pybind11)) |
| `[](int x, int y) { return x + y; }` | Lambda — an inline anonymous function |

### `std::execution::unseq` — Portable SIMD

This execution policy is the key to SIMD without writing assembly:
- The compiler auto-vectorizes the loop using whatever SIMD the CPU supports
- On x86: SSE, AVX2, or AVX-512 depending on `-march=native`
- On ARM: NEON
- Requires linking with [TBB](https://github.com/oneapi-src/oneTBB) (`-ltbb`)

## The Python Benchmark: `sum.py`

```python
import timeit
import numpy as np
import portable_simd_sum_vectors

size = 10**6
a_list = list(range(size))
b_list = list(range(size))
a = np.arange(size, dtype=np.int32)
b = np.arange(size, dtype=np.int32)

python_time = timeit.timeit(lambda: [x + y for x, y in zip(a_list, b_list)], number=10)
numpy_time  = timeit.timeit(lambda: np.add(a, b), number=10)
cpp_time    = timeit.timeit(lambda: portable_simd_sum_vectors.portable_simd_sum_vectors(a, b), number=10)

print(f"Python:   {python_time:.4f}s")
print(f"NumPy:    {numpy_time:.4f}s")
print(f"C++ SIMD: {cpp_time:.4f}s")
```

### Measured Results

i7-12700H, g++ 16, Python 3.14, Release build in the course image. Three runs of
`sum.py`, 1M `int32` elements, 10 iterations; the range is min to max over the runs.
A later re-run pinned to a P-core (cpu 6), 5 runs: 0.292 to 0.301 s, 0.0021 to
0.0025 s and 0.0019 to 0.0021 s. Inside the ranges below, except the C++ upper
bound, which did not reproduce.

| Method | Time | Speedup vs Python |
|--------|------|-------------------|
| Pure Python list comprehension | 0.29 to 0.31 s | 1x |
| `np.add` on arrays built once | 0.0024 to 0.0028 s | about 100x |
| C++ SIMD on arrays built once | 0.0020 to 0.0061 s | 50x to 150x |

Before this change `sum.py` passed Python lists, and the C++ call took 0.43 s
against 0.30 s for pure Python. Turning a million boxed Python integers into a
contiguous array costs about 0.02 s per list, and pybind11 does the same for
`std::vector<int>` arguments before building a new list for the result. That
conversion cost more than the SIMD add saved.

`sum.py` now builds `int32` NumPy arrays once and passes those. `py::array_t<int>`
reads the array's memory in place and the result is a new array, so no
per-element conversion happens at the boundary. Pass `dtype=np.int32`: a default
`int64` array is converted to `int` on every call. The C++ and `np.add` times are
within run-to-run noise of each other.

Keeping the data out of Python lists is what keeps the speedup.
[L2](../ai-cpp-l2/) and [L4](../ai-cpp-l4/) pass buffers across the
boundary for exactly this reason.

## Build and Run

Inside the Docker container:

```bash
cd /workspace

# Build with colcon
colcon build --packages-select portable_simd_sum_vectors
source install/setup.bash

# Run the benchmark
python3 ai-cpp-l1/sum.py
```

Or build with CMake directly:

```bash
cd ai-cpp-l1
mkdir -p build && cd build
cmake .. -DCMAKE_CXX_COMPILER=g++-16
make -j$(nproc)

# The .so is in the build directory
cd ..
PYTHONPATH=build python3 sum.py
```

## The CMakeLists.txt Explained

```cmake
set(CMAKE_CXX_STANDARD 23)           # Use C++23
find_package(pybind11 REQUIRED)       # Find pybind11
find_package(TBB REQUIRED)           # TBB provides execution policies

add_library(${PROJECT_NAME} MODULE ${PROJECT_NAME}.cpp)

target_compile_options(${PROJECT_NAME} PRIVATE
    -O3              # Maximum optimization
    -march=native    # Use all CPU instructions available
    -funroll-loops   # Unroll small loops
    -ffast-math      # Allow approximate math for speed
)

target_link_libraries(${PROJECT_NAME} PRIVATE pybind11::module TBB::tbb)
```

Key flags:
- `-O3`: Maximum compiler optimization (inlining, vectorization, dead code elimination)
- `-march=native`: Generate code for *this* CPU's instruction set (AVX2, etc.)
- `-ffast-math`: Allow the compiler to reorder/approximate floating-point operations

## Exercises

1. **Vary the size**: Try 10^3, 10^5, 10^7, 10^8. At what size does C++ SIMD
   pull ahead of NumPy? Why?

2. **Change the type**: Modify the C++ code to use `float` instead of `int`.
   Does the speedup change? (Hint: float SIMD uses different registers.)

3. **Remove SIMD**: Change `std::execution::unseq` to `std::execution::seq`.
   How much slower is the sequential version?

4. **Add a pybind11 binding**: Add a `dot_product` function that computes the
   dot product of two vectors using `std::transform_reduce`. Benchmark it.

5. **Read the vectorisation report**: The compiler decides whether a loop
   becomes SIMD, and the optimisation level is part of that decision. Save a
   multiply-accumulate loop as `mac.cpp`:

   ```cpp
   #include <cstddef>

   void mac(float* __restrict acc, const float* __restrict a, const float* __restrict b, std::size_t n)
   {
       for (std::size_t i = 0; i < n; ++i)
           acc[i] += a[i] * b[i];
   }
   ```

   Compile it at `-O2` and `-O3` and read which loops the compiler vectorised:

   ```bash
   g++ -O2 -std=c++20 -c mac.cpp -o /dev/null -fopt-info-vec-optimized
   g++ -O3 -std=c++20 -c mac.cpp -o /dev/null -fopt-info-vec-optimized
   clang++ -O2 -std=c++20 -c mac.cpp -o /dev/null -Rpass=loop-vectorize
   clang++ -O3 -std=c++20 -c mac.cpp -o /dev/null -Rpass=loop-vectorize
   ```

   GCC prints a line per vectorised loop and nothing when it vectorised none.
   Run `g++ --version` first and write down what you expect for your version.
   What to expect:

   | Compiler | `-O2` | `-O3` |
   |----------|-------|-------|
   | GCC 11 | no loop vectorised | vectorised |
   | GCC 12 and 13 | no loop vectorised for this loop: `-O2` enables vectorisation with the `very-cheap` cost model, which skips loops whose trip count `n` is unknown | vectorised |
   | GCC 16 | vectorised | vectorised, plus a vectorised epilogue |
   | clang | vectorised | vectorised |

   Then add `-ftree-vectorize` (GCC 11) or `-fvect-cost-model=dynamic`
   (GCC 12 and 13) to the `-O2` line and watch the report change. The loop did
   not become unvectorisable. The default policy for that level changed.

   Why the toolchain matters: the report is the first thing to read when a
   throughput number looks low. A benchmark built at `-O2` on a GCC 11 or 12
   toolchain can be running the scalar loop while the code and the CPU are
   fine.

   On NEON the same reading applies. NEON registers are 128 bits, so a
   `float` loop gets 4 lanes, against 8 on AVX2 and 16 on AVX-512. The
   [Jetson notes](../course/jetson/) say what to check on that target; the
   `-O2` result on JetPack 6's stock g++ 11.4 is expected to match the GCC 11
   row. Reported on an Orin NX with g++ 11.4 and not measured in
   this repo: a sustained-throughput row read about 2.7x low at `-O2` until
   the benchmark moved to `-O3`. xsimd batches compile to NEON unchanged, and
   whether SVE on the Cortex-A78AE helps was not verified.

## What You Learned

- C++ stores data contiguously in memory (cache-friendly)
- `std::execution::unseq` enables automatic SIMD vectorization
- pybind11 makes C++ callable from Python with minimal glue code
- Compiler flags (`-O3`, `-march=native`) unlock hardware-specific optimizations
- A vectorized add on contiguous data is about 100x faster than the Python loop, and converting Python lists at the boundary costs more than that saves, so pass buffers (`py::array_t`) instead

## Lesson Files

| File | Description |
|------|-------------|
| [portable_simd_sum_vectors.cpp](portable_simd_sum_vectors.cpp) | SIMD vector addition with pybind11 bindings |
| [sum.py](sum.py) | Python benchmark comparing all approaches |
| [CMakeLists.txt](CMakeLists.txt) | CMake build configuration |
| [setup.md](setup.md) | Environment setup instructions |
