# Lesson 7J: GPU Programming on Jetson -- Unified Memory Architecture

## Introduction: Why Jetson Optimization Is Different

Lesson 7 teaches a clear rule: **the PCIe bus is the bottleneck**. Every `.cpu()` call, every `torch.from_numpy().to(device)`, every unnecessary transfer costs you milliseconds because data must cross the PCIe bus between separate CPU and GPU memory systems.

On Jetson, that rule does not apply. There is no PCIe bus. CPU and GPU share the same physical LPDDR5 memory. The optimization story inverts:

| Desktop GPU | Jetson |
|-------------|--------|
| Minimize PCIe transfers | No PCIe -- transfers are free |
| Explicit `cudaMalloc` + pinned memory beats unified | Unified memory matches or beats explicit |
| Memory bandwidth is abundant (~298-314 GB/s device copy on an RTX 3060 Laptop, measured) | Memory bandwidth is scarce (102 GB/s on Orin NX, 205 GB/s on Orin AGX, shared) |
| Power budget is large (typical desktop-class GPU, not measured here) | Power is constrained (15-50W on Orin AGX 64GB) |
| Optimize for throughput | Optimize for throughput per watt |

This lesson revisits the same my_pipeline anti-patterns from [L7](../ai-cpp-l7/) and shows which fixes still apply, which do not, and what new optimization strategies matter on Jetson.

## Jetson Unified Memory Architecture

On a desktop workstation, CPU and GPU have separate memory connected by PCIe:

```
CPU (DDR5) ---[ PCIe 4.0 x8: ~11.7 GB/s pinned H2D ]--- GPU (GDDR6: ~313 GB/s device copy)
                RTX 3060 Laptop, measured
```

On Jetson, CPU and GPU are on the same SoC and share a single memory pool:

```
ARM CPU (A78AE) ---+
                   |--- Unified LPDDR5
GPU (Ampere)    ---+
                   |
DLA             ---+
```

There is no bus to cross. A pointer allocated with `cudaMallocManaged` is directly accessible from both CPU and GPU without page faults or driver-mediated migration. This is not a convenience wrapper -- it is the hardware's native access mode.

### Jetson Hardware Comparison

| Feature | Jetson Nano | Xavier NX | Orin NX | Orin AGX | Orin Nano Super (datasheet only) | AGX Thor (datasheet only) |
|---------|-------------|-----------|---------|----------|----------------------------------|---------------------------|
| GPU | 128-core Maxwell | 384-core Volta | 1024-core Ampere | 2048-core Ampere | 1024-core Ampere | 2560-core Blackwell |
| CPU | 4x A57 | 6x Carmel | 8x A78AE | 12x A78AE | 6x A78AE | 14x Neoverse-V3AE |
| Memory | 4 GB LPDDR4 | 8 GB LPDDR4x | 8-16 GB LPDDR5 | 32-64 GB LPDDR5 | 8 GB LPDDR5 | 128 GB LPDDR5X |
| Memory BW | 25.6 GB/s | 51.2 GB/s | 102 GB/s | 205 GB/s | 102 GB/s | 273 GB/s |
| AI Perf | 472 GFLOPS | 21 TOPS | 100 TOPS | 275 TOPS | 67 INT8 TOPS | 2070 FP4 sparse TFLOPS (not comparable to the TOPS columns) |
| TDP | 5-10W | 10-20W | 10-25W (10-40W Super, JetPack 6.2) | 15-50W (64GB module) | 7-25W | 40-130W |
| DLA | No | 2x NVDLA 1.0 | 2x NVDLA 2.0 | 2x NVDLA 2.0 | unverified | No |
| JetPack | 4.x (CUDA 10) | 5.x (CUDA 11) | 6.x (CUDA 12) | 6.x (CUDA 12) | n/a | n/a |

The Orin Nano Super and AGX Thor columns are NVIDIA datasheet figures only, not measured here ([Orin Nano Super](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/), [AGX Thor](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/)). "unverified" and "n/a" mean the page fetched did not state the value.

The Nano's 128 Maxwell cores are too few for complex custom CUDA kernels. Xavier NX's 384 Volta cores are enough for real preprocessing and inference workloads. Orin's 1024-2048 Ampere cores with DLA engines are production-grade.

## Revisiting L7 Anti-patterns on Jetson

The [L7 lesson](../ai-cpp-l7/) identifies four my_pipeline anti-patterns. Here is how each one behaves differently on Jetson.

### Anti-pattern 1: `.cpu()` Calls in `prepare_boxes()`

**Desktop**: Each `.cpu()` call triggers a GPU-to-CPU transfer across PCIe, costing about 0.02-0.04 ms per tensor for 1000 to 10000 detections (`[N, 4]` float32 slice) and about 0.25 ms at 100000. For two tensors per frame at 30 FPS and N = 1000 that is about 1.3 ms per second. Measured on an Intel hybrid x86 laptop with RTX 3060 Laptop GPU, PyTorch 2.15, CUDA 13.2, pageable host memory. If the tensor was just produced by a kernel, `.cpu()` also waits for that kernel to finish, and that wait is usually the larger cost.

**Jetson**: The `.cpu()` call still copies data, but the copy happens within the same LPDDR5 pool -- effectively a `memcpy`, not a DMA transfer. The cost is lower; Jetson numbers differ and were not measured.

**Verdict**: Still an anti-pattern on Jetson, but low-priority. The copies are cheap. Fix it for code cleanliness (NMS works on CUDA tensors directly), not for performance. Spend your optimization time elsewhere.

### Anti-pattern 2: Per-frame Allocation in `os_tracker_forward()`

**Desktop**: `torch.from_numpy(image).to(device)` allocates CPU memory, allocates GPU memory, transfers, and later garbage collects -- four slow operations per frame.

**Jetson**: Memory allocation is still slow everywhere. `cudaMalloc` must synchronize with the GPU, update page tables, and potentially trigger garbage collection. The transfer is cheap, but the allocation is not.

**Verdict**: Still a serious anti-pattern. Pre-allocate buffers at startup. On Jetson, prefer `cudaMallocManaged` for the pre-allocated buffers -- they are accessible from both CPU and GPU without any copy step.

### Anti-pattern 3: CPU Preprocessing in `TRT_Preprocessor.process()`

**Desktop**: Fused CUDA kernels eliminate three CPU operations and the PCIe transfer. The win is dominated by eliminating the transfer. The fused-kernel saving was not measured here: `gpu_preprocess` needs nanobind, which the image lacks.

**Jetson**: There is no transfer to eliminate. The win from fused kernels comes from:
- Reducing kernel launch overhead (about 4-5 us per tiny PyTorch op from Python on an Intel hybrid x86 laptop with RTX 3060 Laptop GPU, including Python and dispatcher time; Jetson was not measured)
- Better memory access patterns (one pass over the data instead of four)
- Reduced LPDDR5 bandwidth consumption (critical since CPU and GPU share it)

The improvement is real but smaller. On Orin, expect ~0.3 ms saved, less than on a PCIe GPU where the transfer also disappears.

**Verdict**: Still worth doing, especially on bandwidth-constrained platforms like Xavier NX or Nano. The motivation shifts from "eliminate PCIe transfers" to "minimize memory bandwidth pressure and kernel launches."

### Anti-pattern 4: Copy Chain in `phase_cross_correlation`

```python
result = correlation_tensor.clone().cpu().numpy().tolist()
```

**Desktop**: Four operations, three memory copies, one PCIe crossing.

**Jetson**: The `.clone()` and `.cpu()` are both in-LPDDR copies. Cheaper than desktop, but still three unnecessary memory copies for what should be a single `.item()` call.

**Verdict**: Still wasteful. Use `.item()` for scalars, `.cpu().numpy()` without `.clone()` for small results. The fix is identical to desktop.

### Summary: What Changes and What Does Not

| Anti-pattern | Desktop Fix | Jetson Fix | Priority Change |
|-------------|-------------|------------|-----------------|
| `.cpu()` calls | Drop them (save PCIe transfer) | Drop them (code clarity) | Lower priority |
| Per-frame alloc | Pre-alloc pinned + GPU buffers | Pre-alloc with `cudaMallocManaged` | Same priority |
| CPU preprocessing | Fused CUDA kernel (save transfer) | Fused CUDA kernel (save bandwidth) | Slightly lower |
| Copy chains | Use `.item()` | Use `.item()` | Same priority |

## Unified Memory on Jetson

On desktop, the [L7 lesson](../ai-cpp-l7/) teaches that explicit memory management (`cudaMalloc` + `cudaMallocHost` + `cudaMemcpyAsync`) outperforms unified memory (`cudaMallocManaged`). This is correct for desktop -- unified memory triggers page faults that cross PCIe.

On Jetson, unified memory is the preferred approach. It maps to the same physical LPDDR with zero-copy access from both CPU and GPU.

### Code Comparison: Explicit vs Unified on Jetson

**Explicit approach (desktop-style, unnecessary complexity on Jetson):**

```cuda
// Allocate separate host and device buffers
float* h_input;
float* d_input;
float* d_output;
cudaMallocHost(&h_input, size);    // Pinned host memory
cudaMalloc(&d_input, size);        // Device memory
cudaMalloc(&d_output, size);       // Device memory

// Fill h_input on CPU...
fill_input(h_input, n);

// Copy host to device (on Jetson: memcpy within same LPDDR)
cudaMemcpy(d_input, h_input, size, cudaMemcpyHostToDevice);

// Launch kernel
my_kernel<<<grid, block>>>(d_input, d_output, n);
cudaDeviceSynchronize();

// Copy result back (on Jetson: another memcpy within same LPDDR)
cudaMemcpy(h_input, d_output, size, cudaMemcpyDeviceToHost);

// Three allocations, two unnecessary copies, three frees
cudaFreeHost(h_input);
cudaFree(d_input);
cudaFree(d_output);
```

**Unified memory approach (natural on Jetson):**

```cuda
// One allocation, accessible from both CPU and GPU
float* data;
float* output;
cudaMallocManaged(&data, size);
cudaMallocManaged(&output, size);

// Fill on CPU -- no copy needed
fill_input(data, n);

// Launch kernel -- GPU reads same physical memory
my_kernel<<<grid, block>>>(data, output, n);
cudaDeviceSynchronize();

// Read result on CPU -- no copy needed
use_result(output, n);

// Two allocations, zero copies, two frees
cudaFree(data);
cudaFree(output);
```

On Jetson, both approaches produce nearly identical performance. The unified version is simpler, has fewer failure modes, and avoids two unnecessary `cudaMemcpy` calls that are just `memcpy` under the hood.

### Performance: Unified vs Explicit on Jetson


Measured with `unified-memory-demo.cu` (see [course/jetson/](../course/jetson/)):
| Metric | Explicit (Jetson Orin, earlier toolchain) | Unified (Jetson Orin, earlier toolchain) | Explicit (RTX 3060 Laptop, PCIe 4.0 x8) | Unified, CPU-initialized (RTX 3060 Laptop, PCIe 4.0 x8) |
|--------|------------------------|-----------------------|-----------------------------------------|---------------------------------------------------------|
| Allocation | 0.08 ms | 0.06 ms | n/a: demo reports totals | n/a: demo reports totals |
| Transfer | 0.14 ms (*) | 0 ms | n/a: demo reports totals | n/a: demo reports totals |
| Kernel | 0.12 ms | 0.12 ms | 0.162 ms | n/a: demo reports totals |
| **Total** | **0.34 ms** | **0.18 ms** | **3.07-3.11 ms** | **0.70-0.81 ms** |

(*) On Jetson, "transfer" is a `memcpy` within LPDDR5, not a DMA across PCIe.

The RTX 3060 Laptop columns come from `unified-memory-demo.cu` at 16 MB per array (48 MB total): "Explicit" is `cudaMalloc` + `cudaMemcpy` + compute, "Kernel" is compute with the data already resident, and "Unified" is `cudaMallocManaged` initialized on the CPU. The Jetson columns were not re-run and use a different array size, so compare the shape, not the absolute numbers.

On the RTX 3060 Laptop, unified memory with CPU-initialized pages costs 4.3-5.0x the compute-only time (0.70-0.81 ms vs 0.162 ms, 7 runs, min-max), because the GPU faults the pages across PCIe. Explicit with the copy and allocation in every iteration is slower still (3.1 ms), so explicit wins when the data stays resident on the device. On Jetson, unified wins because there is no transfer to optimize away -- you are just skipping unnecessary copies.

The Jetson cells in that table are not re-run: the demo prints per-iteration totals, not an allocation, transfer and kernel split. Re-run at the same 16 MB per array (4M elements) with CUDA 12.6, 20 iterations per run, median of 3 runs with the range. Orin NX 16GB Super: JP6.2, 40W, 8 SMs. Orin AGX: JetPack 6.2, MAXN, 16 SMs, built in the Dockerfile's base image (`dustynv/l4t-pytorch:r36.4.0`) because the full image would not finish building there.

| Case | ms per iteration, Orin NX | ms per iteration, Orin AGX |
|---|---|---|
| Explicit: `cudaMemcpy` of both inputs, then kernel | 1.63 (1.63–1.92) | 1.37 (1.36–1.65) |
| Explicit, kernel only, data already on the device | 0.59 (0.59–0.59) | 0.32 (0.32–0.38) |
| Unified, initialised on the CPU, then kernel | 1.00 (1.00–1.29) | 0.66 (0.65–0.93) |
| Unified, initialised on the GPU, then kernel | 0.58 (0.58–0.58) | 0.32 (0.32–0.33) |

Unified is 1.6x faster than the explicit copy path on the NX and 2.1x on the AGX once the CPU has touched it, and the same as kernel-only once the GPU has. Run in a container, the demo prints its desktop analysis text on the Orin, because it detects Jetson from `/proc/device-tree/model`, which the container does not have.

**At one buffer size.** [L17](../ai-cpp-l17/) falsifies the unqualified version
of that claim on this exact hardware: managed memory loses to an explicit
pinned path below roughly 1M elements, because it trades a size-proportional
copy for a fixed per-synchronise coherency cost that dominates when there are
few bytes to move. The crossover and the numbers are in
[`verdict_unified_memory.md`](../ai-cpp-l17/verdict_unified_memory.md). Read
the row above as "unified wins at this size", which is what a single-size
table can support, and measure your own working set before adopting the rule.

## Memory-Type Sweep

[`memtype_sweep.cu`](memtype_sweep.cu) measures the same memory on both machines with the standard CUDA runtime only. Build with `nvcc -O2 -o memtype_sweep memtype_sweep.cu` and run `./memtype_sweep`. It prints one whitespace-separated row per measurement, the first word naming the group: `rate`, `async`, `roundtrip`, `read`. Run it 7 times and take medians; the cells below are median (min-max) of 7 runs, each run averaging 20 to 200 iterations per cell after warm-up.

Machines: Orin AGX, JetPack 6.2, MAXN, CUDA 12.6 (`integrated=1`, `pageableMemoryAccess=0`), idle (load 0.0 before, 0.8 after the 7 runs, which is the runs themselves). Intel hybrid x86 laptop with RTX 3060 Laptop GPU, PCIe, CUDA 13.2 (`integrated=0`, `pageableMemoryAccess=1`), load about 0.4 before and 1.2 after. Sizes are bytes with K = 1024.

### 1. Who gets the better `cudaMemcpy` rate: pinned or pageable

Blocking `cudaMemcpy`, GB/s, host buffer touched before timing.

| Size | AGX H2D pageable | AGX H2D pinned | AGX D2H pageable | AGX D2H pinned |
|---|---|---|---|---|
| 16 KB | 2.85 (2.78-2.94) | 0.97 (0.95-0.98) | 0.89 (0.89-0.90) | 1.10 (1.09-1.11) |
| 256 KB | 10.09 (10.01-10.37) | 12.29 (12.26-12.37) | 4.35 (4.30-4.42) | 12.33 (12.24-12.37) |
| 1 MB | 12.97 (12.91-13.10) | 24.89 (24.32-25.15) | 5.33 (5.29-5.36) | 24.48 (22.45-24.92) |
| 4 MB | 11.59 (11.57-11.65) | 28.74 (28.53-28.81) | 6.83 (6.80-6.91) | 28.03 (27.39-28.29) |
| 64 MB | 8.60 (8.58-8.62) | 32.98 (32.96-33.00) | 8.06 (8.03-8.11) | 32.68 (32.64-32.74) |

| Size | Laptop H2D pageable | Laptop H2D pinned | Laptop D2H pageable | Laptop D2H pinned |
|---|---|---|---|---|
| 16 KB | 4.31 (4.23-4.49) | 2.19 (2.17-2.25) | 1.02 (0.99-1.03) | 3.29 (3.19-3.36) |
| 256 KB | 16.47 (15.89-16.93) | 10.75 (10.66-10.80) | 3.83 (3.80-3.93) | 11.35 (11.18-11.40) |
| 1 MB | 16.94 (16.69-17.60) | 12.19 (12.14-12.21) | 3.97 (3.89-4.04) | 12.73 (12.68-12.76) |
| 4 MB | 12.21 (12.15-12.54) | 11.39 (11.01-11.55) | 6.77 (6.64-6.81) | 10.86 (10.54-11.03) |
| 64 MB | 10.09 (9.96-10.30) | 11.56 (11.29-11.70) | 9.34 (9.21-9.40) | 11.04 (10.76-11.20) |

On the AGX pinned is 3.8x pageable at 64 MB (H2D) and about 4x in D2H from 1 MB up, on a board with no PCIe: the gap is not the bus. On the laptop the link caps pinned near 11-12 GB/s and pageable H2D is as fast or faster than pinned up to about 4 MB (a small pageable copy probably finishes from a driver staging buffer, which was not observed), then converges. Below 64 KB neither is a bandwidth number, it is call latency.

### 2. Who moves the bytes: `cudaMemcpyAsync` H2D

`returns` is how long the call takes to return, `total` is until the copy is done, `cpu` is thread CPU time over the whole call plus a sleeping wait (an event created with `cudaEventBlockingSync`), all in microseconds.

| Size | Host | AGX returns | AGX total | AGX cpu | Laptop returns | Laptop total | Laptop cpu |
|---|---|---|---|---|---|---|---|
| 16 KB | pageable | 5.1 (4.9-5.2) | 15.8 (15.2-16.4) | 16.3 (15.7-16.9) | 2.3 (2.2-2.4) | 10.8 (9.7-17.5) | 5.9 (5.4-6.3) |
| 16 KB | pinned | 3.8 (3.8-3.9) | 14.8 (14.4-15.9) | 15.3 (14.9-16.4) | 1.6 (1.6-1.8) | 10.3 (8.9-15.2) | 5.1 (4.8-5.2) |
| 4 MB | pageable | 370 (364-390) | 421 (414-441) | 421 (414-441) | 271 (264-283) | 463 (458-507) | 277 (270-298) |
| 4 MB | pinned | 4.7 (4.6-4.8) | 148 (147-148) | 73.1 (72.3-73.3) | 11.6 (9.7-14.5) | 470 (443-553) | 41.8 (35.3-52.6) |
| 64 MB | pageable | 7742 (7719-7762) | 7797 (7772-7818) | 7784 (7764-7805) | 6578 (6471-6669) | 6932 (6738-7063) | 6585 (6484-6700) |
| 64 MB | pinned | 4.9 (4.8-5.1) | 2035 (2033-2038) | 73.5 (73.4-74.1) | 21.5 (7.7-24.0) | 6870 (6047-6976) | 79.2 (38.9-93.8) |

Pinned returns in 3 to 22 us at every size and the thread's CPU time stays near 75 us on the AGX while the copy takes 2 ms: a copy engine moves the bytes. Pageable "async" is not async at 4 MB and up: the call returns after about 90% of the copy time on the AGX and the CPU is busy for the whole transfer, so the CPU is moving the bytes (through an internal staging buffer, which is inferred from this timing, not observed). At 16 KB the two are within a few microseconds of each other.

### 3. Managed against an explicit round trip, across sizes

One iteration: the CPU touches one float per 1024, the GPU scales the whole buffer, the CPU reads one float back. Managed is `cudaMallocManaged`. Explicit is a pinned host buffer, a `cudaMalloc` buffer and a blocking `cudaMemcpy` each way. Microseconds per iteration.

| Size | AGX managed | AGX explicit | AGX managed / explicit | Laptop managed | Laptop explicit | Laptop managed / explicit |
|---|---|---|---|---|---|---|
| 16 KB | 33.8 (33.4-33.9) | 38.9 (38.7-39.5) | 0.87 | 70.4 (66.8-73.3) | 21.8 (19.8-22.1) | 3.2 |
| 64 KB | 41.3 (40.9-45.6) | 36.5 (36.3-37.2) | 1.13 | 70.2 (67.8-71.7) | 27.6 (25.7-27.8) | 2.5 |
| 256 KB | 50.0 (49.5-50.1) | 51.0 (50.6-51.3) | 0.98 | 227 (175-312) | 57.9 (56.9-58.9) | 3.9 |
| 1 MB | 72.3 (72.2-72.6) | 113 (113-114) | 0.64 | 4516 (3775-4562) | 182 (181-184) | 24.8 |
| 4 MB | 151 (149-152) | 656 (650-663) | 0.23 | 16897 (15355-17398) | 789 (774-799) | 21.4 |
| 16 MB | 839 (838-843) | 1639 (1635-1642) | 0.51 | 72123 (65274-73052) | 3130 (3103-3181) | 23.0 |
| 64 MB | 2048 (2044-2057) | 5504 (5498-5515) | 0.37 | 298783 (277982-300467) | 12571 (12329-12768) | 23.8 |

On the AGX managed wins from 1 MB up and the two are within 13% below that, with the sign flipping between rows, so the crossover sits between 64 KB and 1 MB and is not sharp. That agrees in shape with [L17](../ai-cpp-l17/verdict_unified_memory.md), which reported an Orin NX where explicit won at 16 KB and 256 KB (reported on an Orin NX 16GB, JetPack 6.2; not measured in this repo). The AGX 16 MB cell is not smooth against its neighbours (ratio 0.51 between 0.23 and 0.37) and one earlier single run gave 479 us there; the cause was not found, so read that row as rough. On the laptop explicit wins at every size by 2.5x to 25x, because managed pages fault across PCIe (the laptop reports `pageableMemoryAccess=1`, so even a plain `malloc` can be migrated).

### 4. One 64 MB buffer, five allocation kinds

A kernel sums the buffer with 16-byte loads (`gpu first` is the first launch, `gpu steady` the median of the later 100 launches, GB/s). `cpu` is one thread summing it, GB/s. Pinned is `cudaHostAlloc` with `cudaHostAllocMapped`, registered is `malloc` plus `cudaHostRegister` with `cudaHostRegisterMapped`, both read through the device pointer, so these two rows are zero-copy reads of host memory. The device kind has no CPU view.

| Kind | AGX gpu first | AGX gpu steady | AGX cpu | Laptop gpu first | Laptop gpu steady | Laptop cpu |
|---|---|---|---|---|---|---|
| pageable (`malloc`) | n/a (`pageableMemoryAccess=0`) | n/a | 3.91 (3.76-3.91) | 1.22 (1.18-1.24) | 311.5 (311.2-312.1) | 22.9 (22.6-23.8) |
| pinned | 88.7 (87.2-89.1) | 167.3 (167.0-167.6) | 3.91 (3.91-3.91) | 12.7 (12.5-12.8) | 12.79 (12.79-12.80) | 23.6 (22.5-23.7) |
| registered | 90.8 (89.4-91.9) | 163.3 (160.9-163.4) | 3.91 (3.91-3.91) | 11.3 (10.9-11.7) | 11.64 (11.24-11.68) | 22.6 (22.3-22.8) |
| managed | 59.8 (59.6-60.1) | 57.6 (52.1-62.0) | 3.91 (3.91-3.91) | 7.10 (6.64-7.13) | 312.4 (311.5-312.6) | 24.8 (23.6-25.2) |
| device (`cudaMalloc`) | 49.3 (48.4-50.3) | 66.9 (52.0-67.0) | n/a | 172.9 (172.0-175.1) | 312.5 (312.2-312.7) | n/a |

On the AGX the GPU read the zero-copy host buffers at 163-167 GB/s, 2.5x faster than the `cudaMalloc` buffer (52-67 GB/s). That is the opposite of the desktop rule and I do not have an explanation for it; it is one kernel and one access pattern, and the 205 GB/s datasheet figure was not reached by any kind. The laptop shows the PCIe cost: zero-copy reads run at link speed (12 GB/s), and managed and pageable memory only reach full speed after the first launch has migrated the pages to the GPU (the first launch is 7 and 1.2 GB/s).

### What was not measured

- Orin NX and every other Jetson: not run. This section's numbers are one AGX and one laptop.
- Zero-copy writes and zero-copy copies: only reads through mapped host memory were measured.
- The driver staging buffer behind pageable copies is inferred from the CPU-busy column, not observed.
- The CPU column is one thread, summing floats with 8 accumulators: a single-core read rate, not the memory ceiling.
- One access pattern and one kernel for the read table; the round trip touches one float per 1024 on the CPU, so a CPU pass over every element moves the managed crossover (see L17).
- Power mode, clocks and thermal state were not changed or sampled on either machine.

## Power and Thermal Management

A desktop-class GPU typically has a much higher power limit and can sustain it (not measured here). Jetson AGX Orin 64GB tops out at a 50W power budget in its highest budgeted mode (MAXN has no stated budget) and can be configured as low as 15W. This changes benchmarking methodology and optimization priorities.

### nvpmodel: Power Mode Control

Jetson supports multiple power modes that trade performance for power consumption:

```bash
# List available power modes
sudo nvpmodel --query

# Set to maximum performance (Orin AGX MAXN: no stated power budget, all 12 CPU cores, full GPU clocks)
sudo nvpmodel -m 0

# Set to power-efficient mode (Orin AGX: 15W, fewer cores, lower clocks)
sudo nvpmodel -m 3

# Lock clocks at maximum within current power budget
sudo jetson_clocks

# Restore dynamic clock scaling
sudo jetson_clocks --restore
```

On Orin AGX, the power modes are roughly:

| Mode | TDP | CPU Cores | GPU Clocks | Use Case |
|------|-----|-----------|------------|----------|
| MAXN (0) | no stated budget | 12 | Max | Benchmarking, AC-powered |
| 50W (1) | 50W | 12 | Reduced | Continuous operation |
| 30W (2) | 30W | 8 | Reduced | Battery, light thermal load |
| 15W (3) | 15W | 4 | Minimum | Low-power standby |

### tegrastats: Real-time Monitoring

```bash
# Monitor every second
tegrastats --interval 1000
```

Output includes:
- CPU and GPU utilization per core
- Memory usage (shared pool)
- GPU and CPU temperatures
- Current power draw (in milliwatts)
- Clock frequencies

Example output:
```
RAM 4563/62845MB GR3D_FREQ 76% CPU [43%@2201,51%@2201,38%@2201,45%@2201]
GPU 1300MHz EMC 3199MHz TEMP CPU@48.5C GPU@47.2C SOC@46.8C POM_5V_GPU 8234mW
```

### Benchmarking at Different Power Levels

Always benchmark at the power level you will deploy at. A kernel that meets your frame budget at 50W may miss it at 15W:

```bash
# Benchmark at deployment power level
sudo nvpmodel -m 2           # Set to 30W mode
sudo jetson_clocks            # Lock clocks for consistent results
sleep 5                       # Let thermal state stabilize
python3 jetson-benchmarks.py  # Run benchmarks

# Compare with max performance
sudo nvpmodel -m 0
sudo jetson_clocks
sleep 5
python3 jetson-benchmarks.py
```

Thermal throttling adds another variable. After sustained load, the SoC temperature rises and clocks are reduced automatically. Always let benchmarks run for at least 60 seconds to observe steady-state performance, not just burst performance.

## Jetson-Specific Optimizations

These optimizations are either unique to Jetson or have significantly different tradeoffs on Jetson compared to desktop.

### DLA (Deep Learning Accelerator) Offload

Orin and Xavier have dedicated DLA engines that run INT8 and FP16 inference at a fraction of the GPU's power draw. DLA frees the GPU for other work (custom CUDA kernels, preprocessing) while inference runs in parallel on dedicated hardware.

AGX Thor has no DLA ([TensorRT: Work with DLA](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-with-dla.html): "NVIDIA Jetson AGX Thor, which has no DLA"). None of the DLA offload steps below apply to it; run inference on the GPU.

```python
import tensorrt as trt

builder = trt.Builder(logger)
config = builder.create_builder_config()

# Target DLA instead of GPU
config.default_device_type = trt.DeviceType.DLA
config.DLA_core = 0  # Use DLA core 0 (Orin has 2)

# DLA requires INT8 or FP16
config.set_flag(trt.BuilderFlag.INT8)
config.set_flag(trt.BuilderFlag.FP16)

# Fallback to GPU for layers DLA does not support
config.set_flag(trt.BuilderFlag.GPU_FALLBACK)
```

DLA limitations:
- Only supports a subset of TensorRT layers (convolution, pooling, elementwise, etc.)
- Requires INT8 or FP16 precision -- no FP32
- Lower peak throughput than the GPU, but significantly better perf/watt
- Two DLA cores on Orin can run two models or two instances simultaneously

#### Check before you plan: reading the build log

`GPU_FALLBACK` is why the snippet above cannot fail, and why it tells you
nothing. Any layer DLA refuses silently moves to the GPU, so the engine builds
either way and the first honest signal is the build log, not the API. Budget
the offload *after* reading it, not before.

Build with `--verbose` and look at the two placement sections TensorRT prints:

```bash
trtexec --onnx=/usr/src/tensorrt/data/resnet50/ResNet50.onnx \
        --useDLACore=0 --allowGPUFallback --verbose 2>&1 | tee dla.log

grep -c '\[DlaLayer\]' dla.log      # layers that landed on DLA
grep -c '\[GpuLayer\]' dla.log      # layers that did not
grep -c 'ForeignNode' dla.log       # DLA subgraphs -- see the 16-per-core limit
grep -ci 'reformat' dla.log         # format conversions, often the real cost
grep 'DLA Memory Pool Sizes' dla.log
```

On an Orin NX (JP6.2, R36.4.3) the stock ResNet50 sample gives:

```
---------- Layers Running on DLA ----------
[DlaLayer] node_of_gpu_0/conv1_1 + node_of_gpu_0/res_conv1_bn_1
... 121 entries ...
---------- Layers Running on GPU ----------
[GpuLayer] SHUFFLE: reshape_after_node_of_gpu_0/pred_1
[GpuLayer] SOFTMAX: node_of_gpu_0/softmax_1

DLA Memory Pool Sizes: Managed SRAM = 1 MiB, Local DRAM = 1024 MiB, Global DRAM = 512 MiB
```

121 on DLA, 2 on GPU: the whole convolution stack fuses into one DLA
`ForeignNode` and only the trailing reshape and softmax bounce back. **That is
what success looks like**, and it is worth running once so you recognise it —
a well-behaved CNN is the easy case.

What a refusal looks like is different, and the numbers below are **from a
different model in a different project**, not reproducible from this course:
in `gst-nvmm-cpp`'s placement study on Orin NX / R36.4.3 / TensorRT 10.3
([`dla-pathfinder-verdict.md`](https://github.com/PavelGuzenfeld/gst-nvmm-cpp/blob/archive/placement-study/dla-pathfinder-verdict.md)),
a transformer graph decomposed into reduce/pow/div/erf and put **312 layers**
on the unsupported list; fallback fragmentation repeatedly hit DLA's limit of
**16 subgraphs per core**; each DLA↔GPU boundary inserted format-conversion
layers, about **12000** of them in one case, and those conversions *were* the
12.2× regression; and two detector models put **0 layers** on DLA and ran 6.7×
and 9× slower than a clean GPU build, root-caused from the log to a flattened
detection-head dimension of 22680 against DLA's per-dimension limit of 8192.

Two things generalise from that. Recurrent layers are unsupported in every
TensorRT version including 10.3 — architectural, not a version gap you can
wait out. And "does this model run on DLA" is not a property of the model: the
same detector at a smaller input resolution fits under the dimension limit and
offloads fine. Resolution is part of the question.

#### The engines are shared, and there are not many

Verified on an Orin NX by the device nodes present:

| Engine | Count on this board | How checked |
|---|---|---|
| DLA | 2 | `/dev/nvhost-ctrl-nvdla0`, `nvdla1` |
| PVA | 1 | `/dev/nvhost-ctrl-pva0` |

Reported by `gst-nvmm-cpp`'s hardware survey and *not* verified here: the PVA
carries two vector processors and accepts at most two concurrent tasks, and
the optical-flow engine is a single shared unit. Treat those as second-hand
until you check them on your own board.

Either way the planning consequence holds: these are small integers. Two
components cannot both assume exclusive access to the DLA pair, and nothing
stops a second process from grabbing a core. An accelerator is a shared
resource with a count, not a feature flag.

#### "Don't use the accelerator" is a result

The honest outcome of this check is often that the offload is not worth it,
and that is a finding to write down rather than a failed task — see
[L17](../ai-cpp-l17/) for the verdict format, and note that L17's own worked
example ([`verdict_unified_memory.md`](../ai-cpp-l17/verdict_unified_memory.md))
reached exactly that shape on this hardware. A measured "we are staying on the
GPU, here is the log that says why" ends the conversation permanently. An
unmeasured "we should try DLA" comes back every quarter.

### The engine map: there are more than two

Everything so far treats the Jetson as a GPU with a CPU attached, plus a DLA.
It has more offload engines than that, and the question a real pipeline asks at
every stage is *which engine should this run on, and how do I find out*.

| Engine | Takes | Input layout | Shared? |
|---|---|---|---|
| GPU | anything you can write a kernel for | either | yes — the contended one |
| DLA | TensorRT subgraphs, INT8/FP16 | engine-internal | 2 cores |
| VIC | format convert, scale, crop, flip | pitch-linear or block-linear | 1 |
| OFA | dense optical flow | **block-linear only** | 1 |
| NVENC / NVDEC | H.264/H.265 encode and decode | NVMM | 1 each |
| NVJPG | JPEG encode and decode | NVMM | 2 on Orin NX |
| PVA | a closed catalog of fixed-function image ops | pitch-linear | 1 |

Two things fall out of that table immediately. Most of these are *one* unit, so
"use the VIC" is a claim about the whole system, not about your stage. And the
layout column is a hard gate: an engine that will not accept your buffer's
layout is not slow for you, it is unavailable, and you find out at integration
time.

None of them do general linear algebra. If your stage is not on this list, it
is a GPU stage.

### Faster is not the same as right

`nvvidconv` has a `compute-hw` property, and `gst-inspect-1.0` states the
default outright: **"Default, VIC for Jetson"**. The GPU is available and is
the faster engine for this transform. NVIDIA still ships VIC as the default.

That looks wrong until you measure it under load.
[`engine_contention_bench.sh`](engine_contention_bench.sh) runs a 1080p→480p
resize on each engine while `n` neighbours keep the GPU busy. In the course
Jetson image, run with `--runtime nvidia` so JetPack's `nvvidconv` is mounted.
Build the neighbour first with `nvcc -O2 gpu_load.cu -o /tmp/gpu_load`.
Orin NX 16GB Super, JP6.2, 40W, CUDA 12.6, 900 frames, median with the range
beside it (6 runs per row; 10 for three neighbours and 30 for six, from a later sweep):

| GPU neighbours | VIC fps | GPU fps | winner |
|---|---|---|---|
| 0 (isolated) | 64.5 (64.4–64.7) | 90.9 (90.8–91.0) | GPU, by 41% |
| 1 | 64.4 (64.3–64.5) | 85.7 (85.6–85.8) | GPU, by 33% |
| 3 | 62.4 (62.0–63.8) | 60.3 (60.2–66.7) | VIC, by 3%; GPU by 7% in 4 runs of 10 |
| 6 | 63.0 (57.5–63.4) | **66.1 (50.2–66.6)** | GPU, by 5%; VIC by 25% in 11 runs of 30 |

The same sweep on an Orin AGX (JetPack 6.2, MAXN, 6 runs, same method, run in the Dockerfile's base image; its source ceiling is 130.6–131.5 fps), where the ranking does invert and does not wobble:

| GPU neighbours | VIC fps | GPU fps | winner |
|---|---|---|---|
| 0 (isolated) | 76.5 (76.5–76.6) | 119.8 (119.3–120.0) | GPU, by 57% |
| 1 | 76.3 (76.3–76.4) | 106.7 (105.9–107.0) | GPU, by 40% |
| 3 | 75.7 (75.6–75.8) | 66.6 (66.5–66.8) | VIC, by 14% |
| 6 | 75.0 (74.9–75.0) | 65.8 (65.7–65.9) | VIC, by 14% |

VIC moves 2% across the whole sweep. The GPU loses 27% at the median and 45% in
the worst run. The NX's GPU result at three and six neighbours is not a single
number but a few: at six, 18 of 30 runs landed at 65.2–66.6 fps, 11 at 50.2–50.5
and one at 58.3, so VIC wins by about 25% in roughly a third of the runs. At
three, 6 of 10 runs sat at 60.2–60.3 and 4 at 66.7, in two blocks: the first six
runs, then the last four. The crossover is at the edge of this sweep, not a stable result.

What did not explain it, over the 40 runs on the NX: power mode (40W throughout), CPU
clock (1497.6 MHz on all cores, every sample), GPU clock (1173 MHz, every sample)
and temperature (hottest zone 52–69 C against a 99 C throttle trip; the 50.5 mode
turned up at 59 C and at 66 C, as did the 66.5 mode). Run order is no warm-up
effect either: the 50.5 runs fall anywhere from run 3 to run 29 at six neighbours. The
neighbours restart before every run, so a neighbour starting late is not excluded,
and neither is other load on the board, which this sweep did not control: a
container from another job was up when it finished. The cause is not isolated. The
three plateaus (50.5, 60.2, 66.5) are discrete, not drift; why is not known.
What is stable is that **a benchmark of the stage in
isolation overstates the GPU's margin in production** — which is the same
failure as [L7](../ai-cpp-l7/)'s default-stream result, seen from the other
side: there the neighbour was the victim, here it is the cause.

One honest limit on that table. `videotestsrc` is CPU-bound and caps this
pipeline at **100.7–100.8 fps**, measured first by the script for exactly this
reason. VIC at 64.5 is genuinely the bottleneck, so its number is real. The
isolated GPU figure of 90.9 is close enough to the ceiling that it is a lower
bound, not a measurement — the GPU is *at least* that fast in isolation. The
contended rows are unaffected, because there the GPU is nowhere near the
ceiling. Read the table as "when does VIC win", not as a pair of engine specs.

The design rule this produces: **pick the engine by what else is running, not
by the stage's own latency.** A stage moved onto an idle fixed-function unit
costs a little and frees the contended one. `gst-nvmm-cpp` documents
`compute-mode=vic` as its default for this reason, and reports the same
transform costing 1947 µs on a Xavier NX against 35 µs on an Orin NX — a 56×
spread between boards for one call, which is a second reason not to carry an
engine choice from one platform to another.

### CPU load slows copies before the CPU is full

Memory bandwidth is shared, so a stage with a latency deadline slows down when
other cores copy, long before those cores are all busy.
[`fabric_contention_sweep.sh`](fabric_contention_sweep.sh) builds
[`fabric_victim.cpp`](fabric_victim.cpp) with `g++` into a scratch directory.
The victim copies 8 MiB (about one 1080p RGBA frame) 40 times per set while `n`
threads copy their own 8 MiB buffers in a loop. The table gives the p99 by
nearest rank, as the median of 5 sets. Run it on an otherwise idle board: it
refuses to start at a load average of 1.0 or more, and it saturates cores.
It changes no clocks, governors or power mode.

Orin AGX, 12 cores online, JetPack 6.2, load average 0.07 at start, one run of
the sweep with its defaults:

| Busy CPU threads | Copy time p99 | vs idle | Copies/s (calculated from p99) |
|---|---|---|---|
| 0 | 888 µs | 1.00x | 1126 |
| 2 | 942 µs | 1.06x | 1061 |
| 4 | 1294 µs | 1.46x | 773 |
| 6 (the knee) | 2013 µs | 2.27x | 497 |
| 8 | 2114 µs | 2.38x | 473 |
| 10 | 2728 µs | 3.07x | 367 |
| 12 | 2654 µs | 2.99x | 377 |

The knee, the first load where p99 passes 1.5x idle, is at 6 busy threads of 12
cores. At 4 threads the copy is already at 1.46x, just under the line.

Not measured: this is one run. The power mode and clocks were not read. Only an
8 MiB copy was tried, with no other GPU load. The 10 and 12 thread rows are
about equal, so the table shows no trend beyond 10. The top rows also include
scheduler noise, because the victim shares cores with the loaders, so do not
read all of that rise as fabric.

Budget a stage with a latency deadline up to the knee.

### OFA, and knowing what your test proves

The optical-flow accelerator requires **block-linear** input. That is the
opposite of the PVA's pitch-linear requirement, and `gst-nvmm-cpp`'s own notes
record correcting themselves after carrying the PVA constraint over by
assumption. Layout is per-engine; there is no house rule.

Two further points from that project's OFA work, cited rather than reproduced
here:

- The *frame* is zero-copy, but the 75 KB flow field is copied to host and does
  not cross the IPC boundary. The path is not zero-copy end to end, and the
  docs say so instead of rounding up.
- Their validation feeds a **static** pattern and gets 4.59 px mean flow, not
  0 — the aperture problem in textureless regions. So the test proves "a flow
  field is produced and responds to motion", not "every cell is accurate."
  Knowing which of those your test establishes is the transferable part.

### Codecs: measure before you wrap

The instinct on meeting a stock GStreamer encoder or JPEG element is to assume
it round-trips through system memory and to write an NVMM wrapper. Measured on
two boards, that assumption was **wrong** — the stock elements were already
zero-copy, and two planned wrapper components were cancelled on the
measurement rather than built.

Before wrapping anything a vendor ships, check whether the buffer already stays
on the device. The cheapest version of that check is to look at whether the
element negotiates `memory:NVMM` caps at all:

```bash
gst-inspect-1.0 nvv4l2h264enc | grep -A4 'SINK template'
GST_DEBUG=GST_CAPS:4 gst-launch-1.0 ... 2>&1 | grep NVMM
```

A wrapper you did not need is worse than no wrapper: it is a component someone
has to maintain, and it can only make the path slower.

### The decision procedure

For each stage, in this order — the cheap disqualifying questions first:

1. **Is there a fixed-function engine for this at all?** If the stage is not on
   the engine map, it is a GPU stage and the rest does not apply.
2. **Does that engine accept my buffer's layout?** Block-linear vs
   pitch-linear. A no here ends it, or adds a conversion whose cost belongs in
   the comparison.
3. **Is the engine free at the moment my stage runs?** One PVA, one OFA, one
   VIC. If another component already owns it, "available" is theoretical.
4. **Does it beat the GPU *given the GPU's other work*?** Not in isolation.
   Measure both under the contention the real pipeline produces, which is what
   the sweep above does.
5. **Write the verdict down**, including a re-entry trigger — see
   [L17](../ai-cpp-l17/). The answer depends on the board, the JetPack version
   and the rest of the pipeline, so it expires.

### INT8/FP16 Precision for Tensor Cores

Reduced precision has outsized impact on Jetson because memory bandwidth is the scarce resource:

| Precision | Bytes/element | BW usage (relative) | Tensor core support |
|-----------|---------------|---------------------|---------------------|
| FP32 | 4 | 1.0x | No |
| FP16 | 2 | 0.5x | Yes |
| INT8 | 1 | 0.25x | Yes |

On desktop the difference between FP32 and INT8 is nice to have. On Jetson Orin, with 102 GB/s (NX) or 205 GB/s (AGX) shared between CPU and GPU, it can mean the difference between hitting and missing your frame budget.

TensorRT handles precision reduction during engine build:

```python
config.set_flag(trt.BuilderFlag.FP16)  # Enable FP16 (safe for most models)
config.set_flag(trt.BuilderFlag.INT8)  # Enable INT8 (requires calibration)
```

### CUDA Graphs for Reducing Kernel Launch Overhead

On desktop, kernel launch overhead (about 4-5 us per tiny PyTorch op, including Python and dispatcher time; about 1 us per kernel inside a CUDA graph replay; measured on an Intel hybrid x86 laptop with RTX 3060 Laptop GPU) is negligible relative to PCIe transfer time. On Jetson, where transfers are free and GPU clocks are lower, launch overhead becomes a larger fraction of total frame time.

CUDA Graphs capture a sequence of kernel launches and replay them with a single launch command, eliminating per-kernel CPU-side overhead:

```cuda
// Capture phase: record the sequence of operations
cudaGraph_t graph;
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);

// Your normal kernel launches
preprocess_kernel<<<grid1, block1, 0, stream>>>(input, temp, n);
normalize_kernel<<<grid2, block2, 0, stream>>>(temp, output, n);
postprocess_kernel<<<grid3, block3, 0, stream>>>(output, result, n);

cudaStreamEndCapture(stream, &graph);

// Instantiate the graph (one-time cost)
cudaGraphExec_t graphExec;
cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0);

// Replay phase: launch all three kernels with one API call
// Saves ~10-20 us per frame (2-3 kernel launches worth of overhead)
cudaGraphLaunch(graphExec, stream);
```

For a pipeline with 5-10 kernel launches per frame at 30 FPS, CUDA Graphs can save 1.5-3 ms per second -- meaningful on Jetson.

### Multi-process Pipelines with CUDA IPC

CUDA IPC (covered in [L7](../ai-cpp-l7/) and [L3](../ai-cpp-l3/) for the IPC fundamentals) is still the correct mechanism for sharing GPU memory between processes on Jetson. The API is identical:

```cuda
// Producer process
cudaIpcMemHandle_t handle;
cudaIpcGetMemHandle(&handle, d_data);
// Share handle via POSIX shared memory (see L3)

// Consumer process
float* d_shared;
cudaIpcOpenMemHandle((void**)&d_shared, handle, cudaIpcMemLazyEnablePeerAccess);
// d_shared points to producer's memory -- zero copy on Jetson
```

The difference from desktop: on desktop, CUDA IPC avoids two PCIe crossings (saving ~1 ms for 4 MB). On Jetson, CUDA IPC avoids two in-LPDDR copies (saving ~0.01 ms). The performance benefit is minimal, but CUDA IPC remains important for **process isolation** -- separating camera capture, inference, and postprocessing into independent processes so that a crash in one does not take down the others.

For the IPC handle sharing mechanism, refer to the POSIX shared memory patterns in [L3](../ai-cpp-l3/).

### One process with streams, or one process per model

Several models on one GPU can run as separate processes or as streams inside one process.
[`process_layout_bench.sh`](process_layout_bench.sh) runs `trtexec` for each layout, 20 s per run, and prints
one row per setup. Pass it an ONNX file (it builds the FP16 engine) or an engine. The numbers below are
ResNet50 v1.5 FP16, batch 1, 224x224, no data copies, TensorRT 10.3, three repeats per row, median with the
range beside it. Orin AGX, JetPack 6.2, MAXN, GPU idle before the run (load 0, no other `trtexec` or CUDA process).

| Setup | Total per second | Each model, mean (ms) | Each model, worst (ms) | vs one alone |
|---|---|---|---|---|
| 1 model alone | 890.0 (884.5–890.2) | 1.12 (1.12–1.13) | 1.15 (1.14–1.15) | 1.00x |
| 2 models, 2 processes | 821.2 (816.6–824.6) | 2.43 (2.42–2.45) | 3.66 (3.65–3.66) | 0.92x |
| 2 models, 2 streams, 1 process | 1111.0 (1107.8–1231.5) | 1.80 (1.62–1.80) | 1.93 (1.93–1.97) | 1.25x (1.24–1.38x) |
| 4 models, 4 processes | 815.3 (813.1–817.2) | 4.91 (4.89–4.92) | 8.17 (8.16–8.19) | 0.92x |
| 4 models, 4 streams, 1 process | 1224.0 (1223.1–1228.2) | 3.26 (3.25–3.26) | 3.62 (3.58–3.65) | 1.38x |

The 2-stream row is not stable: two repeats landed at 1108–1111 and one at 1231. The 4-stream and both process
rows sat within 1% across repeats. For streams, `trtexec` itself warns that latencies may not be accurate
because inferences overlap, so read the throughput column first. Each process also starts its own
timed window, so the process rows may include start skew, which was not measured.

What the data supports: on this board, two or four processes both lose about 8% against one model alone, and
the worst latency in a process row is 1.5x to 1.7x the mean. Streams in one process gain 25–38% over one model
alone at 2 and 4 models, with the worst latency within about 1.2x of the mean. That fits processes taking
turns on the GPU and streams filling gaps that one model leaves, but the script does not profile the GPU, so
the cause is not isolated. Separate processes still buy isolation: one crash does not take down the others.

For comparison, the ticket for this lab quotes an Orin NX 16GB, JetPack 6.2 table: 2 processes 0.91x, 2 streams
1.11x, 4 processes 0.91x, 4 streams 0.96x. That is reported on an Orin NX 16GB, JetPack 6.2; not measured in this
repo. The process rows match here, and the stream rows do not: the AGX still gains at 4 streams.

Reading, not measured here: for lowest delay, a depth-1 leaky queue per stage and batch 1 keep a frame from
waiting behind older ones. Neither was run in this lab.

## Benchmarking on Jetson

Use `jetson-benchmarks.py` (see [course/jetson/](../course/jetson/)) to measure hardware-specific characteristics. The script auto-detects the Jetson model and runs memory bandwidth, kernel launch, and inference benchmarks.

### Expected Performance: Jetson vs Desktop

The desktop column is an RTX 3060 Laptop on PCIe 4.0 x8. "not measured" means no script in this repo produced the figure on that device; no figure from another device is kept. "datasheet" is the range of power-mode budgets in NVIDIA's Jetson Linux documentation, not measured system power.

| Benchmark | Desktop RTX 3060 Laptop | Orin AGX (MAXN) | Xavier NX | Nano |
|-----------|-------------------------|-----------------|-----------|------|
| Fused preprocess (640x480) | not measured: needs nanobind build | 1.79-1.81 ms (6 runs) | not measured | not measured |
| TensorRT YOLOv8 (FP16) | not measured: needs TensorRT image | not measured | not measured | not measured |
| TensorRT YOLOv8 (INT8) | not measured: needs TensorRT image | not measured | not measured | not measured |
| DLA YOLOv8 (INT8) | N/A | not measured | not measured | N/A |
| Full pipeline (30 FPS) | not measured: needs TensorRT image | not measured | not measured | not measured |
| Power-mode budget range | not measured: nvidia-smi power reading invalid on this laptop | 15-50W (datasheet, 64GB module) | 10-20W (datasheet) | 5-10W (datasheet) |
| Perf/watt (inferences/J) | not measured: needs TensorRT and power | not measured | not measured | not measured |

The Orin AGX fused preprocess figure is `benchmark_jetson.py`, "CUDA fused kernel" row, run six times: JetPack 6.2 (R36.4.3), MAXN, CUDA 12.6, kernel built for sm_87, mean of 100 iterations per run. It times the whole `fused_preprocess` call, host-to-device and device-to-host copies included. NumPy on the same board: 14.87-15.52 ms.

Nothing in the repo builds or times a YOLOv8 engine, a DLA engine or the full pipeline, so those cells stay "not measured" until a script exists. No Xavier NX or Nano board was available.

Key observations:
- Orin is slower than a desktop GPU in raw throughput but better in perf/watt (not re-measured against the RTX 3060 Laptop)
- DLA inference is expected to be slower than GPU but frees the GPU for other work and uses less power (not measured here)
- INT8 is expected to speed up over FP16, and the bandwidth savings matter more on Jetson (not measured here)
- Nano has 128 Maxwell cores and no DLA; whether it reaches real-time YOLOv8 rates is not measured here

## Build and Run

Jetson builds use a different base image and must run on ARM. There is no cross-compilation shortcut -- CUDA wheels built on x86 do not run on ARM Jetson.

### Building on Jetson Natively

```bash
# Using the Jetson Dockerfile
docker build -f course/jetson/Dockerfile.jetson -t edge-ai-performance-aware-course:jetson .
docker run -it --runtime nvidia -v $(pwd):/workspace edge-ai-performance-aware-course:jetson

# Inside the container
cd /workspace
```

### Running Benchmarks

```bash
# Detect hardware and run memory benchmarks
python3 course/jetson/jetson-benchmarks.py

# Run the unified memory demo (compare unified vs explicit on Jetson)
./build/unified-memory-demo

# Run the fused preprocessing kernel benchmark
python3 ai-cpp-l7/benchmark_gpu.py  # Same benchmark, different results on Jetson
```

### Verifying Power Mode

Always verify your power mode before benchmarking:

```bash
sudo nvpmodel --query          # Show current mode
tegrastats --interval 1000     # Monitor in real time
```

## Exercises

1. Run `unified-memory-demo` from [course/jetson/](../course/jetson/) on Jetson hardware (or Orin emulation). Compare the unified vs explicit results against the desktop numbers from [L7](../ai-cpp-l7/)'s `cuda_basics.cu`. Explain why the relative performance is inverted.

2. Take the fused preprocessing kernel from [L7](../ai-cpp-l7/) (`gpu_preprocess.cu`) and benchmark it on Jetson at three different power modes (MAXN, 30W, 15W). Plot throughput vs power draw. At which power mode does the kernel first fail to meet 30 FPS?

3. Modify the [L7](../ai-cpp-l7/) CUDA IPC demo to run on Jetson. Measure the IPC handle open time and compare against the desktop numbers. Why is the gap between IPC and copy-through-CPU much smaller on Jetson?

4. Wrap the fused preprocessing kernel in a CUDA Graph. Measure the per-frame overhead reduction compared to launching the kernel directly. Run at 30 FPS for 60 seconds and compare average frame times.

5. (Advanced) Build a TensorRT engine for a simple model (e.g., ResNet-18) targeting both GPU and DLA. Compare inference latency and power consumption. Use `tegrastats` to measure power draw during sustained inference on each accelerator.

6. (Advanced) Implement a multi-process pipeline on Jetson: Process A captures frames and does preprocessing (fused kernel), Process B runs inference (TensorRT on DLA), Process C does postprocessing (CPU). Use CUDA IPC (from [L7](../ai-cpp-l7/)) and POSIX shared memory (from [L3](../ai-cpp-l3/)) for inter-process communication. Monitor total system power with `tegrastats`.

7. **Read a placement log before trusting an offload.** Build the stock
   ResNet50 sample with `--useDLACore=0 --allowGPUFallback --verbose` and
   count `[DlaLayer]` against `[GpuLayer]`. You should see 121 against 2.
   Then build a model with attention or a normalisation stack the same way.
   How many layers land on GPU, how many `ForeignNode` subgraphs appear, and
   how close are you to the 16-per-core limit? The engine builds in both
   cases — that is the point of the exercise.

8. **Find your own dimension cliff.** Take a detector that offloads cleanly
   and raise the input resolution until layers start falling back. Where does
   it break, and does the break correspond to a tensor dimension crossing
   8192? Write the answer as an L17 verdict: the claim under test is "this
   model runs on DLA", and it is a claim about a model *and a resolution*.

## What You Learned

- Jetson's unified memory architecture eliminates the PCIe bottleneck that dominates desktop GPU optimization
- `cudaMallocManaged` is the preferred allocation strategy on Jetson *for buffers large enough to amortise its fixed cost* -- it gives zero-copy access from both CPU and GPU, and loses to an explicit pinned path below roughly 1M elements (L17's verdict)
- The L7 anti-patterns remain anti-patterns on Jetson, but the priority shifts: per-frame allocation and kernel launch overhead matter more than transfer elimination
- Power and thermal constraints replace PCIe bandwidth as the primary optimization target
- DLA offload, INT8 precision, and CUDA Graphs are high-impact optimizations specific to Jetson deployment
- `GPU_FALLBACK` means a DLA engine always builds, so the build log -- not the API -- is the first signal of whether anything actually offloaded: count `[DlaLayer]` against `[GpuLayer]` before budgeting the win
- Whether a model "runs on DLA" depends on its input resolution, not just its architecture: a tensor dimension over 8192 falls back, so the same detector can offload at one size and not another
- Accelerators are shared resources with small integer counts (2 DLA cores and 1 PVA on an Orin NX), not feature flags two components can each assume they own
- A measured "the offload is not worth it" is a deliverable; it ends the question in a way an unmeasured "we should try DLA" never does
- The board has more than two engines (GPU, DLA, VIC, OFA, NVENC/NVDEC, NVJPG, PVA), and most of them are a single shared unit -- an accelerator choice is a system-level claim, not a stage-level one
- Each engine gates on buffer layout: OFA needs block-linear, PVA needs pitch-linear, and a layout mismatch means unavailable rather than slow
- Pick the engine by what else is running: a 1080p resize is 41% faster on the GPU in isolation and 5% faster than VIC once six neighbours are loading the GPU (25% slower in one run of six), so the isolated benchmark overstates the GPU margin
- Check whether a vendor element is already zero-copy before writing a wrapper for it -- two such wrappers were cancelled on the measurement
- Always benchmark at your deployment power mode -- burst performance at MAXN does not predict steady-state behavior at 15W
- CUDA IPC remains useful on Jetson for process isolation, even though the performance benefit over copy-through-CPU is minimal

## Lesson Files

| File | Description |
|------|-------------|
| [README.md](README.md) | This lesson (Jetson GPU programming) |
| [engine_contention_bench.sh](engine_contention_bench.sh) | VIC vs GPU for one resize, swept against GPU load |
| [gpu_load.cu](gpu_load.cu) | The neighbour that loads the GPU for that sweep (host `nvcc`) |
| [fabric_contention_sweep.sh](fabric_contention_sweep.sh) | Copy p99 of an 8 MiB frame against N busy CPU threads, with the knee (host `g++`) |
| [fabric_victim.cpp](fabric_victim.cpp) | The victim and the loader threads for that sweep |
| [test_fabric_sweep.py](test_fabric_sweep.py) | Checks the sweep's table, p99, knee and idle-board refusal from fake samples |
| [memtype_sweep.cu](memtype_sweep.cu) | Pinned vs pageable copies, who moves the bytes, managed vs explicit round trip, five allocation kinds (host `nvcc`) |
| [test_memtype_sweep.py](test_memtype_sweep.py) | Checks the sweep source and README; builds and runs it only with `nvcc` and a GPU |
| [process_layout_bench.sh](process_layout_bench.sh) | One process with N streams vs N processes for N models, via `trtexec` |
| [test_process_layout.py](test_process_layout.py) | Slice test for the script's row format and ratio, from a captured `trtexec` log |
| [../ai-cpp-l7/cuda_basics.cu](../ai-cpp-l7/cuda_basics.cu) | CUDA fundamentals: grid-stride, unified vs explicit memory |
| [../ai-cpp-l7/gpu_preprocess.cu](../ai-cpp-l7/gpu_preprocess.cu) | Fused CUDA preprocessing kernel |
| [../ai-cpp-l7/gpu_preprocess_cpu.cpp](../ai-cpp-l7/gpu_preprocess_cpu.cpp) | CPU reference preprocessing implementation |
| [../ai-cpp-l7/cuda_ipc_producer.cu](../ai-cpp-l7/cuda_ipc_producer.cu) | CUDA IPC producer (shared with L7) |
| [../ai-cpp-l7/cuda_ipc_consumer.cu](../ai-cpp-l7/cuda_ipc_consumer.cu) | CUDA IPC consumer (shared with L7) |
| [../ai-cpp-l7/benchmark_gpu.py](../ai-cpp-l7/benchmark_gpu.py) | CPU vs GPU performance comparison |
| [../ai-cpp-l7/benchmark_cuda_ipc.py](../ai-cpp-l7/benchmark_cuda_ipc.py) | IPC vs CPU-mediated transfer benchmark |
| [../course/jetson/unified-memory-demo.cu](../course/jetson/unified-memory-demo.cu) | Unified vs explicit memory on Jetson |
| [../course/jetson/jetson-benchmarks.py](../course/jetson/jetson-benchmarks.py) | Jetson hardware detection and benchmarks |
| [../course/jetson/Dockerfile.jetson](../course/jetson/Dockerfile.jetson) | Jetson build environment (JetPack 6, L4T) |
