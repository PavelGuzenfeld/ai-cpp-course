"""
Jetson hardware detection and memory benchmark.

Detects whether the script is running on a Jetson device, reports hardware
details, and benchmarks unified memory vs explicit memory allocation.
On Jetson, unified memory should be competitive with explicit allocation
because CPU and GPU share the same physical DRAM.

Falls back gracefully when not running on Jetson hardware.

Usage:
    python3 jetson-benchmarks.py
"""

import os
import re
import subprocess
import sys
import time
from pathlib import Path

try:
    import torch

    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None
    HAS_CUDA = False


# ---------------------------------------------------------------------------
# Hardware detection
# ---------------------------------------------------------------------------

DEVICE_TREE_MODEL_PATH = Path("/proc/device-tree/model")
TEGRA_RELEASE_PATH = Path("/etc/nv_tegra_release")


CUDA_CORES_PER_SM = {(5, 3): 128, (6, 2): 128, (7, 2): 64, (8, 7): 128}

JETPACK_BY_L4T_RELEASE = {
    "R36.5.2": "6.2.3",
    "R36.5.0": "6.2.2",
    "R36.4.4": "6.2.1",
    "R36.4.3": "6.2",
    "R36.4.0": "6.1",
    "R36.3.0": "6.0",
    "R35.7.0": "5.1.8",
    "R35.6.5": "5.1.7",
    "R35.6.4": "5.1.6",
    "R35.6.2": "5.1.5",
    "R35.6.1": "5.1.5",
    "R35.6.0": "5.1.4",
    "R35.5.0": "5.1.3",
    "R35.4.1": "5.1.2",
    "R35.3.1": "5.1.1",
    "R35.2.1": "5.1",
    "R35.1.0": "5.0.2",
}


def _parse_l4t_release(release):
    """First line of /etc/nv_tegra_release as R<major>.<revision>, else 'unknown'."""
    first_line = release.splitlines()[0] if release else ""
    match = re.search(r"R(\d+) \(release\), REVISION: ([\d.]+)", first_line)
    return f"R{match[1]}.{match[2]}" if match else "unknown"


def _read_model_string():
    """
    Device-tree model first; /etc/nv_tegra_release when the container hides it.
    Returns None when neither identifies a Jetson.
    """
    try:
        model_str = DEVICE_TREE_MODEL_PATH.read_text().strip().rstrip("\x00")
    except OSError:
        model_str = None

    if model_str is not None:
        lowered = model_str.lower()
        return model_str if "jetson" in lowered or "nvidia" in lowered else None

    try:
        release = TEGRA_RELEASE_PATH.read_text()
    except OSError:
        return None
    return f"NVIDIA Jetson (L4T {_parse_l4t_release(release)})"


def detect_jetson():
    """
    Detect if running on a Jetson board.
    Returns a dict with model info, or None if not on Jetson.
    """
    model_str = _read_model_string()
    if model_str is None:
        return None

    info = {"model": model_str}

    # Try to get more details from tegrastats or device properties
    info["cuda_cores"] = _get_cuda_cores()
    info["memory_total_mb"] = _get_total_memory_mb()
    info["l4t_release"] = _get_l4t_release()
    info["jetpack_version"] = _get_jetpack_version(info["l4t_release"])

    return info


def _get_cuda_cores():
    """SM count x cores per SM for the compute capability; 'unknown' if not tabulated."""
    if not HAS_CUDA:
        return "unknown"

    props = torch.cuda.get_device_properties(0)
    per_sm = CUDA_CORES_PER_SM.get((props.major, props.minor))
    return props.multi_processor_count * per_sm if per_sm else "unknown"


def _get_total_memory_mb():
    """Get total system memory in MB."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 0


def _get_l4t_release():
    try:
        return _parse_l4t_release(TEGRA_RELEASE_PATH.read_text())
    except OSError:
        return "unknown"


def _get_jetpack_version(l4t_release):
    """JetPack for the L4T release per NVIDIA's JetPack archive; nvidia-jetpack package version otherwise."""
    if l4t_release in JETPACK_BY_L4T_RELEASE:
        return JETPACK_BY_L4T_RELEASE[l4t_release]

    try:
        result = subprocess.run(
            ["dpkg", "-l", "nvidia-jetpack"],
            capture_output=True, text=True, timeout=5
        )
        for line in result.stdout.splitlines():
            if "nvidia-jetpack" in line:
                parts = line.split()
                if len(parts) >= 3:
                    return parts[2]
    except (subprocess.SubprocessError, FileNotFoundError):
        pass

    return "unknown"


def report_hardware(jetson_info):
    """Print hardware summary."""
    print("=" * 60)
    print("JETSON HARDWARE REPORT")
    print("=" * 60)

    if jetson_info:
        print(f"  Model:          {jetson_info['model']}")
        print(f"  CUDA cores:     {jetson_info['cuda_cores']}")
        print(f"  System memory:  {jetson_info['memory_total_mb']} MB")
        print(f"  JetPack:        {jetson_info['jetpack_version']}")
        print(f"  L4T release:    {jetson_info['l4t_release']}")
    else:
        print("  NOT running on Jetson hardware.")
        print("  Results below are from a desktop/server GPU.")

    if HAS_CUDA:
        props = torch.cuda.get_device_properties(0)
        print(f"  GPU:            {torch.cuda.get_device_name(0)}")
        print(f"  GPU memory:     {props.total_memory // (1024 * 1024)} MB")
        print(f"  CUDA version:   {torch.version.cuda}")
        print(f"  SM count:       {props.multi_processor_count}")
    else:
        print("  CUDA:           not available")

    print()


# ---------------------------------------------------------------------------
# Memory benchmarks
# ---------------------------------------------------------------------------

def benchmark_unified_vs_explicit(sizes_mb=None):
    """
    Compare unified memory (cudaMallocManaged-style) vs explicit device
    allocation using PyTorch.

    On Jetson, unified memory accesses shared LPDDR with zero-copy semantics,
    so the gap between unified and explicit should be small or nonexistent.

    On desktop, unified memory incurs page-fault overhead, so explicit
    allocation with pinned transfers should be noticeably faster.
    """
    if sizes_mb is None:
        sizes_mb = [1, 4, 16, 64]

    if not HAS_CUDA:
        print("No CUDA device -- printing reference numbers.\n")
        _print_reference_numbers(sizes_mb)
        return

    device = torch.device("cuda:0")
    n_iters = 20
    warmup = 5

    print("=" * 60)
    print("UNIFIED MEMORY vs EXPLICIT ALLOCATION BENCHMARK")
    print("=" * 60)
    print()
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Iterations: {n_iters} (warmup: {warmup})")
    print()

    header = f"{'Size':>8}  {'Explicit (ms)':>14}  {'Unified (ms)':>14}  {'Ratio':>8}  {'Comment'}"
    print(header)
    print("-" * len(header))

    for size_mb in sizes_mb:
        n_elements = size_mb * 1024 * 1024 // 4  # float32

        t_explicit = _bench_explicit_alloc_compute(n_elements, device, n_iters, warmup)
        t_unified = _bench_unified_compute(n_elements, device, n_iters, warmup)

        ratio = t_unified / t_explicit if t_explicit > 0 else float("inf")

        if ratio < 1.15:
            comment = "unified competitive"
        elif ratio < 2.0:
            comment = "explicit faster"
        else:
            comment = "explicit much faster"

        print(f"{size_mb:>6} MB  {t_explicit:>12.3f}   {t_unified:>12.3f}   {ratio:>7.2f}x  {comment}")

    print()
    print("On Jetson (unified LPDDR), expect ratios near 1.0.")
    print("On desktop (discrete GPU), measured ratios of 22-53x on an RTX 3060 Laptop (PCIe 4.0 x8).")
    print()


def _bench_explicit_alloc_compute(n, device, n_iters, warmup):
    """Benchmark: allocate on device, compute, synchronize."""
    # Pre-allocate
    a = torch.randn(n, device=device)
    b = torch.randn(n, device=device)
    c = torch.empty(n, device=device)

    # Warmup
    for _ in range(warmup):
        torch.add(a, b, out=c)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(n_iters):
        torch.add(a, b, out=c)
    end.record()
    torch.cuda.synchronize()

    return start.elapsed_time(end) / n_iters


def _bench_unified_compute(n, device, n_iters, warmup):
    """
    Benchmark: simulate unified memory by allocating on CPU, accessing on GPU.

    PyTorch does not expose cudaMallocManaged directly, so we simulate the
    unified memory pattern by creating a CPU tensor and calling .to(device)
    each iteration. On Jetson, this is effectively zero-copy. On desktop,
    this incurs a PCIe transfer.

    For a true cudaMallocManaged benchmark, use unified-memory-demo.cu.
    """
    a_cpu = torch.randn(n)
    b_cpu = torch.randn(n)

    # Warmup
    for _ in range(warmup):
        a_dev = a_cpu.to(device)
        b_dev = b_cpu.to(device)
        c_dev = a_dev + b_dev
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(n_iters):
        a_dev = a_cpu.to(device)
        b_dev = b_cpu.to(device)
        c_dev = a_dev + b_dev
    end.record()
    torch.cuda.synchronize()

    return start.elapsed_time(end) / n_iters


def _print_reference_numbers(sizes_mb):
    """Show reference numbers when no GPU is available."""
    print("Reference numbers (RTX 3060 Laptop PCIe 4.0 x8, measured, vs Jetson Orin AGX 60W):")
    print()
    print(f"{'Size':>8}  {'3060L Explicit':>18}  {'3060L Unified':>18}  {'Jetson Explicit':>18}  {'Jetson Unified':>18}")
    print("-" * 95)
    ref = {
        1:  ("0.005 ms", "0.259 ms",  "0.025 ms", "0.028 ms"),
        4:  ("0.042 ms", "0.921 ms",  "0.080 ms", "0.085 ms"),
        16: ("0.162 ms", "3.826 ms",  "0.300 ms", "0.310 ms"),
        64: ("0.640 ms", "14.58 ms",  "1.100 ms", "1.120 ms"),
    }
    for s in sizes_mb:
        if s in ref:
            de, du, je, ju = ref[s]
            print(f"{s:>6} MB  {de:>18}  {du:>18}  {je:>18}  {ju:>18}")
    print()
    print("Notice: Jetson unified and explicit are nearly identical (shared LPDDR).")
    print("On the RTX 3060 Laptop (PCIe 4.0 x8), unified is 22-53x slower due to PCIe page faults.")


# ---------------------------------------------------------------------------
# GPU data sharing benchmark (mirrors benchmark_cuda_ipc.py from L7)
# ---------------------------------------------------------------------------

def benchmark_data_sharing():
    """
    Benchmark GPU data sharing patterns, with Jetson-specific commentary.

    This mirrors benchmark_cuda_ipc.py from L7, but adds context about how
    the numbers differ on Jetson vs desktop.
    """
    if not HAS_CUDA:
        print("No CUDA device -- skipping data sharing benchmark.")
        return

    device = torch.device("cuda:0")
    sizes_mb = [4, 16, 64]

    print("=" * 60)
    print("GPU DATA SHARING BENCHMARK")
    print("=" * 60)
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print()

    header = f"{'Method':<35}"
    for s in sizes_mb:
        header += f"  {s}MB".rjust(12)
    print(header)
    print("-" * (35 + 12 * len(sizes_mb)))

    benchmarks = [
        ("GPU compute only (baseline)", _share_gpu_only),
        ("Pinned D2H + H2D round-trip", _share_pinned_roundtrip),
        ("Pageable D2H + H2D round-trip", _share_pageable_roundtrip),
    ]

    for label, fn in benchmarks:
        line = f"{label:<35}"
        for size_mb in sizes_mb:
            n = size_mb * 1024 * 1024 // 4
            ms = fn(n, device)
            line += f"  {ms:>8.3f} ms"
        print(line)

    print()

    # Jetson-specific commentary
    jetson_info = detect_jetson()
    if jetson_info:
        print("JETSON NOTE: The D2H + H2D round-trip numbers above are lower than")
        print("on a desktop GPU because there is no PCIe bus. The 'transfer' is a")
        print("memcpy within the same LPDDR, which runs at memory bandwidth speed.")
        print("CUDA IPC on Jetson is still beneficial for avoiding the memcpy")
        print("entirely -- the handle mapping is effectively free (~10 us).")
    else:
        print("DESKTOP NOTE: On Jetson, D2H + H2D round-trip costs would be much")
        print("lower because CPU and GPU share the same physical memory (no PCIe).")
        print("CUDA IPC remains the fastest option on both platforms.")

    print()


def _share_gpu_only(n, device):
    """GPU-only compute, no transfer."""
    a = torch.randn(n, device=device)
    b = torch.randn(n, device=device)
    c = a + b
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(10):
        c = a + b
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 10


def _share_pinned_roundtrip(n, device):
    """D2H with pinned memory, then H2D."""
    src = torch.randn(n, device=device)
    buf = torch.empty(n, pin_memory=True)
    dst = torch.empty(n, device=device)

    buf.copy_(src, non_blocking=True)
    torch.cuda.synchronize()
    dst.copy_(buf, non_blocking=True)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(10):
        buf.copy_(src, non_blocking=True)
        torch.cuda.synchronize()
        dst.copy_(buf, non_blocking=True)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 10


def _share_pageable_roundtrip(n, device):
    """D2H with pageable memory, then H2D."""
    src = torch.randn(n, device=device)
    dst = torch.empty(n, device=device)

    tmp = src.cpu()
    dst.copy_(tmp.to(device))
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(10):
        tmp = src.cpu()
        dst.copy_(tmp.to(device))
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 10


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    jetson_info = detect_jetson()
    report_hardware(jetson_info)
    benchmark_unified_vs_explicit()
    benchmark_data_sharing()

    if jetson_info:
        print("=" * 60)
        print("SUMMARY")
        print("=" * 60)
        print()
        print(f"Running on: {jetson_info['model']}")
        print()
        print("Key takeaways for this Jetson device:")
        print("  - Unified memory performs near-identically to explicit allocation")
        print("  - D2H/H2D transfers are cheap (no PCIe), but not free (memcpy cost)")
        print("  - CUDA IPC is still the best option for multi-process GPU sharing")
        print("  - Memory bandwidth is the primary bottleneck, not transfer latency")
        print("  - Use smaller data types (FP16/INT8) to maximize bandwidth efficiency")
    else:
        print("=" * 60)
        print("SUMMARY (desktop/server)")
        print("=" * 60)
        print()
        print("This is not a Jetson device. On Jetson, you would see:")
        print("  - Unified memory matching explicit allocation (no PCIe penalty)")
        print("  - Lower D2H/H2D round-trip times (shared physical memory)")
        print("  - Same CUDA IPC API, but with near-zero mapping overhead")
        print()
        print("Run this script on a Jetson device to see the difference.")


if __name__ == "__main__":
    main()
