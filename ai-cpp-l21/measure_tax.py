"""Fills the tax table in machine_model.md, and the FFI-crossing row that
cannot be measured from C++ alone."""

import os
import tempfile
import time
from dataclasses import dataclass

from fault_table import render_fault_table, size_label as _size_label

try:
    import tax_bench as tb
except ImportError:
    print("tax_bench module not built. colcon build --packages-select nanobind-l21")
    raise SystemExit(1)


def _median_ns(fn, repeats=5):
    return sorted(fn() for _ in range(repeats))[repeats // 2]


def ffi_crossing_ns(items=200_000):
    """Per-item cost one-call-per-item minus per-item cost one-call-per-batch.

    Both loops do the same total work on the C++ side, so the difference is
    the boundary itself. Measured from Python because the caller is the half
    that pays.
    """
    noop = tb.noop
    t0 = time.perf_counter_ns()
    for _ in range(items):
        noop()
    per_call = (time.perf_counter_ns() - t0) / items

    t0 = time.perf_counter_ns()
    tb.noop_batch(items)
    per_batched = (time.perf_counter_ns() - t0) / items

    return per_call, per_batched


def python_loop_floor_ns(items=200_000):
    """The empty Python loop, so the crossing number is not quietly claiming
    the interpreter's own per-iteration cost."""
    t0 = time.perf_counter_ns()
    for _ in range(items):
        pass
    return (time.perf_counter_ns() - t0) / items


ANON_MODES = ("cold", "populate", "touch", "willneed")
FILE_MODES = ("cold", "warm", "populate", "willneed", "readahead")
PAGE_BYTES = os.sysconf("SC_PAGE_SIZE")


@dataclass(frozen=True)
class PrefaultRow:
    label: str
    touched_bytes: int
    warm_ns_min: float
    warm_ns_max: float
    touch_ns_min: float
    touch_ns_max: float
    resident_pages: int

    @property
    def pages(self):
        return self.touched_bytes // PAGE_BYTES


def _row(label, samples):
    warm = [s[0] for s in samples]
    touch = [s[1] for s in samples]
    return PrefaultRow(
        label=label,
        touched_bytes=samples[0][2],
        warm_ns_min=min(warm),
        warm_ns_max=max(warm),
        touch_ns_min=min(touch),
        touch_ns_max=max(touch),
        resident_pages=samples[0][3],
    )


HINT_MODES = ("willneed", "readahead")
LEAD_TIMES_MS = (0, 1, 5, 20, 50, 100, 250)


FAULT_SIZES = (64 * 1024, 1024 * 1024, 64 * 1024 * 1024)
FAULT_REPEATS = 5
FAULT_MODES = ("cold", "populate")


def fault_report_text(sizes=None, repeats=None):
    sizes = FAULT_SIZES if sizes is None else sizes
    repeats = FAULT_REPEATS if repeats is None else repeats
    lines = [
        tb.fault_probe_line(nbytes, mode, repeat)
        for nbytes in sizes
        for mode in FAULT_MODES
        for repeat in range(repeats)
    ]
    return "\n".join(lines + [tb.thp_system_line()])


def prefault_rows(sizes=FAULT_SIZES, repeats=3, directory=None,
                  lead_times_ms=LEAD_TIMES_MS, file_modes=FILE_MODES):
    """First touch of a fresh region per size, one row per warm-up mode.

    File rows write the file and drop only its own pages with
    POSIX_FADV_DONTNEED; no system cache is dropped. The willneed and
    readahead modes get one row per lead time: the sleep between the hint and
    the touch.
    """
    rows = []
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = os.path.join(tmp, "prefault.bin")
        for nbytes in sizes:
            for mode in ANON_MODES:
                samples = [tb.anon_first_touch(nbytes, mode) for _ in range(repeats)]
                rows.append(_row(f"anon {_size_label(nbytes)} {mode}", samples))
            for mode in file_modes:
                leads = lead_times_ms if mode in HINT_MODES else (0,)
                for lead in leads:
                    samples = [tb.file_first_touch(path, nbytes, mode, lead)
                               for _ in range(repeats)]
                    suffix = f" lead {lead} ms" if mode in HINT_MODES else ""
                    rows.append(_row(f"file {_size_label(nbytes)} {mode}{suffix}", samples))
    return rows


def print_prefault_table(rows):
    print(f"{'first touch':<34} {'warm-up ms':>17} {'touch ms':>17} "
          f"{'ns/page':>9} {'resident':>10}")
    print("-" * 91)
    for r in rows:
        warm = f"{r.warm_ns_min / 1e6:.3f}-{r.warm_ns_max / 1e6:.3f}"
        touch = f"{r.touch_ns_min / 1e6:.3f}-{r.touch_ns_max / 1e6:.3f}"
        print(f"{r.label:<34} {warm:>17} {touch:>17} "
              f"{r.touch_ns_min / r.pages:>9.1f} {r.resident_pages:>5}/{r.pages:<4}")


def main():
    rows = [
        ("syscall floor (getpid)", lambda: tb.syscall_floor_ns()),
        ("clock_gettime, vDSO", lambda: tb.clock_gettime_vdso_ns()),
        ("clock_gettime, forced syscall", lambda: tb.clock_gettime_syscall_ns()),
        ("malloc+free, 64 B", lambda: tb.malloc_small_ns()),
        ("malloc+free+fault, 1 MiB", lambda: tb.malloc_page_faulted_ns()),
        ("mutex lock+unlock, uncontended", lambda: tb.mutex_uncontended_ns()),
        ("pipe round trip, 1 B", lambda: tb.pipe_roundtrip_ns()),
        ("socketpair round trip, 1 B", lambda: tb.socketpair_roundtrip_ns()),
    ]

    print(f"{'crossing':<34} {'ns':>12}")
    print("-" * 48)
    for label, fn in rows:
        print(f"{label:<34} {_median_ns(fn):>12.2f}")

    per_call, per_batched = ffi_crossing_ns()
    loop_floor = python_loop_floor_ns()
    print(f"{'nanobind call, one per item':<34} {per_call:>12.2f}")
    print(f"{'nanobind call, one per batch':<34} {per_batched:>12.4f}")
    print(f"{'(empty Python loop, per iter)':<34} {loop_floor:>12.2f}")
    print()
    print(f"crossing cost = {per_call - per_batched:.1f} ns/item, of which "
          f"{loop_floor:.1f} ns is the Python loop itself")
    print(f"batching {200_000} items into one call removes "
          f"{(per_call - per_batched) / per_call * 100:.1f}% of the per-item cost")
    print()
    print_prefault_table(prefault_rows())
    print()
    report = fault_report_text()
    print(report)
    print()
    print(render_fault_table(report))


if __name__ == "__main__":
    main()
