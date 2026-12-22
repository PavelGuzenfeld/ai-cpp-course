"""Unit tests for L21 step 1.8: the tax table.

These assert the *orderings* the lesson teaches, not absolute nanosecond
values -- absolute values are per-machine and are the student's to measure.
Each margin below is deliberately loose because the quantity is a timing on a
shared runner; the ordering is what the lesson claims, and an ordering that
inverts is a real finding rather than jitter.
"""

import os
import re
import sys
from pathlib import Path

import pytest  # noqa: E402

tax_bench = pytest.importorskip(
    "tax_bench", reason="compiled module not built; colcon build --packages-select nanobind-l21"
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fault_table import fault_cells, parse_runs, parse_thp  # noqa: E402
from measure_tax import (  # noqa: E402
    FAULT_SIZES,
    ffi_crossing_ns,
    prefault_rows,
    python_loop_floor_ns,
)


class TestEveryTaxIsPositiveAndFinite:
    """A crossing that measures as free means the loop was optimised away."""

    @pytest.mark.parametrize(
        "name",
        [
            "syscall_floor_ns",
            "clock_gettime_vdso_ns",
            "clock_gettime_syscall_ns",
            "malloc_small_ns",
            "mutex_uncontended_ns",
        ],
    )
    def test_crossing_costs_more_than_zero(self, name):
        value = getattr(tax_bench, name)(20000)
        assert value > 0.0

    def test_pipe_round_trip_did_not_error(self):
        # roundtrip_ns returns -1.0 on a failed read/write rather than raising.
        assert tax_bench.pipe_roundtrip_ns(2000) > 0.0

    def test_socketpair_round_trip_did_not_error(self):
        assert tax_bench.socketpair_roundtrip_ns(2000) > 0.0


class TestTheVdsoIsWhyTimersAreNotSyscalls:
    def test_vdso_clock_read_is_cheaper_than_the_forced_syscall(self):
        # Measured 11x on x86-64 and 7x on an Orin NX. Asserting only 2x:
        # the claim is that the vDSO removes the kernel transition, and a
        # machine where it buys less than 2x would be genuinely surprising.
        vdso = tax_bench.clock_gettime_vdso_ns(100000)
        forced = tax_bench.clock_gettime_syscall_ns(100000)
        assert vdso * 2 < forced


class TestFaultingPagesInIsTheHiddenCostOfAllocation:
    def test_allocating_and_touching_a_megabyte_costs_more_than_a_small_malloc(self):
        small = tax_bench.malloc_small_ns(100000)
        faulted = tax_bench.malloc_page_faulted_ns(500, 1 << 20)
        assert faulted > small * 10


class TestCrossingLessOftenIsTheWholePoint:
    def test_one_call_per_item_costs_far_more_per_item_than_one_call_per_batch(self):
        # The lesson's central claim for step 1.8. Measured 55x on x86-64 and
        # 83x on an Orin NX; asserting 10x leaves room for a slow shared
        # runner without letting a genuine regression through.
        per_call, per_batched = ffi_crossing_ns(items=50_000)
        assert per_call > per_batched * 10

    def test_the_crossing_costs_more_than_the_python_loop_that_drives_it(self):
        # If this inverts, the "crossing cost" being reported is really the
        # interpreter's own per-iteration cost and the row is meaningless.
        per_call, per_batched = ffi_crossing_ns(items=50_000)
        crossing = per_call - per_batched
        assert crossing > python_loop_floor_ns(items=50_000) * 0.25


PAGE = os.sysconf("SC_PAGE_SIZE")
SMALL = 64 * 1024


class TestPrefaultRowsAreProduced:
    EXPECTED_LABELS = {
        f"anon 64 KiB {mode}" for mode in ("cold", "populate", "touch", "willneed")
    } | {
        f"file 64 KiB {mode}" for mode in ("cold", "warm", "populate")
    } | {
        f"file 64 KiB {mode} lead {lead} ms"
        for mode in ("willneed", "readahead")
        for lead in (0, 1)
    }

    def test_harness_emits_one_row_per_anon_and_file_mode_and_lead_time(self, tmp_path):
        rows = prefault_rows(sizes=(SMALL,), repeats=1, directory=tmp_path, lead_times_ms=(0, 1))
        assert {row.label for row in rows} == self.EXPECTED_LABELS

    def test_every_row_touched_exactly_the_requested_bytes(self, tmp_path):
        rows = prefault_rows(sizes=(SMALL,), repeats=1, directory=tmp_path, lead_times_ms=(0, 1))
        assert {row.touched_bytes for row in rows} == {SMALL}

    def test_repeats_give_a_min_and_a_max_per_row(self, tmp_path):
        rows = prefault_rows(sizes=(SMALL,), repeats=3, directory=tmp_path, lead_times_ms=(0, 1))
        assert all(row.touch_ns_min <= row.touch_ns_max for row in rows)

    def test_negative_lead_time_is_rejected(self, tmp_path):
        with pytest.raises(ValueError):
            prefault_rows(sizes=(SMALL,), repeats=1, directory=tmp_path, lead_times_ms=(-1,))

    def test_unknown_file_mode_is_rejected(self, tmp_path):
        with pytest.raises(ValueError):
            prefault_rows(sizes=(SMALL,), repeats=1, directory=tmp_path, file_modes=("mlock",))


class TestAnonymousWarmUpPaths:
    @pytest.mark.parametrize("mode", ["cold", "populate", "touch", "willneed"])
    def test_mode_runs_and_returns_the_touched_bytes(self, mode):
        _, _, touched, _ = tax_bench.anon_first_touch(SMALL, mode)
        assert touched == SMALL

    def test_cold_region_has_no_resident_pages_before_the_first_touch(self):
        _, _, _, resident = tax_bench.anon_first_touch(SMALL, "cold")
        assert resident == 0

    @pytest.mark.parametrize("mode", ["populate", "touch"])
    def test_populate_and_touch_make_every_page_resident(self, mode):
        _, _, _, resident = tax_bench.anon_first_touch(SMALL, mode)
        assert resident == SMALL // PAGE

    def test_unknown_mode_is_rejected(self):
        with pytest.raises(ValueError):
            tax_bench.anon_first_touch(SMALL, "mlock")


class TestFileWarmUpPaths:
    @pytest.mark.parametrize("mode", ["cold", "warm", "populate", "willneed", "readahead"])
    def test_mode_runs_and_returns_the_touched_bytes(self, tmp_path, mode):
        _, _, touched, _ = tax_bench.file_first_touch(str(tmp_path / "f"), SMALL, mode)
        assert touched == SMALL

    def test_warm_file_has_every_page_resident_before_the_touch(self, tmp_path):
        _, _, _, resident = tax_bench.file_first_touch(str(tmp_path / "f"), SMALL, "warm")
        assert resident == SMALL // PAGE

    def test_unknown_mode_is_rejected(self, tmp_path):
        with pytest.raises(ValueError):
            tax_bench.file_first_touch(str(tmp_path / "f"), SMALL, "mlock")

    @pytest.mark.parametrize("mode", ["willneed", "readahead"])
    def test_hint_followed_by_a_long_lead_leaves_every_page_resident(self, tmp_path, mode):
        _, _, _, resident = tax_bench.file_first_touch(str(tmp_path / "f"), SMALL, mode, 500)
        assert resident == SMALL // PAGE

    def test_negative_lead_is_rejected(self, tmp_path):
        with pytest.raises(ValueError):
            tax_bench.file_first_touch(str(tmp_path / "f"), SMALL, "willneed", -1)


class TestPrintedTablePrecision:
    CROSSING_ROW = re.compile(r"^(?P<label>\S.*?)\s+\d+\.(?P<decimals>\d+)$")

    def test_crossing_rows_print_two_decimals_so_24_and_26_ns_differ(self, monkeypatch, capsys):
        import measure_tax

        monkeypatch.setattr(measure_tax, "prefault_rows", lambda: [])
        measure_tax.main()
        rows = {}
        for line in capsys.readouterr().out.splitlines():
            match = self.CROSSING_ROW.match(line)
            if match:
                rows[match["label"]] = match["decimals"]
        assert len(rows["mutex lock+unlock, uncontended"]) == 2
        assert len(rows["syscall floor (getpid)"]) == 2


class TestFaultProbeLines:
    def test_probe_line_parses_to_one_run_of_the_requested_size_and_mode(self):
        (run,) = parse_runs(tax_bench.fault_probe_line(SMALL, "cold", 0))
        assert (run.bytes, run.mode, run.page_bytes) == (SMALL, "cold", PAGE)

    @pytest.mark.parametrize("mode", ["cold", "populate"])
    def test_probe_line_makes_a_table_row_for_each_mode(self, mode):
        rows = fault_cells(tax_bench.fault_probe_line(SMALL, mode, 0))
        assert [row["mode"] for row in rows] == [mode]

    def test_probe_rejects_a_mode_it_does_not_measure(self):
        with pytest.raises(ValueError):
            tax_bench.fault_probe_line(SMALL, "willneed", 0)

    def test_thp_line_reports_a_known_mode_or_na(self):
        thp = parse_thp(tax_bench.thp_system_line())
        assert thp["enabled"] in {"always", "madvise", "never", "n/a"}


class TestFaultReportInTheDriver:
    def test_sizes_cover_64_kib_1_mib_and_64_mib(self):
        assert set(FAULT_SIZES) == {64 * 1024, 1 << 20, 64 << 20}

    def test_prefault_rows_default_to_the_same_sizes(self):
        import inspect

        assert inspect.signature(prefault_rows).parameters["sizes"].default == FAULT_SIZES

    def test_main_prints_tagged_lines_then_the_table(self, monkeypatch, capsys):
        import measure_tax

        monkeypatch.setattr(measure_tax, "prefault_rows", lambda: [])
        monkeypatch.setattr(measure_tax, "FAULT_SIZES", (SMALL,))
        monkeypatch.setattr(measure_tax, "FAULT_REPEATS", 2)
        measure_tax.main()
        out = capsys.readouterr().out
        assert out.count("PREFAULT_FAULT bytes=65536") == 4
        assert "THP_SYSTEM enabled=" in out
        assert "AnonHugePages kB" in out
