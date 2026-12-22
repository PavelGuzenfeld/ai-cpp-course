"""Slice tests for the tagged fault lines and the table built from them.

Fixture text only: no board, no timing. The expected cells are exact
arithmetic on the fixture numbers, and n/a must survive to the table.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fault_table import fault_cells, render_fault_table  # noqa: E402

THP_LINE = "THP_SYSTEM enabled=always anon_huge_kb=4096"


def run_line(bytes_=1048576, mode="cold", page_bytes=4096, first_minflt="256",
             first_ns="262144", second_ns="25600", after_kb="0"):
    return (
        f"PREFAULT_FAULT bytes={bytes_} mode={mode} repeat=0 page_bytes={page_bytes} "
        f"first_minflt={first_minflt} first_majflt=0 first_ns={first_ns} "
        f"second_minflt=0 second_majflt=0 second_ns={second_ns} "
        f"anon_huge_before_kb=0 anon_huge_after_kb={after_kb}"
    )


def only_row(*lines):
    rows = fault_cells("\n".join(lines))
    assert len(rows) == 1
    return rows[0]


class TestCellsAreExactArithmeticOnTheFixture:
    def test_first_touch_ns_per_page_is_first_ns_over_pages(self):
        assert only_row(run_line())["first ns/page"] == "1024.0"

    def test_second_touch_ns_per_page_is_second_ns_over_pages(self):
        assert only_row(run_line())["second ns/page"] == "100.0"

    def test_page_size_comes_from_the_line_not_from_the_host(self):
        row = only_row(run_line(page_bytes=65536, first_ns="16384"))
        assert row["first ns/page"] == "1024.0"

    def test_fault_counts_and_huge_kb_are_copied_verbatim(self):
        row = only_row(run_line(after_kb="34816"))
        assert (row["first minflt"], row["second minflt"], row["AnonHugePages kB"]) == (
            "256", "0", "34816")

    def test_region_cell_names_the_size_and_mode(self):
        row = only_row(run_line())
        assert (row["region"], row["mode"]) == ("1 MiB", "cold")


class TestRepeatsBecomeASpan:
    def test_two_repeats_print_min_dash_max(self):
        row = only_row(run_line(first_ns="256000"), run_line(first_ns="512000"))
        assert row["first ns/page"] == "1000.0-2000.0"

    def test_equal_repeats_print_one_number(self):
        row = only_row(run_line(first_minflt="16"), run_line(first_minflt="16"))
        assert row["first minflt"] == "16"

    def test_sizes_and_modes_get_their_own_rows_in_order_seen(self):
        text = "\n".join([run_line(65536), run_line(65536, mode="populate"), run_line(1048576)])
        assert [(r["region"], r["mode"]) for r in fault_cells(text)] == [
            ("64 KiB", "cold"), ("64 KiB", "populate"), ("1 MiB", "cold")]


class TestUnavailableValuesStayUnavailable:
    def test_na_fault_count_prints_na(self):
        assert only_row(run_line(first_minflt="n/a"))["first minflt"] == "n/a"

    def test_na_time_prints_na_ns_per_page(self):
        assert only_row(run_line(first_ns="n/a"))["first ns/page"] == "n/a"

    def test_na_in_one_repeat_makes_the_whole_span_na(self):
        row = only_row(run_line(after_kb="0"), run_line(after_kb="n/a"))
        assert row["AnonHugePages kB"] == "n/a"

    def test_non_numeric_value_is_rejected_not_printed(self):
        with pytest.raises(ValueError):
            fault_cells(run_line(first_minflt="lots"))

    def test_line_missing_a_field_is_rejected(self):
        with pytest.raises(ValueError):
            fault_cells("PREFAULT_FAULT bytes=4096 mode=cold")


class TestThpSystemLine:
    def test_table_text_shows_mode_and_system_anon_huge_pages(self):
        text = render_fault_table(THP_LINE + "\n" + run_line())
        assert "THP enabled: always, system AnonHugePages: 4096 kB" in text

    def test_missing_thp_line_prints_na_for_both(self):
        assert "THP enabled: n/a, system AnonHugePages: n/a" in render_fault_table(run_line())

    def test_na_system_value_prints_na(self):
        text = render_fault_table("THP_SYSTEM enabled=n/a anon_huge_kb=n/a\n" + run_line())
        assert "THP enabled: n/a, system AnonHugePages: n/a" in text


class TestOtherOutputIsIgnored:
    def test_untagged_lines_do_not_make_rows(self):
        assert fault_cells("crossing  12.00\nanon 64 KiB cold 1.0") == []

    def test_tagged_line_among_noise_still_makes_its_row(self):
        assert len(fault_cells("crossing  12.00\n-----\n" + run_line() + "\nfile 64 KiB cold 1")) == 1

    def test_table_header_names_every_column(self):
        header = render_fault_table(run_line()).splitlines()[0]
        for column in ("region", "mode", "first minflt", "first majflt", "first ns/page",
                       "second minflt", "second ns/page", "AnonHugePages kB"):
            assert column in header
