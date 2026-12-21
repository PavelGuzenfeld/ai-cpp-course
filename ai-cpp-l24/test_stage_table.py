"""Lesson 24 stage table through its CLI. Fixture logs only: no board, no timing thresholds."""

import subprocess
import sys
from pathlib import Path

LESSON = Path(__file__).resolve().parent
TOOL = LESSON / "stage_table.py"


def trtexec_block(median_ms):
    return (
        "[I] GPU Compute Time: min = 1.00 ms, max = 9.00 ms, mean = 2.00 ms, "
        f"median = {median_ms} ms, percentile(99%) = 8.00 ms\n"
        "[I] Throughput: 100 qps\n"
    )


def stage_ms(median_ms):
    return f"STAGE_MS median={median_ms}\n"


def block(stage, engine, repeat, body, window=None):
    suffix = "" if window is None else f" window={window}"
    return f"@@ stage={stage} engine={engine} repeat={repeat}{suffix}\n{body}"


def three(stage, engine, body_for, medians, window=None):
    return [block(stage, engine, i + 1, body_for(m), window) for i, m in enumerate(medians)]


def run_tool(tmp_path, *blocks):
    log = tmp_path / "run.log"
    log.write_text("".join(blocks))
    return subprocess.run([sys.executable, str(TOOL), str(log)], capture_output=True, text=True)


def rows_for(tmp_path, *blocks):
    result = run_tool(tmp_path, *blocks)
    assert result.returncode == 0, result.stderr
    rows = {}
    for line in result.stdout.splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if line.startswith("|") and cells[0] not in ("Stage",) and not set(cells[0]) <= {"-"}:
            key = (cells[0], cells[1]) if cells[2] == "-" else (cells[0], cells[1], cells[2])
            rows[key] = cells[3:]
    return rows


def test_trtexec_repeats_become_median_and_range_row(tmp_path):
    rows = rows_for(tmp_path, *three("resnet50", "GPU", trtexec_block, [2.0, 2.5, 3.0]))
    assert rows[("resnet50", "GPU")][:3] == ["2.500", "2.000-3.000", "3"]


def test_stage_probe_lines_are_parsed_like_trtexec_lines(tmp_path):
    rows = rows_for(tmp_path, *three("resize_cvt", "CPU", stage_ms, [4.0, 4.0, 4.0]))
    assert rows[("resize_cvt", "CPU")][0] == "4.000"


def test_not_run_engine_is_listed_with_its_reason_not_omitted(tmp_path):
    rows = rows_for(
        tmp_path,
        block("yolov8", "DLA", 1, "NOT_RUN reason=detect head has unsupported layers\n"),
    )
    cells = rows[("yolov8", "DLA")]
    assert cells[0] == "not run"
    assert "detect head has unsupported layers" in cells[-1]


def test_disagreeing_repeats_are_labelled_unstable(tmp_path):
    rows = rows_for(
        tmp_path,
        *three("p3_flow", "CPU", stage_ms, [10.0, 10.0, 20.0]),
        *three("p3_flow", "GPU", stage_ms, [1.00, 1.01, 1.02]),
    )
    assert rows[("p3_flow", "CPU")][-1].startswith("unstable")
    assert rows[("p3_flow", "GPU")][-1].startswith("stable")


def test_fastest_engine_per_stage_is_named(tmp_path):
    result = run_tool(
        tmp_path,
        *three("resnet50", "GPU", trtexec_block, [2.0, 2.0, 2.0]),
        *three("resnet50", "DLA", trtexec_block, [6.0, 6.0, 6.0]),
    )
    assert "fastest alone: resnet50 -> GPU" in result.stdout


def test_unparseable_block_fails_loudly(tmp_path):
    result = run_tool(tmp_path, block("yolov8", "GPU", 1, "garbage\n"))
    assert result.returncode != 0
    assert "yolov8" in result.stderr


def test_pva_row_parses_like_the_cpu_and_gpu_rows_of_the_same_stage(tmp_path):
    rows = rows_for(
        tmp_path,
        *three("p3_flow", "GPU", stage_ms, [1.0, 1.0, 1.0]),
        *three("p3_flow", "PVA", stage_ms, [3.0, 3.5, 4.0]),
    )
    assert rows[("p3_flow", "PVA")][:3] == ["3.500", "3.000-4.000", "3"]
    assert rows[("p3_flow", "GPU")][:3] == ["1.000", "1.000-1.000", "3"]


def test_dense_flow_is_never_ranked_against_sparse_lk(tmp_path):
    result = run_tool(
        tmp_path,
        *three("p3_flow", "GPU", stage_ms, [1.0, 1.0, 1.0]),
        *three("p3_flow", "PVA", stage_ms, [3.0, 3.0, 3.0]),
        *three("p3_flow_dense", "OFA", stage_ms, [0.2, 0.2, 0.2]),
    )
    assert "fastest alone: p3_flow -> GPU" in result.stdout
    assert "p3_flow -> OFA" not in result.stdout


def test_dense_flow_row_and_ranking_line_say_it_is_a_different_algorithm(tmp_path):
    result = run_tool(tmp_path, *three("p3_flow_dense", "OFA", stage_ms, [0.2, 0.2, 0.2]))
    ofa_row = next(line for line in result.stdout.splitlines() if line.startswith("| p3_flow_dense"))
    ranking = next(line for line in result.stdout.splitlines() if line.startswith("fastest alone"))
    assert "different algorithm" in ofa_row
    assert "different algorithm" in ranking


def test_refused_dense_flow_engine_keeps_its_reason_and_the_different_algorithm_label(tmp_path):
    rows = rows_for(
        tmp_path,
        block("p3_flow_dense", "OFA", 1, "NOT_RUN reason=backend not available\n"),
    )
    cells = rows[("p3_flow_dense", "OFA")]
    assert cells[0] == "not run"
    assert "backend not available" in cells[-1]
    assert "different algorithm" in cells[-1]


def test_sparse_lk_rows_carry_no_different_algorithm_label(tmp_path):
    rows = rows_for(tmp_path, *three("p3_flow", "PVA", stage_ms, [3.0, 3.0, 3.0]))
    assert "different algorithm" not in rows[("p3_flow", "PVA")][-1]


def test_same_stage_and_engine_at_two_windows_gets_two_rows(tmp_path):
    rows = rows_for(
        tmp_path,
        *three("p3_flow", "GPU", stage_ms, [1.0, 1.0, 1.0], window=15),
        *three("p3_flow", "GPU", stage_ms, [0.8, 0.8, 0.8], window=11),
    )
    assert rows[("p3_flow", "GPU", "15")][:3] == ["1.000", "1.000-1.000", "3"]
    assert rows[("p3_flow", "GPU", "11")][:3] == ["0.800", "0.800-0.800", "3"]


def test_repeats_of_different_windows_are_never_pooled(tmp_path):
    rows = rows_for(
        tmp_path,
        block("p3_flow", "CPU", 1, stage_ms(6.0), window=15),
        block("p3_flow", "CPU", 2, stage_ms(6.0), window=15),
        block("p3_flow", "CPU", 1, stage_ms(5.0), window=11),
    )
    assert rows[("p3_flow", "CPU", "15")][2] == "2"
    assert rows[("p3_flow", "CPU", "11")][2] == "1"


def test_fastest_is_ranked_within_a_window_only(tmp_path):
    result = run_tool(
        tmp_path,
        *three("p3_flow", "GPU", stage_ms, [1.0, 1.0, 1.0], window=15),
        *three("p3_flow", "CPU", stage_ms, [6.0, 6.0, 6.0], window=15),
        *three("p3_flow", "CPU", stage_ms, [0.5, 0.5, 0.5], window=11),
        *three("p3_flow", "PVA", stage_ms, [3.0, 3.0, 3.0], window=11),
    )
    assert "fastest alone: p3_flow window 15 -> GPU" in result.stdout
    assert "fastest alone: p3_flow window 11 -> CPU" in result.stdout


def test_stage_without_a_window_shows_a_dash_and_keeps_its_ranking_line(tmp_path):
    result = run_tool(tmp_path, *three("resize_cvt", "GPU", stage_ms, [0.1, 0.1, 0.1]))
    assert "| resize_cvt | GPU | - |" in result.stdout
    assert "fastest alone: resize_cvt -> GPU" in result.stdout


def test_split_stages_carry_a_label_saying_what_the_submit_covers(tmp_path):
    rows = rows_for(
        tmp_path,
        *three("p3_pyramid", "PVA", stage_ms, [1.0, 1.0, 1.0]),
        *three("p3_lk", "PVA", stage_ms, [1.0, 1.0, 1.0], window=11),
        *three("p3_submit_floor", "PVA", stage_ms, [0.1, 0.1, 0.1]),
        *three("p3_flow_u16", "PVA", stage_ms, [3.0, 3.0, 3.0], window=11),
    )
    assert "two pyramid builds, no LK" in rows[("p3_pyramid", "PVA")][-1]
    assert "LK submit only" in rows[("p3_lk", "PVA", "11")][-1]
    assert "empty submit plus sync" in rows[("p3_submit_floor", "PVA")][-1]
    assert "U16 images" in rows[("p3_flow_u16", "PVA", "11")][-1]


def test_a_part_of_the_pipeline_is_never_ranked_against_the_full_pipeline(tmp_path):
    result = run_tool(
        tmp_path,
        *three("p3_flow", "GPU", stage_ms, [1.0, 1.0, 1.0], window=11),
        *three("p3_pyramid", "PVA", stage_ms, [0.5, 0.5, 0.5]),
    )
    assert "fastest alone: p3_flow window 11 -> GPU" in result.stdout
    assert "p3_flow window 11 -> PVA" not in result.stdout
