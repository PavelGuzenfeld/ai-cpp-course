"""Lesson 24 arm table through its CLI. Fixture arm logs only: no board, no GPU, no timing thresholds."""

import subprocess
import sys
from pathlib import Path

LESSON = Path(__file__).resolve().parent
TOOL = LESSON / "arm_table.py"
DRIVER = LESSON / "arm_bench.sh"
PIPELINES = ("P1", "P2", "P3")
COLUMNS = ["fps", "p50", "p99", "drops", "cpu", "bytes", "repeats", "status"]


def repeat_log(
    arm="A", mode="capacity", repeat=1, measured_s=10, latencies=None, frames_in=300,
    bytes_copied=3_000_000, drops=0, cpu=3.0,
):
    latencies = latencies or {p: list(range(1, 101)) for p in PIPELINES}
    lines = [f"@@ arm={arm} mode={mode} repeat={repeat} measured_s={measured_s}"]
    lines += [f"frame pipeline={p} latency_ms={ms}" for p, values in latencies.items() for ms in values]
    lines.append(f"frames_in count={frames_in}")
    lines.append(f"bytes_copied total={bytes_copied}")
    lines += [f"drops pipeline={p} count={drops}" for p in latencies]
    lines.append(f"cpu_cores={cpu}")
    return "\n".join(lines) + "\n"


def run_tool(tmp_path, *logs):
    path = tmp_path / "arm.log"
    path.write_text("".join(logs))
    return subprocess.run([sys.executable, str(TOOL), str(path)], capture_output=True, text=True)


def rows_for(tmp_path, *logs):
    result = run_tool(tmp_path, *logs)
    assert result.returncode == 0, result.stderr
    rows = {}
    mode = None
    for line in result.stdout.splitlines():
        if line.startswith("### "):
            mode = line[4:]
        elif line.startswith("|") and not line.startswith("| Arm") and not line.startswith("|---"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            rows[(mode, cells[0], cells[1])] = dict(zip(COLUMNS, cells[2:]))
    return rows


def repeats(values, **common):
    return [repeat_log(repeat=i + 1, **common, **value) for i, value in enumerate(values)]


def test_aggregate_fps_sums_pipelines_over_the_measured_window(tmp_path):
    rows = rows_for(tmp_path, *repeats([{}, {}, {}]))
    assert rows[("capacity", "A", "all")]["fps"] == "30.0 (30.0-30.0)"


def test_pipeline_p50_and_p99_are_nearest_rank_over_frame_records(tmp_path):
    rows = rows_for(tmp_path, *repeats([{}, {}, {}]))
    row = rows[("capacity", "A", "P1")]
    assert (row["p50"], row["p99"]) == ("50.0 (50.0-50.0)", "99.0 (99.0-99.0)")


def test_cpu_cores_and_bytes_per_frame_come_from_counters_and_ingested_frames(tmp_path):
    rows = rows_for(tmp_path, *repeats([{"cpu": 2.5}, {"cpu": 2.5}, {"cpu": 2.5}]))
    row = rows[("capacity", "A", "all")]
    assert (row["cpu"], row["bytes"]) == ("2.50 (2.50-2.50)", "10000 (10000-10000)")


def test_repeats_are_reported_as_median_with_range(tmp_path):
    rows = rows_for(tmp_path, *repeats([{"cpu": 2.0}, {"cpu": 2.1}, {"cpu": 2.2}]))
    row = rows[("capacity", "A", "all")]
    assert (row["cpu"], row["repeats"]) == ("2.10 (2.00-2.20)", "3")


def test_disagreeing_repeats_are_labelled_unstable_and_agreeing_ones_stable(tmp_path):
    rows = rows_for(
        tmp_path,
        *repeats([{"cpu": 5.0}, {"cpu": 5.0}, {"cpu": 9.0}], arm="A"),
        *repeats([{"cpu": 5.0}, {"cpu": 5.0}, {"cpu": 5.0}], arm="B"),
    )
    assert rows[("capacity", "A", "all")]["status"].startswith("unstable")
    assert rows[("capacity", "B", "all")]["status"].startswith("stable")


def test_spread_of_exactly_ten_percent_of_median_is_stable_and_beyond_is_not(tmp_path):
    rows = rows_for(
        tmp_path,
        *repeats([{"cpu": 5.0}, {"cpu": 5.0}, {"cpu": 5.5}], arm="A"),
        *repeats([{"cpu": 5.0}, {"cpu": 5.0}, {"cpu": 5.75}], arm="B"),
    )
    assert rows[("capacity", "A", "all")]["status"].startswith("stable")
    assert rows[("capacity", "B", "all")]["status"].startswith("unstable")


def test_unstable_latency_marks_that_pipeline_row_only(tmp_path):
    steady = list(range(1, 101))
    slow = [ms * 3 for ms in steady]
    third = {p: steady for p in PIPELINES} | {"P2": slow}
    rows = rows_for(tmp_path, *repeats([{}, {}, {"latencies": third}]))
    assert rows[("capacity", "A", "P2")]["status"].startswith("unstable")
    assert rows[("capacity", "A", "P1")]["status"].startswith("stable")


def test_realtime_mode_shows_drop_count_next_to_latency(tmp_path):
    rows = rows_for(tmp_path, *repeats([{"drops": 7}] * 3, mode="realtime"))
    row = rows[("realtime", "A", "P1")]
    assert (row["p99"], row["drops"]) == ("99.0 (99.0-99.0)", "7 (7-7)")


def test_modes_are_reported_in_separate_tables(tmp_path):
    rows = rows_for(
        tmp_path,
        *repeats([{}] * 3, mode="capacity"),
        *repeats([{}] * 3, mode="realtime"),
    )
    assert {("capacity", "A", "all"), ("realtime", "A", "all")} <= set(rows)


def test_capacity_run_that_dropped_frames_is_rejected(tmp_path):
    result = run_tool(tmp_path, repeat_log(drops=1))
    assert result.returncode == 1
    assert "dropped" in result.stderr


def test_arm_that_failed_is_listed_with_its_reason_not_omitted(tmp_path):
    header = "@@ arm=C mode=capacity repeat=1 measured_s=10\n"
    rows = rows_for(tmp_path, header + "NOT_RUN reason=arm exited non-zero\n")
    row = rows[("capacity", "C", "all")]
    assert row["fps"] == "not run"
    assert "arm exited non-zero" in row["status"]


def test_completed_repeats_are_shown_next_to_the_ones_that_did_not_run(tmp_path):
    failed = "@@ arm=C mode=capacity repeat=3 measured_s=60\nNOT_RUN reason=arm c exited non-zero\n"
    rows = rows_for(tmp_path, *repeats([{"cpu": 2.0}, {"cpu": 2.2}], arm="C"), failed)
    row = rows[("capacity", "C", "all")]
    assert (row["fps"], row["cpu"], row["repeats"]) == ("30.0 (30.0-30.0)", "2.10 (2.00-2.20)", "2")
    assert row["status"].endswith("1 of 3 not run: arm c exited non-zero")
    assert rows[("capacity", "C", "P1")]["p50"] == "50.0 (50.0-50.0)"


def test_log_without_a_bytes_counter_is_rejected(tmp_path):
    log = "".join(line + "\n" for line in repeat_log().splitlines() if not line.startswith("bytes_copied"))
    result = run_tool(tmp_path, log)
    assert result.returncode == 1
    assert "bytes_copied" in result.stderr


def stat_file(path, busy_jiffies):
    path.write_text(f"cpu {busy_jiffies} 0 0 1000000 0 0 0 0 0 0\n")


def drive(tmp_path, arm_body, create_work=True, **overrides):
    arms = tmp_path / "arms" / "fake"
    arms.mkdir(parents=True)
    run = arms / "run"
    run.write_text("#!/bin/bash\n" + arm_body)
    run.chmod(0o755)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    work = tmp_path / "work"
    if create_work:
        work.mkdir()
    stat_file(tmp_path / "stat", 0)
    env = {
        "PATH": "/usr/bin:/bin", "WORK": str(work), "ARMS_DIR": str(tmp_path / "arms"),
        "CLIP": str(clip), "ARM": "fake", "MODE": "realtime", "WARMUP_S": "0",
        "MEASURE_S": "1", "REPEATS": "1", "MAX_LOAD": "100000", "PROC_STAT": str(tmp_path / "stat"),
        "CLK_TCK": "100", "WINDOW_WAIT_S": "5",
    } | overrides
    subprocess.run(["bash", str(DRIVER)], env=env, check=True, capture_output=True)
    return work


ARM_OUTPUT = (
    'for ms in 1 2 3 4; do echo "frame pipeline=P1 latency_ms=$ms"; done\n'
    "echo frames_in count=4\n"
    "echo bytes_copied total=400\n"
    "echo drops pipeline=P1 count=0\n"
)


def test_driver_runs_the_arm_with_the_documented_arguments_and_the_table_reads_its_log(tmp_path):
    body = 'printf "%s\\n" "$@" >"$5/args"\ntouch -d @1000 "$5/window_start"\ntouch -d @1001 "$5/window_end"\n' + ARM_OUTPUT
    work = drive(tmp_path, body, REPEATS="3")
    args = (work / "arm.1" / "args").read_text().split()
    assert args == ["realtime", str(tmp_path / "clip.mp4"), "0", "1", str(work / "arm.1")]
    log = work / "arm.log"
    assert log.read_text().count("@@ arm=fake mode=realtime repeat=") == 3
    table = subprocess.run([sys.executable, str(TOOL), str(log)], capture_output=True, text=True)
    assert table.returncode == 0, table.stderr


def test_cpu_cores_cover_only_the_window_the_arm_marks_not_its_startup(tmp_path):
    stat = tmp_path / "stat"
    body = (
        f"stat={stat}\n"
        'echo "cpu 1000 0 0 1000000 0 0 0 0 0 0" >"$stat"\n'
        'touch -d @1000 "$5/window_start"\n'
        "sleep 1\n"
        'echo "cpu 1100 0 0 1000000 0 0 0 0 0 0" >"$stat"\n'
        'touch -d @1002 "$5/window_end"\n'
    ) + ARM_OUTPUT
    log = (drive(tmp_path, body) / "arm.log").read_text()
    assert "@@ arm=fake mode=realtime repeat=1 measured_s=2.00\n" in log
    assert "cpu_cores=0.50\n" in log


def test_arm_that_never_starts_its_window_is_not_run_with_a_reason(tmp_path):
    log = (drive(tmp_path, "sleep 30\n", WINDOW_WAIT_S="1") / "arm.log").read_text()
    assert "NOT_RUN reason=no window_start from arm fake within 1s" in log


def test_arm_that_exits_before_its_window_start_is_not_run_with_its_exit_status(tmp_path):
    log = (drive(tmp_path, "exit 3\n") / "arm.log").read_text()
    assert "NOT_RUN reason=arm fake exited with status 3 before window_start\n" in log


def test_arm_that_exits_before_its_window_end_is_not_run_with_its_exit_status(tmp_path):
    body = 'touch -d @1000 "$5/window_start"\nexit 3\n'
    log = (drive(tmp_path, body) / "arm.log").read_text()
    assert "NOT_RUN reason=arm fake exited with status 3 before window_end\n" in log


def test_arm_that_never_ends_its_window_is_not_run_as_a_timeout(tmp_path):
    body = 'touch -d @1000 "$5/window_start"\nsleep 30\n'
    log = (drive(tmp_path, body, WINDOW_WAIT_S="1") / "arm.log").read_text()
    assert "NOT_RUN reason=no window_end from arm fake within 1s\n" in log


def test_arm_whose_window_has_no_length_is_not_run_with_a_reason(tmp_path):
    body = 'touch -d @1000 "$5/window_start" "$5/window_end"\n' + ARM_OUTPUT
    log = (drive(tmp_path, body) / "arm.log").read_text()
    assert "NOT_RUN reason=arm fake window_end is not after window_start" in log


def test_work_directory_that_does_not_exist_yet_is_created_and_receives_the_log(tmp_path):
    body = 'touch -d @1000 "$5/window_start"\ntouch -d @1001 "$5/window_end"\n' + ARM_OUTPUT
    work = drive(tmp_path, body, create_work=False)
    assert (work / "arm.log").read_text().count("@@ arm=fake mode=realtime repeat=") == 1


def placement_log(p2, **kwargs):
    return repeat_log(arm="d", **kwargs) + f"placement P1=gpu P2={p2} P3=gpu\n"


def test_default_placement_keeps_the_plain_arm_label(tmp_path):
    rows = rows_for(tmp_path, placement_log("dla"))
    assert {arm for _, arm, _ in rows} == {"d"}


def test_a_non_default_placement_labels_its_arm_so_both_show_in_one_table(tmp_path):
    rows = rows_for(tmp_path, placement_log("dla"), placement_log("gpu"))
    assert {arm for _, arm, _ in rows} == {"d", "d (P1=gpu P2=gpu P3=gpu)"}


def test_p3_on_pva_labels_its_arm_and_the_window_field_does_not_break_the_line(tmp_path):
    pva_log = repeat_log(arm="d") + "placement P1=gpu P2=dla P3=pva p3_window=11\n"
    rows = rows_for(tmp_path, placement_log("dla"), pva_log)
    assert {arm for _, arm, _ in rows} == {"d", "d (P1=gpu P2=dla P3=pva)"}


def truncated_log(streamed_s, **kwargs):
    return repeat_log(**kwargs).replace("frames_in", f"window_truncated streamed_s={streamed_s} reason=eos\nframes_in")


def test_truncated_window_divides_frames_by_the_seconds_streamed_not_the_measured_window(tmp_path):
    rows = rows_for(tmp_path, truncated_log(5.0, measured_s=10))
    assert rows[("capacity", "A", "all")]["fps"] == "60.0 (60.0-60.0)"


def test_truncated_window_is_labelled_with_the_seconds_streamed_and_never_stable(tmp_path):
    rows = rows_for(tmp_path, truncated_log(5.0, measured_s=10))
    for pipeline in ("all", *PIPELINES):
        assert rows[("capacity", "A", pipeline)]["status"] == "ended at end of stream after 5 s"


def test_label_reports_how_many_repeats_ended_when_only_some_did(tmp_path):
    rows = rows_for(tmp_path, truncated_log(5.0, repeat=1), repeat_log(repeat=2), repeat_log(repeat=3))
    assert rows[("capacity", "A", "all")]["status"] == "ended at end of stream after 5 s (1 of 3 repeats)"


def test_pipeline_percentiles_use_only_the_frames_delivered_before_the_stream_ended(tmp_path):
    rows = rows_for(tmp_path, truncated_log(5.0, latencies={p: [1, 2, 3] for p in PIPELINES}))
    assert rows[("capacity", "A", "P1")]["p99"] == "3.0 (3.0-3.0)"


def test_log_without_a_truncation_line_is_still_stable(tmp_path):
    rows = rows_for(tmp_path, *repeats([{}, {}, {}]))
    assert rows[("capacity", "A", "all")]["status"] == "stable"


def test_stalled_window_is_labelled_as_a_stall_not_as_end_of_stream(tmp_path):
    log = repeat_log(measured_s=10).replace("frames_in", "window_truncated streamed_s=5.0 reason=stall\nframes_in")
    rows = rows_for(tmp_path, log)
    for pipeline in ("all", *PIPELINES):
        assert rows[("capacity", "A", pipeline)]["status"] == "stream stalled after 5 s"


def test_stalled_and_ended_repeats_are_both_named(tmp_path):
    stalled = repeat_log(repeat=2).replace("frames_in", "window_truncated streamed_s=7.0 reason=stall\nframes_in")
    rows = rows_for(tmp_path, truncated_log(5.0, repeat=1), stalled)
    status = rows[("capacity", "A", "all")]["status"]
    assert status == "ended at end of stream after 5 s (1 of 2 repeats); stream stalled after 7 s (1 of 2 repeats)"


def test_a_non_default_placement_row_that_stalled_carries_both_labels(tmp_path):
    log = placement_log("gpu").replace("frames_in", "window_truncated streamed_s=5.0 reason=stall\nframes_in")
    rows = rows_for(tmp_path, log)
    assert rows[("capacity", "d (P1=gpu P2=gpu P3=gpu)", "all")]["status"] == "stream stalled after 5 s"
