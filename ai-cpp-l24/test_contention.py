"""Lesson 24 contention bench off the board: fake trtexec and fake probe in, log and table out. No timing thresholds."""

import os
import stat
import subprocess
import sys
from pathlib import Path

LESSON = Path(__file__).resolve().parent
BENCH = LESSON / "contention_bench.sh"
TABLE = LESSON / "contention_table.py"

FAKE_TRTEXEC = """#!/bin/bash
for arg in "$@"; do
    case $arg in --loadEngine=*) engine=$(basename "${arg#--loadEngine=}" .engine) ;; esac
done
echo "$engine $*" >>"$CALLS/trtexec"
sleep 0.4
case $engine in
    yolov8_gpu) median=4.0 ;;
    resnet50_gpu) median=1.5 ;;
esac
echo "[I] GPU Compute Time: min = 1.0 ms, max = 9.0 ms, mean = 2.0 ms, median = $median ms, percentile(99%) = 8.0 ms"
"""

FAKE_PROBE = """#!/bin/bash
echo "$*" >>"$CALLS/probe"
[ -z "${PROBE_FAILS:-}" ] || { echo "NOT_RUN reason=$PROBE_FAILS"; exit 0; }
trap 'echo "CORUN_STATS frames=40 frame_ms=3.5 cpu_ms_per_frame=0.2"; exit 0' TERM
while :; do sleep 0.05 & wait $!; done
"""


def executable(path, body):
    path.write_text(body)
    path.chmod(0o755)


def run_bench(tmp_path, corunners="none pva ofa", gpu_load="500", extra_env=None, repeats="2"):
    work = tmp_path / "work"
    calls = tmp_path / "calls"
    work.mkdir()
    calls.mkdir()
    for name in ("yolov8_gpu", "resnet50_gpu"):
        (work / f"{name}.engine").write_text("engine")
    executable(tmp_path / "trtexec", FAKE_TRTEXEC)
    executable(tmp_path / "stage_probe", FAKE_PROBE)
    load_file = tmp_path / "gpu_load"
    if gpu_load is not None:
        load_file.write_text(gpu_load + "\n")
    env = {
        **os.environ,
        "WORK": str(work),
        "CALLS": str(calls),
        "TRTEXEC": str(tmp_path / "trtexec"),
        "PROBE": str(tmp_path / "stage_probe"),
        "GPU_LOAD_FILE": str(load_file),
        "CORUNNERS": corunners,
        "REPEATS": repeats,
        "WINDOW_S": "1",
        "SETTLE_S": "0.2",
        "MAX_LOAD": "100000",
        "QUIET_WAIT_S": "0",
        **(extra_env or {}),
    }
    result = subprocess.run(["bash", str(BENCH)], env=env, capture_output=True, text=True)
    return result, work / "contention.log", calls


def table_rows(log):
    result = subprocess.run([sys.executable, str(TABLE), str(log)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    rows = {}
    for line in result.stdout.splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if line.startswith("|") and cells[0] != "Victim" and not set(cells[0]) <= {"-"}:
            rows[(cells[0], cells[1])] = cells[2:]
    return rows, result.stdout


def test_p1_and_p2_are_timed_with_and_without_each_p3_corunner_and_the_table_shows_them_side_by_side(tmp_path):
    result, log, calls = run_bench(tmp_path)
    assert result.returncode == 0, result.stderr
    rows, _ = table_rows(log)
    for victim in ("yolov8", "resnet50"):
        for corunner in ("none", "PVA", "OFA"):
            assert (victim, corunner) in rows
    assert rows[("yolov8", "none")][:3] == ["4.000", "4.000-4.000", "-"]
    assert rows[("yolov8", "PVA")][2] == "+0.0%"
    probe_calls = (calls / "probe").read_text().splitlines()
    assert any(call.startswith("p3_flow pva") for call in probe_calls)
    assert any(call.startswith("p3_flow_dense ofa") for call in probe_calls)
    assert len(probe_calls) == 2 * 2
    assert len((calls / "trtexec").read_text().splitlines()) == 3 * 2 * 2


def test_corunner_cpu_cost_and_load_are_recorded_per_row(tmp_path):
    result, log, _ = run_bench(tmp_path)
    rows, _ = table_rows(log)
    pva = rows[("yolov8", "PVA")]
    assert pva[5] == "50.0"
    assert pva[6] == "3.500"
    assert pva[7] == "0.200"
    assert rows[("yolov8", "none")][6:8] == ["-", "-"]


def test_unreadable_gpu_load_is_reported_as_na_and_cpu_load_is_still_reported(tmp_path):
    result, log, _ = run_bench(tmp_path, corunners="none", extra_env={"GPU_LOAD_FILE": "/nonexistent/load"})
    assert result.returncode == 0, result.stderr
    cells = table_rows(log)[0][("yolov8", "none")]
    assert cells[5] == "n/a"
    assert cells[4] != "n/a"


def test_corunner_that_cannot_start_is_listed_with_its_reason_and_the_victim_is_not_timed_for_it(tmp_path):
    result, log, calls = run_bench(
        tmp_path, corunners="none ofa", extra_env={"PROBE_FAILS": "backend not available"}
    )
    assert result.returncode == 0, result.stderr
    rows, _ = table_rows(log)
    cells = rows[("yolov8", "OFA")]
    assert cells[0] == "not run"
    assert "backend not available" in cells[-1]
    assert len((calls / "trtexec").read_text().splitlines()) == 2 * 2


def test_loaded_board_refuses_to_measure(tmp_path):
    result, log, calls = run_bench(tmp_path, extra_env={"MAX_LOAD": "0"})
    assert result.returncode != 0
    assert "refusing to measure" in result.stderr
    assert not (calls / "trtexec").exists()


def test_dense_flow_corunner_row_says_it_is_a_different_algorithm(tmp_path):
    result, log, _ = run_bench(tmp_path, corunners="none ofa")
    assert "different algorithm" in table_rows(log)[0][("resnet50", "OFA")][-1]
    assert "different algorithm" not in table_rows(log)[0][("resnet50", "none")][-1]


def test_executable_scripts_carry_the_exec_bit():
    assert BENCH.stat().st_mode & stat.S_IXUSR


def log_block(corunner, repeat, yolo, resnet, extra=""):
    return (
        f"@@ corunner={corunner} repeat={repeat}\n"
        f"VICTIM_MS stage=yolov8 median={yolo}\nVICTIM_MS stage=resnet50 median={resnet}\n{extra}"
    )


def table_from(tmp_path, *blocks):
    log = tmp_path / "fixture.log"
    log.write_text("".join(blocks))
    return table_rows(log)[0]


def test_slowdown_is_the_percent_change_of_the_median_against_no_corunner(tmp_path):
    rows = table_from(
        tmp_path,
        *(log_block("none", i, 4.0, 1.0) for i in (1, 2, 3)),
        *(log_block("cuda", i, 5.0, 1.5) for i in (1, 2, 3)),
    )
    assert rows[("yolov8", "GPU")][2] == "+25.0%"
    assert rows[("resnet50", "GPU")][2] == "+50.0%"


def test_disagreeing_repeats_are_labelled_unstable(tmp_path):
    rows = table_from(
        tmp_path,
        log_block("none", 1, 4.0, 1.0),
        log_block("none", 2, 4.0, 1.0),
        log_block("none", 3, 8.0, 1.0),
    )
    assert rows[("yolov8", "none")][-1].startswith("unstable")
    assert rows[("resnet50", "none")][-1].startswith("stable")


def test_block_without_victim_lines_or_not_run_fails_loudly(tmp_path):
    log = tmp_path / "bad.log"
    log.write_text("@@ corunner=pva repeat=1\ngarbage\n")
    result = subprocess.run([sys.executable, str(TABLE), str(log)], capture_output=True, text=True)
    assert result.returncode != 0
    assert "pva" in result.stderr


def test_sparse_lk_corunners_all_run_at_window_11_and_dense_ofa_gets_no_window(tmp_path):
    result, _, calls = run_bench(tmp_path, corunners="pva cuda cpu ofa", repeats="1")
    assert result.returncode == 0, result.stderr
    probe_calls = (calls / "probe").read_text().splitlines()
    assert probe_calls == [
        "p3_flow pva 11 --corun",
        "p3_flow cuda 11 --corun",
        "p3_flow cpu 11 --corun",
        "p3_flow_dense ofa --corun",
    ]
