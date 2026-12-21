"""Lesson 24 stage_bench.sh off the board: a stub compiler and stub probe record how each P3 row is run."""

import subprocess
from pathlib import Path

LESSON = Path(__file__).resolve().parent
BENCH = LESSON / "stage_bench.sh"

STUB_COMPILER = '#!/bin/bash\nwhile [ "$1" != -o ]; do shift; done\ncp "$STUB_PROBE" "$2"\nchmod +x "$2"\n'
STUB_PROBE = '#!/bin/bash\necho "probe $*" >>"$PROBE_CALLS"\necho "STAGE_MS median=1.0"\n'


def write_executable(path, body):
    path.write_text(body)
    path.chmod(0o755)


def run_bench(tmp_path, stages):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    write_executable(bin_dir / "g++", STUB_COMPILER)
    write_executable(tmp_path / "probe", STUB_PROBE)
    (tmp_path / "work").mkdir()
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "WORK": str(tmp_path / "work"),
        "STUB_PROBE": str(tmp_path / "probe"),
        "PROBE_CALLS": str(tmp_path / "calls"),
        "STAGES": stages,
        "REPEATS": "1",
        "MAX_LOAD": "1000000",
    }
    result = subprocess.run([str(BENCH)], env=env, capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    calls = tmp_path / "calls"
    return (tmp_path / "work" / "stage.log").read_text(), calls.read_text() if calls.exists() else ""


def test_window_triple_selects_only_that_window_and_passes_it_to_the_probe(tmp_path):
    log, calls = run_bench(tmp_path, "p3_flow:CPU:11")
    assert "@@ stage=p3_flow engine=CPU repeat=1 window=11" in log
    assert calls.splitlines() == ["probe p3_flow cpu 11"]


def test_pair_selection_runs_window_15_for_cpu_and_gpu_and_window_11_for_all_three(tmp_path):
    log, calls = run_bench(tmp_path, "p3_flow:CPU p3_flow:GPU p3_flow:PVA")
    headers = [line for line in log.splitlines() if line.startswith("@@ stage=p3_flow")]
    assert headers == [
        "@@ stage=p3_flow engine=CPU repeat=1 window=15",
        "@@ stage=p3_flow engine=GPU repeat=1 window=15",
        "@@ stage=p3_flow engine=CPU repeat=1 window=11",
        "@@ stage=p3_flow engine=GPU repeat=1 window=11",
        "@@ stage=p3_flow engine=PVA repeat=1 window=7",
        "@@ stage=p3_flow engine=PVA repeat=1 window=9",
        "@@ stage=p3_flow engine=PVA repeat=1 window=11",
    ]
    assert calls.splitlines() == [
        "probe p3_flow cpu 15",
        "probe p3_flow cuda 15",
        "probe p3_flow cpu 11",
        "probe p3_flow cuda 11",
        "probe p3_flow pva 7",
        "probe p3_flow pva 9",
        "probe p3_flow pva 11",
    ]


def test_stages_without_a_window_keep_a_header_without_one(tmp_path):
    log, _ = run_bench(tmp_path, "resize_cvt:CPU")
    assert "@@ stage=resize_cvt engine=CPU repeat=1\n" in log


def test_pyramid_and_lk_submits_are_separate_stages_on_each_engine(tmp_path):
    log, calls = run_bench(tmp_path, "p3_pyramid:PVA p3_lk:PVA:11 p3_lk:GPU:11")
    assert "@@ stage=p3_pyramid engine=PVA repeat=1\n" in log
    assert "@@ stage=p3_lk engine=PVA repeat=1 window=11" in log
    assert calls.splitlines() == ["probe p3_lk cuda 11", "probe p3_pyramid pva", "probe p3_lk pva 11"]


def test_empty_submit_floor_is_timed_on_pva(tmp_path):
    log, calls = run_bench(tmp_path, "p3_submit_floor:PVA")
    assert "@@ stage=p3_submit_floor engine=PVA repeat=1\n" in log
    assert calls.splitlines() == ["probe p3_submit_floor pva"]


def test_pva_window_sweep_runs_7_and_9(tmp_path):
    _, calls = run_bench(tmp_path, "p3_flow:PVA:7 p3_flow:PVA:9")
    assert calls.splitlines() == ["probe p3_flow pva 7", "probe p3_flow pva 9"]


def test_each_alternative_image_format_is_its_own_stage_passed_to_the_probe(tmp_path):
    log, calls = run_bench(tmp_path, "p3_flow_y8:PVA p3_flow_y8_er:PVA p3_flow_u16:PVA")
    headers = [line for line in log.splitlines() if line.startswith("@@")]
    assert headers == [
        "@@ stage=p3_flow_y8 engine=PVA repeat=1 window=11",
        "@@ stage=p3_flow_y8_er engine=PVA repeat=1 window=11",
        "@@ stage=p3_flow_u16 engine=PVA repeat=1 window=11",
    ]
    assert calls.splitlines() == [
        "probe p3_flow pva 11 Y8",
        "probe p3_flow pva 11 Y8_ER",
        "probe p3_flow pva 11 U16",
    ]
