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
        "@@ stage=p3_flow engine=PVA repeat=1 window=11",
    ]
    assert calls.splitlines() == [
        "probe p3_flow cpu 15",
        "probe p3_flow cuda 15",
        "probe p3_flow cpu 11",
        "probe p3_flow cuda 11",
        "probe p3_flow pva 11",
    ]


def test_stages_without_a_window_keep_a_header_without_one(tmp_path):
    log, _ = run_bench(tmp_path, "resize_cvt:CPU")
    assert "@@ stage=resize_cvt engine=CPU repeat=1\n" in log
