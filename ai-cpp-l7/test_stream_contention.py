"""Stream-contention driver through its CLI. Fake nvcc and fake probe output: no GPU, no timing thresholds."""

import os
import stat
import subprocess
from pathlib import Path

LESSON = Path(__file__).resolve().parent
DRIVER = LESSON / "stream_contention_bench.sh"
SOURCE = LESSON / "stream_contention_probe.cu"

DEVICE_LINE = "device: Fake Orin  SMs=16  concurrentKernels=1"
LABELS = [
    "B alone (no neighbour)",
    "A in own stream, cudaStreamSynchronize",
    "A in own stream, cudaDeviceSynchronize",
    "A in the legacy default stream",
]


def probe_output(p50s, p99s):
    lines = [DEVICE_LINE, "", f"{'case':<42} {'p50 (ms)':>9} {'p99 (ms)':>9} {'max (ms)':>9}"]
    for label, p50, p99 in zip(LABELS, p50s, p99s):
        lines.append(f"{label:<42} {p50:9.4f} {p99:9.4f} {p99 * 2:9.4f}")
    return "\n".join(lines) + "\n"


def make_fake_nvcc(directory, outputs):
    outputs_dir = directory / "outputs"
    outputs_dir.mkdir()
    for index, text in enumerate(outputs):
        (outputs_dir / f"{index}.txt").write_text(text)
    counter = directory / "counter"
    counter.write_text("0")
    nvcc = directory / "fake_nvcc"
    nvcc.write_text(
        "#!/bin/bash\n"
        'while [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; shift; done\n'
        f'printf "%s\\n" "$TMPDIR" >{directory}/nvcc_tmpdir\n'
        f"cat >\"$out\" <<'PROBE'\n#!/bin/bash\n"
        f"n=$(cat {counter}); echo $((n + 1)) >{counter}\n"
        f"cat {outputs_dir}/$n.txt\nPROBE\n"
        'chmod +x "$out"\n'
    )
    nvcc.chmod(nvcc.stat().st_mode | stat.S_IXUSR)
    return nvcc


def run_driver(tmp_path, outputs, **env):
    nvcc = make_fake_nvcc(tmp_path, outputs)
    scratch_parent = tmp_path / "scratch_parent"
    scratch_parent.mkdir()
    merged = {
        **os.environ,
        "NVCC": str(nvcc),
        "TMPDIR": str(scratch_parent),
        "MAX_LOAD": "100000",
        "REPEATS": str(len(outputs)),
        **env,
    }
    result = subprocess.run(["bash", str(DRIVER)], capture_output=True, text=True, env=merged)
    return result, scratch_parent


def table_rows(stdout):
    rows = {}
    for line in stdout.splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if line.startswith("|") and len(cells) == 4 and cells[0] in LABELS:
            rows[cells[0]] = cells[1:]
    return rows


def test_driver_is_executable():
    assert os.access(DRIVER, os.X_OK)


def test_runs_become_one_row_per_case_with_ranges(tmp_path):
    runs = [
        probe_output([0.01, 0.02, 0.03, 1.5], [0.10, 0.20, 0.30, 5.0]),
        probe_output([0.01, 0.02, 0.03, 1.6], [0.10, 0.40, 0.30, 6.0]),
    ]
    result, _ = run_driver(tmp_path, runs)
    assert result.returncode == 0, result.stderr
    rows = table_rows(result.stdout)
    assert len(rows) == 4
    assert rows["A in own stream, cudaStreamSynchronize"][1] == "0.2000-0.4000"
    assert rows["A in the legacy default stream"][0] == "1.5000-1.6000"


def test_p99_ratio_is_taken_against_that_runs_own_alone_row(tmp_path):
    runs = [
        probe_output([0.01] * 4, [0.5, 1.0, 1.0, 50.0]),
        probe_output([0.01] * 4, [1.0, 1.0, 1.0, 50.0]),
    ]
    result, _ = run_driver(tmp_path, runs)
    assert table_rows(result.stdout)["A in the legacy default stream"][2] == "50.0x-100.0x"


def test_device_name_is_reported_so_the_board_is_identifiable(tmp_path):
    result, _ = run_driver(tmp_path, [probe_output([0.01] * 4, [0.1] * 4)])
    assert DEVICE_LINE in result.stdout


def test_scratch_directory_is_removed_and_nothing_else_is_left(tmp_path):
    result, scratch_parent = run_driver(tmp_path, [probe_output([0.01] * 4, [0.1] * 4)])
    assert result.returncode == 0, result.stderr
    assert list(scratch_parent.iterdir()) == []


def test_nvcc_runs_with_its_temp_files_inside_the_scratch_directory(tmp_path):
    run_driver(tmp_path, [probe_output([0.01] * 4, [0.1] * 4)])
    assert (tmp_path / "nvcc_tmpdir").read_text().startswith(str(tmp_path / "scratch_parent"))


def test_busy_machine_refuses_to_measure_and_leaves_nothing_behind(tmp_path):
    result, scratch_parent = run_driver(
        tmp_path, [probe_output([0.01] * 4, [0.1] * 4)], MAX_LOAD="0", QUIET_WAIT_S="0"
    )
    assert result.returncode != 0
    assert "refusing to measure" in result.stderr
    assert list(scratch_parent.iterdir()) == []


def test_probe_that_prints_no_case_lines_fails_loudly(tmp_path):
    result, _ = run_driver(tmp_path, ["garbage\n"])
    assert result.returncode != 0
    assert "no case lines" in result.stderr


def test_probe_source_still_prints_the_four_labels_the_driver_parses():
    source = SOURCE.read_text()
    for label in LABELS:
        assert label in source
