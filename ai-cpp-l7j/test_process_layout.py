import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parent / "process_layout_bench.sh"

TRTEXEC_SUMMARY = """\
[12/17/2026-01:05:27] [I] Average on 10 runs - GPU latency: 9.99 ms - Host latency: 9.99 ms (enqueue 0.33 ms)
[12/17/2026-01:05:27] [I] === Performance summary ===
[12/17/2026-01:05:27] [I] Throughput: {qps} qps
[12/17/2026-01:05:27] [I] Latency: min = 1.0 ms, max = {worst} ms, mean = {mean} ms, median = 1.5 ms, percentile(90%) = 1.6 ms
[12/17/2026-01:05:27] [I] Enqueue Time: min = 0.3 ms, max = 0.4 ms, mean = 0.35 ms, median = 0.3 ms
[12/17/2026-01:05:27] [I] GPU Compute Time: min = 1.0 ms, max = 9.0 ms, mean = 9.0 ms, median = 1.5 ms
"""


def write_log(tmp_path, name, qps, mean, worst):
    path = tmp_path / name
    path.write_text(TRTEXEC_SUMMARY.format(qps=qps, mean=mean, worst=worst))
    return str(path)


def parse(setup, baseline, *logs):
    out = subprocess.run(
        ["bash", str(SCRIPT), "--parse", setup, baseline, *logs],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.rstrip("\n").split("\t")


def test_one_model_alone_is_the_baseline_and_reads_one_log(tmp_path):
    log = write_log(tmp_path, "a.log", "600.0", "1.60", "1.70")
    assert parse("1 model alone", "-", log) == ["1 model alone", "600.0", "1.60", "1.70", "1.00x"]


def test_two_processes_sum_throughput_average_mean_and_take_worst_max(tmp_path):
    logs = [
        write_log(tmp_path, "p1.log", "280.0", "3.50", "4.10"),
        write_log(tmp_path, "p2.log", "290.0", "3.70", "4.30"),
    ]
    assert parse("2 models, 2 processes", "600.0", *logs) == [
        "2 models, 2 processes", "570.0", "3.60", "4.30", "0.95x",
    ]


def test_streams_row_reports_the_single_log_and_ratio_above_one(tmp_path):
    log = write_log(tmp_path, "s.log", "690.0", "2.90", "3.10")
    assert parse("2 models, 2 streams, 1 process", "600.0", log) == [
        "2 models, 2 streams, 1 process", "690.0", "2.90", "3.10", "1.15x",
    ]


def test_per_interval_and_gpu_compute_lines_do_not_leak_into_the_row(tmp_path):
    log = write_log(tmp_path, "a.log", "600.0", "1.60", "1.70")
    assert parse("x", "-", log)[2] == "1.60"
