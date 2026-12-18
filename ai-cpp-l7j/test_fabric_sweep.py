import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parent / "fabric_contention_sweep.sh"


def samples(busy, per_set_times):
    lines = []
    for set_index, times in enumerate(per_set_times):
        lines += [f"{busy} {set_index} {t}" for t in times]
    return lines


def parse(lines):
    out = subprocess.run(
        ["bash", str(SCRIPT), "--parse"],
        input="\n".join(lines) + "\n", capture_output=True, text=True, check=True,
    )
    return out.stdout.splitlines()


def rows(output):
    return [line.split() for line in output if line.split()[:1] and line.split()[0].isdigit()]


def flat_set(value):
    return [value] * 40


def test_p99_of_forty_copies_is_the_slowest_by_nearest_rank():
    times = list(range(1000, 1039)) + [5000]
    out = parse(samples(0, [times] * 5))
    assert rows(out)[0][1] == "5000"


def test_p99_of_a_hundred_copies_is_the_ninety_ninth_by_nearest_rank():
    times = list(range(1, 101))
    out = parse(samples(0, [times]))
    assert rows(out)[0][1] == "99"


def test_row_p99_is_the_median_of_the_per_set_p99s():
    sets = [flat_set(v) for v in (900, 100, 500, 300, 700)]
    out = parse(samples(0, sets))
    assert rows(out)[0][1] == "500"


def test_vs_idle_and_calculated_copies_per_second_follow_the_p99():
    out = parse(samples(0, [flat_set(1000)]) + samples(2, [flat_set(2000)]))
    idle, loaded = rows(out)
    assert idle[2:] == ["1.00x", "1000"]
    assert loaded[2:] == ["2.00x", "500"]


def test_knee_is_the_first_load_above_one_and_a_half_times_idle():
    lines = (
        samples(0, [flat_set(1000)])
        + samples(2, [flat_set(1500)])
        + samples(4, [flat_set(1501)])
        + samples(6, [flat_set(9000)])
    )
    assert "knee: 4 busy threads" in "\n".join(parse(lines))


def test_no_knee_is_reported_when_p99_stays_within_one_and_a_half_times_idle():
    lines = samples(0, [flat_set(1000)]) + samples(2, [flat_set(1500)])
    assert "knee: not reached" in "\n".join(parse(lines))


def test_copies_per_second_is_labelled_calculated_in_the_header():
    out = parse(samples(0, [flat_set(1000)]))
    assert "calculated" in out[0]


def test_a_busy_board_is_refused_before_anything_is_built(tmp_path):
    loadavg = tmp_path / "loadavg"
    loadavg.write_text("1.50 0.90 0.40 2/300 12345\n")
    result = subprocess.run(
        ["bash", str(SCRIPT)], capture_output=True, text=True,
        env={"PATH": "/usr/bin:/bin", "LOADAVG_FILE": str(loadavg)},
    )
    assert result.returncode != 0
    assert "load" in result.stderr
    assert "1.50" in result.stderr
