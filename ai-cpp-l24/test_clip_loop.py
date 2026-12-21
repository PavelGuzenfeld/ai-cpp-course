"""Lesson 24 clip-loop comparison off the board: fake bench and board scripts, fixture arm logs, no timing thresholds."""

import stat
import subprocess
import sys
from pathlib import Path

import pytest

from test_arm_table import PIPELINES, repeat_log

LESSON = Path(__file__).resolve().parent
SCRIPT = LESSON / "clip_loop_compare.sh"
README = LESSON / "README.md"
NOT_RUN_BLOCK = "@@ arm=a mode=capacity repeat=1 measured_s=10\nNOT_RUN reason=boom\n"


def log_for(arm, mode, count, offset=0, cpu=3.0):
    latencies = {p: [offset + ms for ms in range(1, count + 1)] for p in PIPELINES}
    return repeat_log(arm=arm, mode=mode, latencies=latencies, cpu=cpu)


def executable(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(0o755)


class Rig:
    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.calls = tmp_path / "calls"
        self.looped = tmp_path / "looped.mp4"
        self.long = tmp_path / "long.mp4"
        self.looped.write_bytes(b"x")
        self.long.write_bytes(b"x")
        self.logs = tmp_path / "logs"
        self.logs.mkdir()
        self.loadavg = tmp_path / "loadavg"
        self.set_load("0.50")
        self.load_seen = tmp_path / "load_seen"
        executable(tmp_path / "bin" / "sleep", "")
        executable(
            tmp_path / "arm_bench.sh",
            f'echo "$ARM $MODE $(basename "$CLIP")" >>{self.calls}\n'
            f'cp "{self.logs}/$ARM-$MODE-$(basename "$CLIP").log" "$LOG" || exit 1\n',
        )
        for arm in ("c", "d"):
            executable(
                tmp_path / f"arm_{arm}_board.sh",
                f'echo "{arm} board $(basename "$CLIP")" >>{self.calls}\n'
                f'for mode in capacity realtime; do cp "{self.logs}/{arm}-$mode-$(basename "$CLIP").log" '
                f'"$LOG_COPY_DIR/{arm}-$mode.log" || exit 1; done\n',
            )

    def set_load(self, load):
        self.loadavg.write_text(f"{load} 0.50 0.50 1/100 1234\n")

    def fixture(self, arm, mode, clip, text):
        (self.logs / f"{arm}-{mode}-{clip.name}.log").write_text(text)

    def both(self, arm, mode, looped_text, long_text):
        self.fixture(arm, mode, self.looped, looped_text)
        self.fixture(arm, mode, self.long, long_text)

    def run(self, **overrides):
        env = {
            "PATH": f"{self.tmp_path / 'bin'}:/usr/bin:/bin:{Path(sys.executable).parent}",
            "LOADAVG": str(self.loadavg), "QUIET_WAIT_S": "0", "POLL_S": "1",
            "MODE": "capacity", "ARMS": "a", "CLIP": str(self.looped), "LONG_CLIP": str(self.long),
            "WORK": str(self.tmp_path / "work"), "ARM_BENCH": str(self.tmp_path / "arm_bench.sh"),
            "ARM_C_BOARD": str(self.tmp_path / "arm_c_board.sh"), "ARM_D_BOARD": str(self.tmp_path / "arm_d_board.sh"),
        } | overrides
        env = {key: value for key, value in env.items() if value is not None}
        return subprocess.run([str(SCRIPT)], env=env, capture_output=True, text=True)

    def called(self):
        return self.calls.read_text().splitlines() if self.calls.exists() else []


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def rows(stdout):
    table = {}
    for line in stdout.splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if line.startswith("|") and len(cells) == 6 and cells[0] not in ("Arm", "---"):
            table[tuple(cells[:3])] = cells[3:]
    return table


def test_script_is_executable():
    assert SCRIPT.stat().st_mode & stat.S_IXUSR


def test_table_puts_looped_and_long_fps_side_by_side_with_the_signed_difference(rig):
    rig.both("a", "capacity", log_for("a", "capacity", 100), log_for("a", "capacity", 200))
    result = rig.run()
    assert result.returncode == 0, result.stderr
    assert rows(result.stdout)[("a", "all", "fps")] == ["30.0", "60.0", "+30.0"]


def test_table_shows_cpu_cores_and_the_latency_percentiles_per_pipeline(rig):
    rig.both("a", "capacity", log_for("a", "capacity", 100, cpu=3.0), log_for("a", "capacity", 100, offset=10, cpu=2.5))
    table = rows(rig.run().stdout)
    assert table[("a", "all", "cpu cores")] == ["3.00", "2.50", "-0.50"]
    assert table[("a", "P1", "p50 ms")] == ["50.0", "60.0", "+10.0"]
    assert table[("a", "P1", "p99 ms")] == ["99.0", "109.0", "+10.0"]


def test_each_arm_runs_once_on_the_normal_clip_and_once_on_the_long_clip_in_the_chosen_mode(rig):
    for arm in ("a", "b"):
        rig.both(arm, "realtime", log_for(arm, "realtime", 100), log_for(arm, "realtime", 100))
    result = rig.run(ARMS="a b", MODE="realtime")
    assert result.returncode == 0, result.stderr
    assert rig.called() == ["a realtime looped.mp4", "a realtime long.mp4", "b realtime looped.mp4", "b realtime long.mp4"]


@pytest.mark.parametrize("arm", ["c", "d"])
def test_board_script_arms_run_through_their_board_scripts_and_use_the_chosen_mode_log(rig, arm):
    for mode in ("capacity", "realtime"):
        rig.both(arm, mode, log_for(arm, mode, 100), log_for(arm, mode, 200))
    result = rig.run(ARMS=arm, MODE="realtime")
    assert result.returncode == 0, result.stderr
    assert rig.called() == [f"{arm} board looped.mp4", f"{arm} board long.mp4"]
    assert rows(result.stdout)[(arm, "all", "fps")] == ["30.0", "60.0", "+30.0"]


def test_arm_without_a_log_on_the_long_clip_is_not_run_and_fails_the_run(rig):
    rig.fixture("a", "capacity", rig.looped, log_for("a", "capacity", 100))
    result = rig.run()
    assert result.returncode != 0
    assert rows(result.stdout)[("a", "all", "fps")] == ["30.0", "not run", "-"]
    assert "arm a failed" in result.stderr


def test_arm_with_a_not_run_block_on_one_clip_is_not_run_and_fails_the_run(rig):
    rig.both("a", "capacity", log_for("a", "capacity", 100), NOT_RUN_BLOCK)
    result = rig.run()
    assert result.returncode != 0
    assert rows(result.stdout)[("a", "all", "fps")] == ["30.0", "not run", "-"]


def lowering_sleep(rig):
    executable(rig.tmp_path / "bin" / "sleep", f'echo "0.10 0.50 0.50 1/100 1234" >{rig.loadavg}\n')


def test_load_that_starts_high_and_drops_is_waited_out_and_the_runs_go_ahead(rig):
    rig.both("a", "capacity", log_for("a", "capacity", 100), log_for("a", "capacity", 100))
    rig.set_load("5.19")
    lowering_sleep(rig)
    result = rig.run(QUIET_WAIT_S="100")
    assert result.returncode == 0, result.stderr
    assert rig.called() == ["a capacity looped.mp4", "a capacity long.mp4"]


def test_load_that_stays_high_stops_before_the_first_run_and_records_nothing(rig):
    rig.both("a", "capacity", log_for("a", "capacity", 100), log_for("a", "capacity", 100))
    rig.set_load("5.19")
    result = rig.run()
    assert result.returncode != 0
    assert "load 5.19 did not drop below 1.0 in 0s; stopping before arm a" in result.stderr
    assert rig.called() == []
    assert "not run" not in result.stdout


def test_every_run_waits_for_a_quiet_board_first(rig):
    for arm in ("a", "b"):
        rig.both(arm, "capacity", log_for(arm, "capacity", 100), log_for(arm, "capacity", 100))
    executable(
        rig.tmp_path / "arm_bench.sh",
        f'cut -d" " -f1 {rig.loadavg} >>{rig.load_seen}\n'
        f'echo "$ARM $MODE $(basename "$CLIP")" >>{rig.calls}\n'
        f'cp "{rig.logs}/$ARM-$MODE-$(basename "$CLIP").log" "$LOG"\n'
        f'echo "5.19 0.50 0.50 1/100 1234" >{rig.loadavg}\n',
    )
    lowering_sleep(rig)
    result = rig.run(ARMS="a b", QUIET_WAIT_S="100")
    assert result.returncode == 0, result.stderr
    assert rig.load_seen.read_text().split() == ["0.50", "0.10", "0.10", "0.10"]


def test_same_file_for_both_clips_is_refused_before_anything_runs(rig):
    result = rig.run(LONG_CLIP=str(rig.looped))
    assert result.returncode != 0
    assert "LONG_CLIP must differ from CLIP" in result.stderr
    assert rig.called() == []


def test_missing_long_clip_is_named_before_anything_runs(rig):
    result = rig.run(LONG_CLIP=str(rig.tmp_path / "absent.mp4"))
    assert result.returncode != 0
    assert "absent.mp4" in result.stderr
    assert rig.called() == []


@pytest.mark.parametrize("name", ["MODE", "CLIP", "LONG_CLIP"])
def test_unset_input_is_named(rig, name):
    result = rig.run(**{name: None})
    assert result.returncode != 0
    assert name in result.stderr


def test_unknown_arm_is_refused_before_anything_runs(rig):
    result = rig.run(ARMS="a z")
    assert result.returncode != 0
    assert "unknown arm z" in result.stderr
    assert rig.called() == []


def test_readme_documents_the_comparison_and_says_the_effect_is_not_measured():
    text = README.read_text()
    assert "clip_loop_compare.sh" in text
    assert "Clip-loop effect: not measured" in text
