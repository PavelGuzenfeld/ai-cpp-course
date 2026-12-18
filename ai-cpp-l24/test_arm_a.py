"""Lesson 24 arm A through its entry point. Fake capture, fake models, fake clock: no board, no GPU, no timing thresholds."""

import importlib.util
import io
import subprocess
import sys
import time
from pathlib import Path

import pytest

LESSON = Path(__file__).resolve().parent
ARM_DIR = LESSON / "arms" / "a"
TABLE = LESSON / "arm_table.py"
FRAME_PERIOD_S = 1 / 30
BYTES_PER_FRAME = {"P1": 100, "P2": 10, "P3": 0}


def load_arm():
    spec = importlib.util.spec_from_file_location("arm_a", ARM_DIR / "arm_a.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["arm_a"] = module
    spec.loader.exec_module(module)
    return module


arm_a = load_arm()


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeCapture:
    def __init__(self, frames=20):
        self.frames = frames
        self.position = 0

    def grab(self):
        if self.position >= self.frames:
            return False
        self.position += 1
        return True

    def retrieve(self):
        return bytes(4 * 4 * 3)

    def rewind(self):
        self.position = 0


def make_backend(cost_s, clock=None):
    clock = clock or FakeClock()

    def build_pipeline(name, counter):
        def run(frame):
            assert len(frame) == 48
            counter.total += BYTES_PER_FRAME[name]
            clock.sleep(cost_s[name])
            time.sleep(0.005)

        return run

    return arm_a.Backend(lambda path: FakeCapture(), build_pipeline, clock, clock.sleep)


def run_arm(tmp_path, mode, cost_s, measure_s=1):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    stdout = io.StringIO()
    code = arm_a.main([mode, "clip.mp4", "0", str(measure_s), str(out_dir)], make_backend(cost_s), stdout)
    return code, stdout.getvalue(), out_dir


FAST = {"P1": 0.01, "P2": 0.01, "P3": 0.01}
P1_SLOWER_THAN_ITS_PERIOD = {"P1": 0.105, "P2": 0.01, "P3": 0.01}


def lines_of(output, prefix):
    return [line for line in output.splitlines() if line.startswith(prefix)]


def drops_of(output):
    return {line.split()[1].split("=")[1]: int(line.split("=")[-1]) for line in lines_of(output, "drops ")}


def test_entry_prints_every_interface_line_for_each_pipeline(tmp_path):
    code, output, _ = run_arm(tmp_path, "capacity", FAST)
    assert code == 0
    for pipeline in ("P1", "P2", "P3"):
        assert lines_of(output, f"frame pipeline={pipeline} latency_ms=")
        assert f"drops pipeline={pipeline} count=" in output
    assert len(lines_of(output, "frames_in count=")) == 1
    assert len(lines_of(output, "bytes_copied total=")) == 1


def test_log_is_accepted_by_arm_table(tmp_path):
    _, output, _ = run_arm(tmp_path, "capacity", FAST)
    log = tmp_path / "arm.log"
    log.write_text("@@ arm=a mode=capacity repeat=1 measured_s=1.00\n" + output + "cpu_cores=1.00\n")
    result = subprocess.run([sys.executable, str(TABLE), str(log)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_window_start_precedes_window_end(tmp_path):
    _, _, out_dir = run_arm(tmp_path, "capacity", FAST)
    assert (out_dir / "window_start").stat().st_mtime_ns < (out_dir / "window_end").stat().st_mtime_ns


def test_capacity_mode_reports_zero_drops_even_when_a_pipeline_is_slow(tmp_path):
    _, output, _ = run_arm(tmp_path, "capacity", P1_SLOWER_THAN_ITS_PERIOD)
    assert drops_of(output) == {"P1": 0, "P2": 0, "P3": 0}


def test_realtime_mode_counts_frames_skipped_while_late_as_drops(tmp_path):
    _, output, _ = run_arm(tmp_path, "realtime", P1_SLOWER_THAN_ITS_PERIOD)
    drops = drops_of(output)
    assert drops["P1"] > 0
    assert drops["P2"] == drops["P3"] == 0


def test_realtime_mode_paces_at_thirty_frames_per_second(tmp_path):
    _, output, _ = run_arm(tmp_path, "realtime", FAST, measure_s=1)
    assert len(lines_of(output, "frame pipeline=P2 ")) == 30


def test_frames_in_counts_source_frames_not_the_per_process_sum(tmp_path):
    _, output, _ = run_arm(tmp_path, "realtime", P1_SLOWER_THAN_ITS_PERIOD)
    drops = drops_of(output)
    read_by_pipeline = [len(lines_of(output, f"frame pipeline={p} ")) + drops[p] for p in drops]
    assert f"frames_in count={max(read_by_pipeline)}" in output


def test_table_bytes_per_frame_is_bytes_copied_over_source_frames(tmp_path):
    _, output, _ = run_arm(tmp_path, "realtime", FAST, measure_s=1)
    log = tmp_path / "arm.log"
    log.write_text("@@ arm=a mode=realtime repeat=1 measured_s=1.00\n" + output + "cpu_cores=1.00\n")
    table = subprocess.run([sys.executable, str(TABLE), str(log)], capture_output=True, text=True).stdout
    row = next(line for line in table.splitlines() if line.startswith("| a | all "))
    per_source_frame = sum(BYTES_PER_FRAME.values())
    assert row.split("|")[8].strip() == f"{per_source_frame} ({per_source_frame}-{per_source_frame})"


def test_bytes_copied_is_summed_from_the_counters_of_all_processes(tmp_path):
    _, output, _ = run_arm(tmp_path, "realtime", FAST, measure_s=1)
    per_pipeline = {p: len(lines_of(output, f"frame pipeline={p} ")) for p in BYTES_PER_FRAME}
    expected = sum(per_pipeline[p] * BYTES_PER_FRAME[p] for p in per_pipeline)
    assert f"bytes_copied total={expected}" in output


def test_a_pipeline_that_fails_makes_the_arm_exit_non_zero(tmp_path):
    clock = FakeClock()

    def build_pipeline(name, counter):
        def run(frame):
            if name == "P2":
                raise RuntimeError("model failed")
            clock.sleep(0.01)

        return run

    backend = arm_a.Backend(lambda path: FakeCapture(), build_pipeline, clock, clock.sleep)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    code = arm_a.main(["capacity", "clip.mp4", "0", "1", str(out_dir)], backend, io.StringIO())
    assert code == 1


def test_clip_shorter_than_the_window_is_looped_not_ended(tmp_path):
    _, output, _ = run_arm(tmp_path, "capacity", FAST, measure_s=1)
    assert len(lines_of(output, "frame pipeline=P1 ")) > FakeCapture().frames


def test_copy_counter_adds_bytes_of_each_tensor_moved_in_either_direction():
    class Tensor:
        def __init__(self, numel, element_size):
            self.n, self.size = numel, element_size

        def numel(self):
            return self.n

        def element_size(self):
            return self.size

        def to(self, device):
            return self

        def cpu(self):
            return self

    counter = arm_a.CopyCounter()
    counter.to_device(Tensor(6, 1), "cuda")
    counter.to_host(Tensor(1000, 4))
    assert counter.total == 4006


def test_mode_other_than_capacity_or_realtime_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        arm_a.main(["fast", "clip.mp4", "0", "1", str(tmp_path)], make_backend(FAST), io.StringIO())


def test_readme_arm_a_section_points_to_a_requirements_file_that_pins_exact_versions():
    readme = (LESSON / "README.md").read_text()
    arm_a_section = readme.split("## Arm A:")[1].split("## Arm B:")[0]
    assert "arms/a/requirements.txt" in arm_a_section
    assert "pip uninstall -y opencv-python opencv-python-headless" in arm_a_section
    pins = (ARM_DIR / "requirements.txt").read_text().split()
    assert pins == ["torch==2.8.0", "torchvision==0.23.0", "ultralytics==8.4.244", "numpy==1.26.4"]
