"""Lesson 24 arm B through its entry point. Fake capture, fake engines, fake clock: no board, no GPU, no timing thresholds."""

import contextlib
import importlib.util
import io
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

import test_arm_a
from test_arm_a import FAST, P1_SLOWER_THAN_ITS_PERIOD, FakeCapture, FakeClock, drops_of, lines_of

LESSON = Path(__file__).resolve().parent
ARM_DIR = LESSON / "arms" / "b"
TABLE = LESSON / "arm_table.py"
DETECTIONS = (10, 4)
SCORES = (5, 4)
FRAME_BYTES = 48
BYTES_PER_FRAME = {"P1": FRAME_BYTES + DETECTIONS[0] * DETECTIONS[1], "P2": FRAME_BYTES + SCORES[0] * SCORES[1], "P3": 0}


def load_arm():
    spec = importlib.util.spec_from_file_location("arm_b", ARM_DIR / "arm_b.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["arm_b"] = module
    spec.loader.exec_module(module)
    return module


arm_b = load_arm()
arm_a = test_arm_a.arm_a


class FakeTensor:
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

    def softmax(self, dim):
        return FakeTensor(*SCORES)

    def argmax(self):
        return 0


class FakeSeams:
    def __init__(self, clock, cost_s):
        self.clock, self.cost_s = clock, cost_s
        self.loaded = []

    def load_engine(self, path, dla_core=None):
        self.loaded.append((Path(path).name, dla_core))
        cost = self.cost_s["P1" if "yolo" in str(path) else "P2"]

        def run(tensor):
            self.clock.sleep(cost)
            time.sleep(0.005)
            return FakeTensor(*DETECTIONS)

        return run

    def prepare(self, frame, counter):
        assert len(frame) == FRAME_BYTES
        return counter.to_device(FakeTensor(FRAME_BYTES, 1), "cuda")

    def suppress(self, predictions):
        return FakeTensor(*DETECTIONS)

    def build_p3(self, counter):
        def run(frame):
            self.clock.sleep(self.cost_s["P3"])
            time.sleep(0.005)

        return run

    def seams(self):
        return arm_b.engines.Seams(
            self.load_engine,
            self.prepare,
            self.prepare,
            self.suppress,
            contextlib.nullcontext,
        )


@pytest.fixture(autouse=True)
def engine_environment(monkeypatch):
    monkeypatch.setenv("YOLO_ENGINE", "yolo.engine")
    monkeypatch.setenv("RESNET_ENGINE", "resnet.engine")


@pytest.fixture(autouse=True)
def fake_capture(monkeypatch):
    monkeypatch.setattr(arm_b.stock, "open_capture", lambda path: FakeCapture())


def run_arm(tmp_path, mode, cost_s, measure_s=1):
    clock = FakeClock()
    fakes = FakeSeams(clock, cost_s)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    stdout = io.StringIO()
    argv = [mode, "clip.mp4", "0", str(measure_s), str(out_dir)]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(arm_b.stock, "build_p3", fakes.build_p3)
        code = arm_a.main(argv, arm_b.backend(fakes.seams(), clock, clock.sleep), stdout)
    return code, stdout.getvalue(), out_dir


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
    log.write_text("@@ arm=b mode=capacity repeat=1 measured_s=1.00\n" + output + "cpu_cores=1.00\n")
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


def test_bytes_copied_counts_uint8_frames_in_and_engine_outputs_out(tmp_path):
    _, output, _ = run_arm(tmp_path, "realtime", FAST, measure_s=1)
    per_pipeline = {p: len(lines_of(output, f"frame pipeline={p} ")) for p in BYTES_PER_FRAME}
    expected = sum(per_pipeline[p] * BYTES_PER_FRAME[p] for p in per_pipeline)
    assert f"bytes_copied total={expected}" in output


def test_p1_loads_the_yolo_engine_on_the_gpu_and_p2_the_resnet_engine_on_dla_core_zero():
    fakes = FakeSeams(FakeClock(), FAST)
    build = arm_b.engines.make_build_pipeline(fakes.seams())
    build("P1", arm_a.CopyCounter())
    build("P2", arm_a.CopyCounter())
    assert fakes.loaded == [("yolo.engine", None), ("resnet.engine", 0)]


def test_p3_and_capture_are_arm_a_and_load_no_engine(monkeypatch):
    fakes = FakeSeams(FakeClock(), FAST)
    counter = arm_a.CopyCounter()
    sentinel = object()
    monkeypatch.setattr(arm_b.stock, "build_p3", lambda given: (given, sentinel))
    assert arm_b.engines.make_build_pipeline(fakes.seams())("P3", counter) == (counter, sentinel)
    assert fakes.loaded == []


def test_backend_captures_with_arm_a_capture_and_the_real_clock_by_default(monkeypatch):
    monkeypatch.undo()
    backend = arm_b.backend(FakeSeams(FakeClock(), FAST).seams())
    assert backend.open_capture is arm_b.stock.open_capture
    assert backend.clock is time.monotonic


def test_a_pipeline_that_fails_makes_the_arm_exit_non_zero(tmp_path):
    clock = FakeClock()
    fakes = FakeSeams(clock, FAST)
    seams = fakes.seams()

    def failing_suppress(predictions):
        raise RuntimeError("engine failed")

    broken = arm_b.engines.Seams(seams.load_engine, seams.prepare_yolo, seams.prepare_resnet, failing_suppress, seams.inference_mode)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    argv = ["capacity", "clip.mp4", "0", "1", str(out_dir)]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(arm_b.stock, "build_p3", fakes.build_p3)
        assert arm_a.main(argv, arm_b.backend(broken, clock, clock.sleep), io.StringIO()) == 1


def test_table_bytes_per_frame_is_bytes_copied_over_source_frames(tmp_path):
    _, output, _ = run_arm(tmp_path, "realtime", FAST, measure_s=1)
    log = tmp_path / "arm.log"
    log.write_text("@@ arm=b mode=realtime repeat=1 measured_s=1.00\n" + output + "cpu_cores=1.00\n")
    table = subprocess.run([sys.executable, str(TABLE), str(log)], capture_output=True, text=True).stdout
    row = next(line for line in table.splitlines() if line.startswith("| b | all "))
    per_source_frame = sum(BYTES_PER_FRAME.values())
    assert row.split("|")[8].strip() == f"{per_source_frame} ({per_source_frame}-{per_source_frame})"


def test_run_script_is_executable():
    assert (ARM_DIR / "run").stat().st_mode & stat.S_IXUSR
