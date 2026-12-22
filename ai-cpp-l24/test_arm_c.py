"""Lesson 24 arm C off the board: the YOLOv8 decode against synthetic heads, the DeepStream configs, and the entry point on a fake session."""

import configparser
import importlib.util
import io
import os
import statistics
import stat
import subprocess
import sys
import time
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from test_arm_a import FakeClock, drops_of, lines_of

LESSON = Path(__file__).resolve().parent
ARM_DIR = LESSON / "arms" / "c"
TABLE = LESSON / "arm_table.py"
BOARD_SCRIPT = LESSON / "arm_c_board.sh"
COST_S = {"P1": 0.25, "P2": 0.5, "P3": 0.125}
APPSINK_BYTES = 1920 * 1080
PARSER_BYTES = 84 * 8400 * 4
SCORES_BYTES = 1000 * 4

PROBE = r"""
#include "yolov8_decode.hpp"
#include <cstdio>
#include <vector>

int main()
{
    std::size_t anchors{}, classes{};
    std::scanf("%zu %zu", &anchors, &classes);
    std::vector<float> thresholds(classes), head((yolov8::box_rows + classes) * anchors);
    for (auto& value : thresholds) std::scanf("%f", &value);
    for (auto& value : head) std::scanf("%f", &value);
    for (auto const& box : yolov8::decode(head, anchors, thresholds))
        std::printf("%u %.9g %.9g %.9g %.9g %.9g\n", box.class_id, box.confidence, box.left, box.top, box.width, box.height);
}
"""


def load_arm():
    spec = importlib.util.spec_from_file_location("arm_c", ARM_DIR / "arm_c.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["arm_c"] = module
    spec.loader.exec_module(module)
    return module


arm_c = load_arm()


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    build = tmp_path_factory.mktemp("probe")
    (build / "probe.cpp").write_text(PROBE)
    binary = build / "probe"
    subprocess.run(["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{ARM_DIR}", str(build / "probe.cpp"), "-o", str(binary)], check=True)
    return binary


def head(classes, anchors):
    return np.zeros((4 + classes, anchors), dtype=np.float32)


def decode(probe, tensor, thresholds):
    anchors = tensor.shape[1]
    text = f"{anchors} {len(thresholds)}\n" + " ".join(map(str, thresholds)) + "\n" + " ".join(map(repr, tensor.ravel().tolist()))
    result = subprocess.run([str(probe)], input=text, capture_output=True, text=True, check=True)
    return [tuple(float(field) for field in line.split()) for line in result.stdout.splitlines()]


def test_head_is_read_attribute_major_with_centre_boxes_in_network_pixels(probe):
    tensor = head(classes=8, anchors=3)
    tensor[0:4, 1] = (100, 200, 50, 20)
    tensor[4 + 7, 1] = 0.5
    assert decode(probe, tensor, [0.25] * 8) == [(7, 0.5, 75, 190, 50, 20)]


def test_score_equal_to_the_threshold_is_rejected_and_just_above_it_is_kept(probe):
    tensor = head(classes=1, anchors=2)
    tensor[4, 0] = 0.25
    tensor[4, 1] = 0.2578125
    assert [box[1] for box in decode(probe, tensor, [0.25])] == [0.2578125]


def test_only_the_best_class_of_an_anchor_is_reported(probe):
    tensor = head(classes=6, anchors=1)
    tensor[4 + 2, 0] = 0.5
    tensor[4 + 5, 0] = 0.75
    assert [(box[0], box[1]) for box in decode(probe, tensor, [0.25] * 6)] == [(5, 0.75)]


def test_each_class_is_held_to_its_own_threshold(probe):
    tensor = head(classes=2, anchors=2)
    tensor[4 + 0, 0] = 0.375
    tensor[4 + 1, 1] = 0.375
    assert [box[0] for box in decode(probe, tensor, [0.5, 0.25])] == [1]


def test_parser_exports_the_function_the_p1_config_names():
    parser = (ARM_DIR / "yolov8_parser.cpp").read_text()
    name = config_of(arm_c.nvinfer_configs("y.engine", "r.engine", "lib.so")["p1"])["property"]["parse-bbox-func-name"]
    assert f"CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE({name})" in parser


def config_of(text):
    parser = configparser.ConfigParser()
    parser.read_string(text)
    return parser


def test_p1_config_runs_the_repo_parser_with_arm_b_thresholds_and_nms():
    config = config_of(arm_c.nvinfer_configs("/e/yolo.engine", "/e/resnet.engine", "/s/libyolov8_parser.so")["p1"])
    stock = arm_c.stock
    assert config["property"]["model-engine-file"] == "/e/yolo.engine"
    assert config["property"]["custom-lib-path"] == "/s/libyolov8_parser.so"
    assert config["property"]["cluster-mode"] == "2"
    assert config["property"]["num-detected-classes"] == "80"
    assert config["property"]["maintain-aspect-ratio"] == "0"
    assert config["property"]["model-color-format"] == "0"
    assert np.float32(config["property"]["net-scale-factor"]) == np.float32(1 / 255)
    assert float(config["class-attrs-all"]["pre-cluster-threshold"]) == stock.YOLO_CONFIDENCE
    assert float(config["class-attrs-all"]["nms-iou-threshold"]) == stock.YOLO_IOU


def test_p2_config_runs_the_resnet_engine_on_dla_core_zero_with_imagenet_mean_and_one_scale():
    config = config_of(arm_c.nvinfer_configs("/e/yolo.engine", "/e/resnet.engine", "/s/lib.so")["p2"])["property"]
    stock = arm_c.stock
    assert config["model-engine-file"] == "/e/resnet.engine"
    assert (config["enable-dla"], config["use-dla-core"], config["network-type"]) == ("1", "0", "1")
    assert config["offsets"] == ";".join(f"{mean * 255:g}" for mean in stock.IMAGENET_MEAN)
    assert np.float32(config["net-scale-factor"]) == np.float32(1 / (255 * statistics.fmean(stock.IMAGENET_STD)))


def launch(mode):
    return arm_c.launch_description(mode, "/clips/clip.mp4", {"p1": "/o/p1.txt", "p2": "/o/p2.txt"})


def test_capacity_launch_free_runs_and_its_queues_block():
    description = launch("capacity")
    assert "identity name=source sync=false" in description
    assert "leaky" not in description


def test_realtime_launch_paces_the_source_and_its_queues_drop_the_oldest_frame():
    description = launch("realtime")
    assert "identity name=source sync=true" in description
    for pipeline in arm_c.PIPELINES:
        assert f"queue name=queue_{pipeline} leaky=downstream" in description


def test_launch_loops_the_clip_and_feeds_every_branch_from_one_tee():
    description = launch("capacity")
    assert "nvurisrcbin uri=file:///clips/clip.mp4 file-loop=true" in description
    assert description.count("front.") == 3
    assert "config-file-path=/o/p1.txt" in description and "config-file-path=/o/p2.txt" in description


def test_p3_copies_nvmm_to_grey_system_memory_on_vic_in_both_modes():
    for mode in arm_c.MODES:
        description = launch(mode)
        assert "! nvvideoconvert copy-hw=2 ! video/x-raw,format=GRAY8 ! appsink name=sink_P3" in description


class FakeSession:
    def __init__(self, clock, recorder, loading_polls=0, overruns_per_poll=0, error_at_poll=None, silent_polls=(), loop_at_poll=None, loop_again_at_poll=None, eos_at_poll=None, bus_events=(), stall_state_at_poll=None):
        self.clock, self.recorder = clock, recorder
        self.eos_at_poll, self.bus_events = eos_at_poll, dict(bus_events)
        self.stall_state_at_poll = stall_state_at_poll
        self.loading_polls, self.overruns_per_poll, self.error_at_poll = loading_polls, overruns_per_poll, error_at_poll
        self.silent_polls, self.loop_at_poll, self.loop_again_at_poll = set(silent_polls), loop_at_poll, loop_again_at_poll
        self.polls, self.parser_total, self.stopped = 0, 0, False

    def poll(self, timeout_s):
        self.polls += 1
        time.sleep(0.002)
        if self.polls == self.error_at_poll:
            return "nvinfer: engine failed"
        start = self.clock.now
        if self.polls == self.eos_at_poll:
            self.recorder.end_of_stream()
        if self.polls == self.stall_state_at_poll:
            self.recorder.stall_state = "PAUSED"
        if self.polls in self.bus_events:
            self.recorder.bus_event(*self.bus_events[self.polls])
        if self.eos_at_poll is not None and self.polls >= self.eos_at_poll:
            self.clock.now = start + 1.0
            return None
        if self.polls in (self.loop_at_poll, self.loop_again_at_poll):
            self.recorder.end_of_stream()
            self.recorder.loop_started()
        if self.polls > self.loading_polls and self.polls not in (self.loop_at_poll, self.loop_again_at_poll) and self.polls not in self.silent_polls:
            self.recorder.ready(self.polls)
            for pipeline in sorted(COST_S, key=COST_S.get):
                self.clock.now = start + COST_S[pipeline]
                if pipeline == "P3":
                    self.recorder.copied(APPSINK_BYTES)
                if pipeline == "P1":
                    self.parser_total += PARSER_BYTES
                self.recorder.done(pipeline, self.polls)
            for pipeline in arm_c.PIPELINES:
                for _ in range(self.overruns_per_poll):
                    self.recorder.overrun(pipeline)
        self.clock.now = start + 1.0
        return None

    def parser_bytes(self):
        return self.parser_total

    def stop(self):
        self.stopped = True


class FakeBackend:
    def __init__(self, **session_options):
        self.clock = FakeClock()
        self.session_options = session_options
        self.sessions = []

    def open_session(self, description, recorder, loop_method="file_loop"):
        self.description, self.loop_method = description, loop_method
        self.sessions.append(FakeSession(self.clock, recorder, **self.session_options))
        return self.sessions[-1]

    def backend(self):
        return arm_c.Backend(self.open_session, self.clock)


@pytest.fixture(autouse=True)
def engine_environment(monkeypatch):
    monkeypatch.setenv("YOLO_ENGINE", "/e/yolo.engine")
    monkeypatch.setenv("RESNET_ENGINE", "/e/resnet.engine")
    monkeypatch.setenv("YOLOV8_PARSER_LIB", "/s/libyolov8_parser.so")


def run_arm(tmp_path, mode, warmup_s=2, measure_s=4, **session_options):
    fake = FakeBackend(**session_options)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    stdout = io.StringIO()
    code = arm_c.main([mode, "/clips/clip.mp4", str(warmup_s), str(measure_s), str(out_dir)], fake.backend(), stdout)
    return code, stdout.getvalue(), out_dir, fake


def test_entry_prints_every_interface_line_for_each_pipeline(tmp_path):
    code, output, _, _ = run_arm(tmp_path, "capacity")
    assert code == 0
    for pipeline in arm_c.PIPELINES:
        assert lines_of(output, f"frame pipeline={pipeline} latency_ms=")
        assert f"drops pipeline={pipeline} count=" in output
    assert len(lines_of(output, "frames_in count=")) == 1
    assert len(lines_of(output, "bytes_copied total=")) == 1


def test_log_is_accepted_by_arm_table(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "realtime", overruns_per_poll=1)
    log = tmp_path / "arm.log"
    log.write_text("@@ arm=c mode=realtime repeat=1 measured_s=4.00\n" + output + "cpu_cores=1.00\n")
    result = subprocess.run([sys.executable, str(TABLE), str(log)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_latency_runs_from_the_tee_to_the_end_of_each_branch(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity")
    for pipeline, cost_s in COST_S.items():
        assert set(lines_of(output, f"frame pipeline={pipeline} ")) == {f"frame pipeline={pipeline} latency_ms={cost_s * 1000:.3f}"}


def test_window_counts_only_frames_that_reach_the_tee_inside_it(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=4)
    assert "frames_in count=4" in output
    assert len(lines_of(output, "frame pipeline=P1 ")) == 4


def test_window_starts_only_after_a_frame_has_left_every_branch(tmp_path):
    _, output, out_dir, fake = run_arm(tmp_path, "capacity", warmup_s=0, measure_s=4, loading_polls=3)
    assert "frames_in count=4" in output
    assert (out_dir / "window_start").stat().st_mtime_ns < (out_dir / "window_end").stat().st_mtime_ns


def test_bytes_copied_is_appsink_frames_plus_parser_reads_plus_p2_scores_inside_the_window(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=4)
    assert f"bytes_copied total={4 * (APPSINK_BYTES + PARSER_BYTES + SCORES_BYTES)}" in output


def test_capacity_mode_reports_zero_drops_even_when_queues_fill(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", overruns_per_poll=2)
    assert drops_of(output) == {"P1": 0, "P2": 0, "P3": 0}


def test_realtime_mode_counts_queue_overruns_inside_the_window_as_drops(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "realtime", warmup_s=2, measure_s=4, overruns_per_poll=2)
    assert drops_of(output) == {"P1": 8, "P2": 8, "P3": 8}


def test_pipeline_error_makes_the_arm_exit_non_zero_and_stops_the_session(tmp_path):
    code, output, out_dir, fake = run_arm(tmp_path, "capacity", error_at_poll=5)
    assert code == 1
    assert not (out_dir / "window_end").exists()
    assert fake.sessions[0].stopped


def test_arm_that_never_gets_a_frame_through_exits_before_its_window(tmp_path, monkeypatch):
    monkeypatch.setattr(arm_c, "FIRST_FRAME_TIMEOUT_S", 5)
    code, _, out_dir, _ = run_arm(tmp_path, "capacity", loading_polls=100)
    assert code == 1
    assert not (out_dir / "window_start").exists()


def test_session_is_opened_on_the_mode_launch_and_configs_written_to_out_dir(tmp_path):
    _, _, out_dir, fake = run_arm(tmp_path, "realtime")
    assert fake.description == arm_c.launch_description("realtime", "/clips/clip.mp4", arm_c.config_paths(out_dir))
    assert "custom-lib-path=/s/libyolov8_parser.so" in (out_dir / "p1_yolov8.txt").read_text()


def test_relative_engine_and_parser_paths_reach_nvinfer_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for variable, name in (("YOLO_ENGINE", "yolo.engine"), ("RESNET_ENGINE", "resnet.engine"), ("YOLOV8_PARSER_LIB", "lib.so")):
        monkeypatch.setenv(variable, name)
    _, _, out_dir, _ = run_arm(tmp_path, "capacity")
    p1 = config_of((out_dir / "p1_yolov8.txt").read_text())["property"]
    p2 = config_of((out_dir / "p2_resnet50.txt").read_text())["property"]
    assert (p1["model-engine-file"], p1["custom-lib-path"]) == (str(tmp_path / "yolo.engine"), str(tmp_path / "lib.so"))
    assert p2["model-engine-file"] == str(tmp_path / "resnet.engine")


@pytest.mark.parametrize(("choice", "element"), [
    ("copy_vic", "! nvvideoconvert copy-hw=2 ! video/x-raw,format=GRAY8"),
    ("compute_gpu", "! nvvideoconvert compute-hw=1 ! video/x-raw,format=GRAY8"),
    ("stock", "! nvvideoconvert ! video/x-raw,format=GRAY8"),
])
def test_p3_conversion_is_chosen_by_environment_and_keeps_the_grey_system_memory_output(tmp_path, monkeypatch, choice, element):
    monkeypatch.setenv("P3_CONVERT", choice)
    _, _, _, fake = run_arm(tmp_path, "capacity")
    assert element in fake.description


def test_unknown_p3_conversion_stops_the_arm_before_the_session_opens(tmp_path, monkeypatch):
    monkeypatch.setenv("P3_CONVERT", "cpu")
    with pytest.raises(SystemExit, match="P3_CONVERT must be one of copy_vic, compute_gpu, stock, got cpu"):
        run_arm(tmp_path, "capacity")


def test_timeline_reports_frames_through_the_tee_for_every_second_of_the_window(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=4)
    assert lines_of(output, "timeline ") == [f"timeline second={second} frames=1" for second in range(4)]


def test_a_second_with_no_frame_through_the_tee_shows_as_a_zero_in_the_timeline(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=4, silent_polls={5})
    assert lines_of(output, "timeline ") == ["timeline second=0 frames=1", "timeline second=1 frames=0", "timeline second=2 frames=1", "timeline second=3 frames=1"]


def test_loop_restart_time_runs_from_the_restart_to_the_next_frame_through_the_tee(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=4, loop_at_poll=4)
    assert lines_of(output, "loop ") == ["loop restart_ms=1000.000"]


def test_run_without_a_loop_restart_prints_no_loop_line(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity")
    assert not lines_of(output, "loop ")


def test_log_with_timeline_and_loop_lines_is_accepted_by_arm_table(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", loop_at_poll=4)
    log = tmp_path / "arm.log"
    log.write_text("@@ arm=c mode=capacity repeat=1 measured_s=4.00\n" + output + "cpu_cores=1.00\n")
    result = subprocess.run([sys.executable, str(TABLE), str(log)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_log_names_the_loop_method_the_arm_ran_with(tmp_path, monkeypatch):
    monkeypatch.setenv("LOOP_METHOD", "seek")
    _, output, _, _ = run_arm(tmp_path, "capacity")
    assert lines_of(output, "loop_method ") == ["loop_method name=seek"]


def test_log_counts_every_loop_seek_even_outside_the_window_and_before_a_frame_follows(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=4, loop_at_poll=1, loop_again_at_poll=5)
    assert lines_of(output, "loop_seeks ") == ["loop_seeks count=2"]


def test_log_reports_zero_loop_seeks_when_end_of_stream_never_reaches_the_bus(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity")
    assert lines_of(output, "loop_seeks ") == ["loop_seeks count=0"]


def test_seek_loop_method_turns_the_sources_own_loop_off_and_is_passed_to_the_session(tmp_path, monkeypatch):
    monkeypatch.setenv("LOOP_METHOD", "seek")
    _, _, _, fake = run_arm(tmp_path, "capacity")
    assert "nvurisrcbin uri=file:///clips/clip.mp4 file-loop=false" in fake.description
    assert "file-loop=true" not in fake.description
    assert fake.loop_method == "seek"


def test_loop_method_defaults_to_the_sources_own_file_loop(tmp_path):
    _, _, _, fake = run_arm(tmp_path, "capacity")
    assert "file-loop=true" in fake.description
    assert fake.loop_method == "file_loop"


def test_unknown_loop_method_stops_the_arm_before_the_session_opens(tmp_path, monkeypatch):
    monkeypatch.setenv("LOOP_METHOD", "concat")
    with pytest.raises(SystemExit, match="LOOP_METHOD must be one of file_loop, seek, probe, got concat"):
        run_arm(tmp_path, "capacity")


def test_probe_loop_method_turns_the_sources_own_loop_off(tmp_path, monkeypatch):
    monkeypatch.setenv("LOOP_METHOD", "probe")
    _, output, _, fake = run_arm(tmp_path, "capacity")
    assert "file-loop=false" in fake.description
    assert fake.loop_method == "probe"
    assert lines_of(output, "loop_method ") == ["loop_method name=probe"]


def test_stream_that_ends_inside_the_window_reports_the_seconds_it_streamed(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=6, eos_at_poll=8)
    assert lines_of(output, "window_truncated ") == ["window_truncated streamed_s=3.000 reason=eos"]


def test_stream_that_keeps_delivering_reports_no_truncated_window(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity")
    assert not lines_of(output, "window_truncated ")


def test_a_frame_after_end_of_stream_means_the_stream_looped_and_the_window_is_whole(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", loop_at_poll=4)
    assert not lines_of(output, "window_truncated ")


def test_realtime_window_is_never_reported_as_truncated(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "realtime", warmup_s=2, measure_s=6, eos_at_poll=8)
    assert not lines_of(output, "window_truncated ")


def test_end_of_stream_before_the_window_opens_does_not_truncate_it(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=4, loop_at_poll=1)
    assert not lines_of(output, "window_truncated ")


def test_truncated_log_is_accepted_by_arm_table_and_labelled_with_the_streamed_seconds(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=6, eos_at_poll=8)
    log = tmp_path / "arm.log"
    log.write_text("@@ arm=c mode=capacity repeat=1 measured_s=6.00\n" + output + "cpu_cores=1.00\n")
    result = subprocess.run([sys.executable, str(TABLE), str(log)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "ended at end of stream after 3 s" in result.stdout


def test_bus_events_inside_the_window_are_logged_with_the_time_since_the_window_started(tmp_path):
    events = {5: ("EOS", "nvurisrcbin0", ""), 6: ("WARNING", "mux", "no segment\nevent")}
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=6, bus_events=events)
    assert lines_of(output, "bus ") == [
        "bus t_s=1.000 event=EOS src=nvurisrcbin0",
        "bus t_s=2.000 event=WARNING src=mux text=no segment event",
    ]


def test_bus_events_outside_the_window_are_not_logged(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=4, bus_events={1: ("EOS", "x", "")})
    assert not lines_of(output, "bus ")


def test_bus_log_is_capped_so_a_chatty_pipeline_cannot_flood_the_arm_log(tmp_path):
    events = {poll: ("WARNING", "x", "w") for poll in range(3, 40)}
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=40, bus_events=events)
    assert len(lines_of(output, "bus ")) == arm_c.MAX_BUS_LINES


class FakeBus:
    def __init__(self, message):
        self.message = message

    def timed_pop_filtered(self, timeout, types):
        return self.message


def message_from(source, kind, **extra):
    return SimpleNamespace(type=kind, src=SimpleNamespace(get_name=lambda: source), **extra)


def deepstream_session(loop_method, recorder, seek_result=True, message=None):
    deepstream = importlib.import_module("deepstream")
    gst = SimpleNamespace(
        SECOND=1,
        Format=SimpleNamespace(TIME="time"),
        SeekFlags=SimpleNamespace(FLUSH="flush"),
        MessageType=SimpleNamespace(ERROR=1, EOS=2, WARNING=4, STATE_CHANGED=8),
        State=SimpleNamespace(PLAYING="PLAYING"),
        Element=SimpleNamespace(state_get_name=lambda state: state),
        PadProbeReturn=SimpleNamespace(OK="ok", DROP="drop"),
        EventType=SimpleNamespace(EOS="eos"),
    )
    pipeline = SimpleNamespace(seeks=[], seek_simple=lambda *args: pipeline.seeks.append(args) or seek_result)
    session = object.__new__(deepstream.Session)
    session.Gst, session.recorder, session.loop_method = gst, recorder, loop_method
    session.pipeline, session.bus = pipeline, FakeBus(message or message_from("nvurisrcbin0", 2))
    session.seek_error, session.restart_thread = None, None
    return session, pipeline


@pytest.fixture
def deepstream_on_path(monkeypatch):
    monkeypatch.syspath_prepend(str(ARM_DIR))
    monkeypatch.syspath_prepend(str(LESSON / "arms" / "a"))
    sys.modules.pop("deepstream", None)


def test_end_of_stream_with_the_seek_loop_flushes_back_to_the_start_and_marks_the_restart(deepstream_on_path):
    recorder = arm_c.Recorder("capacity", FakeClock())
    session, pipeline = deepstream_session("seek", recorder)
    assert session.poll(0.1) is None
    assert pipeline.seeks == [("time", "flush", 0)]
    assert recorder.loop_pending_at is not None


def test_end_of_stream_with_the_file_loop_method_still_means_the_clip_did_not_loop(deepstream_on_path):
    session, pipeline = deepstream_session("file_loop", arm_c.Recorder("capacity", FakeClock()))
    assert session.poll(0.1) == "end of stream: the clip did not loop"
    assert pipeline.seeks == []


def test_a_refused_seek_ends_the_run_with_an_error(deepstream_on_path):
    session, _ = deepstream_session("seek", arm_c.Recorder("capacity", FakeClock()), seek_result=False)
    assert session.poll(0.1) == "flushing seek to the start was refused"


def recording_recorder(mode="capacity"):
    recorder = arm_c.Recorder(mode, FakeClock())
    recorder.set_recording(True)
    return recorder


def test_end_of_stream_in_the_capacity_window_with_the_file_loop_method_does_not_stop_the_run(deepstream_on_path):
    recorder = recording_recorder()
    session, pipeline = deepstream_session("file_loop", recorder)
    assert session.poll(0.1) is None
    assert pipeline.seeks == []
    assert recorder.eos_pending_at is not None


def test_end_of_stream_in_the_realtime_window_still_means_the_clip_did_not_loop(deepstream_on_path):
    session, _ = deepstream_session("file_loop", recording_recorder("realtime"))
    assert session.poll(0.1) == "end of stream: the clip did not loop"


def test_end_of_stream_message_is_logged_with_its_source(deepstream_on_path):
    recorder = recording_recorder()
    session, _ = deepstream_session("file_loop", recorder)
    session.poll(0.1)
    assert recorder.bus_lines == [(0.0, "EOS", "nvurisrcbin0", "")]


def test_state_change_to_a_non_playing_state_is_logged_with_both_states(deepstream_on_path):
    recorder = recording_recorder()
    message = message_from("mux", 8, parse_state_changed=lambda: ("PLAYING", "PAUSED", "VOID_PENDING"))
    session, _ = deepstream_session("file_loop", recorder, message=message)
    assert session.poll(0.1) is None
    assert recorder.bus_lines == [(0.0, "STATE_CHANGED", "mux", "PLAYING->PAUSED")]


def test_state_change_to_playing_is_not_logged(deepstream_on_path):
    recorder = recording_recorder()
    message = message_from("mux", 8, parse_state_changed=lambda: ("PAUSED", "PLAYING", "VOID_PENDING"))
    session, _ = deepstream_session("file_loop", recorder, message=message)
    session.poll(0.1)
    assert recorder.bus_lines == []


def test_warning_is_logged_and_does_not_stop_the_run(deepstream_on_path):
    recorder = recording_recorder()
    message = message_from("mux", 4, parse_warning=lambda: (SimpleNamespace(message="late buffer"), "dbg"))
    session, _ = deepstream_session("file_loop", recorder, message=message)
    assert session.poll(0.1) is None
    assert recorder.bus_lines == [(0.0, "WARNING", "mux", "late buffer")]


def test_error_is_logged_and_still_ends_the_run(deepstream_on_path):
    recorder = recording_recorder()
    message = message_from("infer_P1", 1, parse_error=lambda: (SimpleNamespace(message="engine failed"), "dbg"))
    session, _ = deepstream_session("file_loop", recorder, message=message)
    assert session.poll(0.1) == "infer_P1: engine failed (dbg)"
    assert recorder.bus_lines == [(0.0, "ERROR", "infer_P1", "engine failed")]


def eos_probe(recorder, seek_result=True):
    session, pipeline = deepstream_session("probe", recorder, seek_result)
    info = SimpleNamespace(get_event=lambda: SimpleNamespace(type="eos"))
    return session, pipeline, info


def test_probe_method_drops_end_of_stream_and_seeks_to_the_start_off_the_streaming_thread(deepstream_on_path):
    recorder = recording_recorder()
    session, pipeline, info = eos_probe(recorder)
    assert session.on_source_event(None, info) == "drop"
    session.restart_thread.join()
    assert pipeline.seeks == [("time", "flush", 0)]
    assert recorder.loop_seeks == 1 and recorder.loop_pending_at is not None
    assert recorder.eos_pending_at is not None


def test_probe_method_passes_every_other_event_through_untouched(deepstream_on_path):
    session, pipeline, _ = eos_probe(recording_recorder())
    other = SimpleNamespace(get_event=lambda: SimpleNamespace(type="segment"))
    assert session.on_source_event(None, other) == "ok"
    assert pipeline.seeks == [] and session.restart_thread is None


def test_probe_method_reports_a_refused_seek_on_the_next_poll(deepstream_on_path):
    session, _, info = eos_probe(recording_recorder(), seek_result=False)
    session.on_source_event(None, info)
    session.restart_thread.join()
    assert session.poll(0.1) == "flushing seek to the start was refused"


def test_run_script_is_executable():
    assert (ARM_DIR / "run").stat().st_mode & stat.S_IXUSR


def board(tmp_path, load, **overrides):
    loadavg = tmp_path / "loadavg"
    loadavg.write_text(f"{load} 0.50 0.50 1/100 1234\n")
    env = {"PATH": "/usr/bin:/bin", "LOADAVG": str(loadavg), "CLIP": "/c.mp4", "YOLO_ENGINE": "/y.engine", "RESNET_ENGINE": "/r.engine"} | overrides
    return subprocess.run([str(BOARD_SCRIPT)], env=env, capture_output=True, text=True)


def test_board_script_refuses_to_start_at_a_load_of_one(tmp_path):
    result = board(tmp_path, "1.00")
    assert result.returncode != 0
    assert "load 1.00 is not below 1.0" in result.stderr


def test_board_script_names_a_missing_cuda_runtime_header_before_building(tmp_path):
    result = board(tmp_path, "0.50", CUDA_INCLUDE="/no/cuda/include")
    assert result.returncode != 0
    assert "missing: test -f /no/cuda/include/cuda_runtime_api.h" in result.stderr


def test_board_script_passes_the_load_check_just_below_one(tmp_path):
    result = board(tmp_path, "0.99")
    assert "is not below" not in result.stderr
    assert "missing:" in result.stderr


DIAGNOSE_SCRIPT = LESSON / "arm_c_diagnose.sh"


def diagnose(tmp_path, load, **overrides):
    loadavg = tmp_path / "loadavg"
    loadavg.write_text(f"{load} 0.50 0.50 1/100 1234\n")
    scratch_parent = tmp_path / "tmp"
    scratch_parent.mkdir(exist_ok=True)
    env = {"PATH": "/usr/bin:/bin", "TMPDIR": str(scratch_parent), "LOADAVG": str(loadavg),
           "CLIP": "/c.mp4", "YOLO_ENGINE": "/y.engine", "RESNET_ENGINE": "/r.engine"} | overrides
    return subprocess.run([str(DIAGNOSE_SCRIPT)], env=env, capture_output=True, text=True)


def test_diagnose_script_refuses_to_start_at_a_load_of_one(tmp_path):
    result = diagnose(tmp_path, "1.00")
    assert result.returncode != 0
    assert "load 1.00 is not below 1.0" in result.stderr


def test_diagnose_script_passes_the_load_check_just_below_one(tmp_path):
    result = diagnose(tmp_path, "0.99")
    assert "is not below" not in result.stderr
    assert "missing: test -s /c.mp4" in result.stderr


def test_diagnose_script_rejects_an_unknown_experiment_before_touching_the_board(tmp_path):
    result = diagnose(tmp_path, "0.50", EXPERIMENTS="baseline_capacity no_such_thing")
    assert result.returncode != 0
    assert "unknown experiment: no_such_thing" in result.stderr
    assert "missing:" not in result.stderr


def test_diagnose_script_names_a_missing_trtexec_when_a_load_experiment_needs_it(tmp_path):
    result = diagnose(tmp_path, "0.50", EXPERIMENTS="after_dla_load", TRTEXEC="/no/trtexec")
    assert result.returncode != 0
    assert "missing: test -x /no/trtexec" in result.stderr


def test_diagnose_script_names_a_missing_trtexec_for_an_experiment_behind_the_gpu_load_prelude(tmp_path):
    result = diagnose(tmp_path, "0.50", EXPERIMENTS="pre_p3_copy_vic", TRTEXEC="/no/trtexec")
    assert result.returncode != 0
    assert "missing: test -x /no/trtexec" in result.stderr


def test_diagnose_script_does_not_ask_for_trtexec_when_no_experiment_needs_it(tmp_path):
    result = diagnose(tmp_path, "0.50", EXPERIMENTS="p2_gpu_engine", TRTEXEC="/no/trtexec")
    assert "missing:" in result.stderr
    assert "trtexec" not in result.stderr


def test_diagnose_script_removes_its_scratch_directory_on_exit(tmp_path):
    result = diagnose(tmp_path, "0.50")
    assert "missing:" in result.stderr
    assert list((tmp_path / "tmp").iterdir()) == []


def test_diagnose_script_is_executable():
    assert DIAGNOSE_SCRIPT.stat().st_mode & stat.S_IXUSR


STALLED = set(range(8, 60))


def test_window_that_ends_in_a_stall_reports_the_seconds_streamed_before_it(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=10, silent_polls=STALLED)
    assert lines_of(output, "window_truncated ") == ["window_truncated streamed_s=3.000 reason=stall"]


def test_a_gap_that_ends_with_frames_again_is_not_a_stall(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=10, silent_polls={7, 8, 9, 10})
    assert not lines_of(output, "window_truncated ")


def test_a_trailing_gap_shorter_than_the_stall_threshold_is_not_a_stall(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=4, silent_polls={7})
    assert not lines_of(output, "window_truncated ")


def test_stall_threshold_comes_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("STREAM_STALL_S", "1")
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=4, silent_polls={7})
    assert lines_of(output, "window_truncated ") == ["window_truncated streamed_s=2.000 reason=stall"]


@pytest.mark.parametrize("value", ["soon", "0", "-1"])
def test_unknown_stall_threshold_exits_two_before_the_session_opens(tmp_path, monkeypatch, value):
    monkeypatch.setenv("STREAM_STALL_S", value)
    with pytest.raises(SystemExit) as stopped:
        run_arm(tmp_path, "capacity")
    assert stopped.value.code == 2


def test_realtime_window_is_never_reported_as_stalled(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "realtime", warmup_s=2, measure_s=10, silent_polls=STALLED)
    assert not lines_of(output, "window_truncated ")


def test_stalled_log_is_accepted_by_arm_table_and_labelled_as_a_stall(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=10, silent_polls=STALLED)
    log = tmp_path / "arm.log"
    log.write_text("@@ arm=c mode=capacity repeat=1 measured_s=10.00\n" + output + "cpu_cores=1.00\n")
    result = subprocess.run([sys.executable, str(TABLE), str(log)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "stream stalled after 3 s" in result.stdout


def test_a_seek_inside_the_window_reports_how_many_frames_followed_in_one_and_five_seconds(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=10, loop_at_poll=5)
    assert lines_of(output, "loop_resume ") == ["loop_resume seek_t_s=1.000 frames_after_1s=1 frames_after_5s=5"]


def test_resume_count_is_not_available_when_the_window_ends_before_the_horizon(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=4, loop_at_poll=5)
    assert lines_of(output, "loop_resume ") == ["loop_resume seek_t_s=1.000 frames_after_1s=1 frames_after_5s=n/a"]


def test_a_seek_that_no_frame_follows_reports_zero_frames(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=10, loop_at_poll=5, silent_polls=set(range(6, 60)))
    assert lines_of(output, "loop_resume ") == ["loop_resume seek_t_s=1.000 frames_after_1s=0 frames_after_5s=0"]


def test_a_seek_before_the_window_opens_prints_no_resume_line(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=4, loop_at_poll=1)
    assert not lines_of(output, "loop_resume ")


def test_stall_state_is_printed_once_when_the_session_recorded_one(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity", warmup_s=2, measure_s=10, silent_polls=STALLED, stall_state_at_poll=9)
    assert lines_of(output, "stall_state ") == ["stall_state state=PAUSED"]


def test_no_stall_state_line_without_a_stall(tmp_path):
    _, output, _, _ = run_arm(tmp_path, "capacity")
    assert not lines_of(output, "stall_state ")


def stalling_recorder(clock, stall_s=3.0):
    recorder = arm_c.Recorder("capacity", clock, stall_s)
    recorder.set_recording(True)
    return recorder


def test_session_reads_the_pipeline_state_the_first_time_the_recorder_sees_a_stall(deepstream_on_path):
    clock = FakeClock()
    recorder = stalling_recorder(clock)
    session, pipeline = deepstream_session("file_loop", recorder, message=None)
    session.bus.message = None
    pipeline.get_state = lambda timeout: ("ok", "PAUSED", "VOID_PENDING")
    session.poll(0.1)
    assert recorder.stall_state is None
    clock.now += 3
    session.poll(0.1)
    assert recorder.stall_state == "PAUSED"


def test_session_reads_the_pipeline_state_only_once_per_run(deepstream_on_path):
    clock = FakeClock()
    recorder = stalling_recorder(clock)
    session, pipeline = deepstream_session("file_loop", recorder)
    session.bus.message = None
    states = iter(["PAUSED", "PLAYING"])
    pipeline.get_state = lambda timeout: ("ok", next(states), "VOID_PENDING")
    clock.now += 3
    session.poll(0.1)
    clock.now += 3
    session.poll(0.1)
    assert recorder.stall_state == "PAUSED"
