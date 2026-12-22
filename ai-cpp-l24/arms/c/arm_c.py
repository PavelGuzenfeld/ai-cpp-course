"""Arm C: DeepStream 7.1, one decode, a tee into two nvinfer branches and a CPU P3 on an appsink. See the lesson README."""

import collections
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "a"))

import pipelines as stock

PIPELINES = ("P1", "P2", "P3")
MODES = ("capacity", "realtime")
QUEUE = "max-size-buffers=2 max-size-bytes=0 max-size-time=0"
POLL_S = 0.1
RESNET_SCORES_BYTES = 1000 * 4
FIRST_FRAME_TIMEOUT_S = 300
CONFIG_FILES = {"p1": "p1_yolov8.txt", "p2": "p2_resnet50.txt"}
P3_CONVERSIONS = {"copy_vic": " copy-hw=2", "compute_gpu": " compute-hw=1", "stock": ""}
LOOP_METHODS = {"file_loop": "true", "seek": "false", "probe": "false"}
MAX_BUS_LINES = 20
STALL_S = 3.0
RESUME_HORIZONS_S = (1, 5)


@dataclass(frozen=True)
class Backend:
    open_session: Callable
    clock: Callable = time.monotonic


def nvinfer_configs(yolo_engine, resnet_engine, parser_lib):
    return {
        "p1": (HERE / CONFIG_FILES["p1"]).read_text().format(engine=yolo_engine, parser_lib=parser_lib),
        "p2": (HERE / CONFIG_FILES["p2"]).read_text().format(engine=resnet_engine),
    }


def config_paths(out_dir):
    return {name: str(Path(out_dir) / file) for name, file in CONFIG_FILES.items()}


def launch_description(mode, clip, configs, p3_convert="copy_vic", loop_method="file_loop"):
    queue = f"leaky=downstream {QUEUE}" if mode == "realtime" else QUEUE
    return (HERE / "pipeline.launch").read_text().format(
        uri=Path(clip).resolve().as_uri(),
        file_loop=LOOP_METHODS[loop_method],
        pace="true" if mode == "realtime" else "false",
        queue=queue,
        p1=configs["p1"],
        p2=configs["p2"],
        p3_convert=P3_CONVERSIONS[p3_convert],
    )


class Recorder:
    """Called from GStreamer streaming threads. Records only between `open` and `close`."""

    def __init__(self, mode, clock, stall_s=STALL_S):
        self.mode, self.clock, self.stall_s = mode, clock, stall_s
        self.lock = threading.Lock()
        self.ready_at = {}
        self.finished = set()
        self.recording = False
        self.frames_in = self.host_copy_bytes = 0
        self.latencies_ms = {name: [] for name in PIPELINES}
        self.loop_pending_at = None
        self.loop_restart_ms = []
        self.loop_seeks = 0
        self.eos_pending_at = self.last_frame_at = self.streamed_s = None
        self.bus_lines = []
        self.truncation_reason = self.stall_state = None
        self.stall_seen = False
        self.frame_times, self.seek_times = [], []
        self.window_started_at = self.window_s = 0
        self.frames_per_second = collections.Counter()
        self.drops = dict.fromkeys(PIPELINES, 0)

    def ready(self, pts):
        now = self.clock()
        with self.lock:
            self.ready_at[pts] = now
            if self.recording:
                self.frames_in += 1
                self.frames_per_second[int(now - self.window_started_at)] += 1
                self.last_frame_at = now
                self.frame_times.append(now)
                if self.loop_pending_at is not None:
                    self.loop_restart_ms.append((now - self.loop_pending_at) * 1000)
            self.loop_pending_at = self.eos_pending_at = None

    def done(self, pipeline, pts):
        now = self.clock()
        with self.lock:
            self.finished.add(pipeline)
            if self.recording and pipeline == "P2":
                self.host_copy_bytes += RESNET_SCORES_BYTES
            if self.recording and pts in self.ready_at:
                self.latencies_ms[pipeline].append((now - self.ready_at[pts]) * 1000)

    def copied(self, size):
        with self.lock:
            if self.recording:
                self.host_copy_bytes += size

    def loop_started(self):
        now = self.clock()
        with self.lock:
            self.loop_pending_at = now
            self.loop_seeks += 1
            if self.recording:
                self.seek_times.append(now)

    def end_of_stream(self):
        now = self.clock()
        with self.lock:
            if self.recording:
                self.eos_pending_at = now

    def first_stall_seen(self):
        now = self.clock()
        with self.lock:
            if self.mode != "capacity" or not self.recording or self.stall_seen:
                return False
            self.stall_seen = now - self.last_delivery_at() >= self.stall_s
            return self.stall_seen

    def last_delivery_at(self):
        return self.window_started_at if self.last_frame_at is None else self.last_frame_at

    def bus_event(self, event, source, text):
        now = self.clock()
        with self.lock:
            if self.recording and len(self.bus_lines) < MAX_BUS_LINES:
                self.bus_lines.append((now - self.window_started_at, event, source, text))

    def overrun(self, pipeline):
        with self.lock:
            if self.recording and self.mode == "realtime":
                self.drops[pipeline] += 1

    def every_pipeline_finished_a_frame(self):
        with self.lock:
            return self.finished == set(PIPELINES)

    def truncation_at(self, window_end):
        if self.eos_pending_at is not None:
            return "eos"
        if window_end - self.last_delivery_at() >= self.stall_s:
            return "stall"
        return None

    def set_recording(self, recording):
        now = self.clock()
        with self.lock:
            if recording:
                self.window_started_at = now
            else:
                self.window_s = now - self.window_started_at
                if self.mode == "capacity":
                    self.truncation_reason = self.truncation_at(now)
                    if self.truncation_reason:
                        self.streamed_s = self.last_delivery_at() - self.window_started_at
            self.recording = recording


def pump(session, clock, seconds, until=lambda: False):
    deadline = clock() + seconds
    while not until():
        remaining = deadline - clock()
        if remaining <= 0:
            return False
        error = session.poll(min(POLL_S, remaining))
        if error:
            raise RuntimeError(error)
    return True


def frames_after(recorder, seek_at, horizon_s):
    if seek_at + horizon_s > recorder.window_started_at + recorder.window_s:
        return "n/a"
    return sum(seek_at < t <= seek_at + horizon_s for t in recorder.frame_times)


def report(recorder, parser_bytes, loop_method, out):
    print(f"loop_method name={loop_method}", file=out)
    print(f"loop_seeks count={recorder.loop_seeks}", file=out)
    for name in PIPELINES:
        for latency in recorder.latencies_ms[name]:
            print(f"frame pipeline={name} latency_ms={latency:.3f}", file=out)
    for second in range(math.ceil(recorder.window_s)):
        print(f"timeline second={second} frames={recorder.frames_per_second[second]}", file=out)
    if recorder.streamed_s is not None:
        print(f"window_truncated streamed_s={recorder.streamed_s:.3f} reason={recorder.truncation_reason}", file=out)
    if recorder.stall_state:
        print(f"stall_state state={recorder.stall_state}", file=out)
    for t_s, event, source, text in recorder.bus_lines:
        print(f"bus t_s={t_s:.3f} event={event} src={source}" + (f" text={' '.join(text.split())}" if text else ""), file=out)
    for restart_ms in recorder.loop_restart_ms:
        print(f"loop restart_ms={restart_ms:.3f}", file=out)
    for seek_at in recorder.seek_times:
        counts = [frames_after(recorder, seek_at, horizon) for horizon in RESUME_HORIZONS_S]
        print(f"loop_resume seek_t_s={seek_at - recorder.window_started_at:.3f} frames_after_1s={counts[0]} frames_after_5s={counts[1]}", file=out)
    print(f"frames_in count={recorder.frames_in}", file=out)
    print(f"bytes_copied total={recorder.host_copy_bytes + parser_bytes}", file=out)
    for name in PIPELINES:
        print(f"drops pipeline={name} count={recorder.drops[name]}", file=out)


def measure(session, recorder, clock, warmup_s, measure_s, out_dir):
    if not pump(session, clock, FIRST_FRAME_TIMEOUT_S, recorder.every_pipeline_finished_a_frame):
        raise RuntimeError(f"no frame left every pipeline within {FIRST_FRAME_TIMEOUT_S}s")
    pump(session, clock, warmup_s)
    parser_before = session.parser_bytes()
    recorder.set_recording(True)
    Path(out_dir, "window_start").touch()
    pump(session, clock, measure_s)
    recorder.set_recording(False)
    Path(out_dir, "window_end").touch()
    return session.parser_bytes() - parser_before


def stall_threshold():
    raw = os.environ.get("STREAM_STALL_S", str(STALL_S))
    try:
        value = float(raw)
    except ValueError:
        value = 0
    if not (math.isfinite(value) and value > 0):
        print(f"STREAM_STALL_S must be a positive number of seconds, got {raw}", file=sys.stderr)
        sys.exit(2)
    return value


def main(argv, backend, out=sys.stdout):
    mode, clip, warmup_s, measure_s, out_dir = argv
    p3_convert = os.environ.get("P3_CONVERT", "copy_vic")
    loop_method = os.environ.get("LOOP_METHOD", "file_loop")
    stall_s = stall_threshold()
    if loop_method not in LOOP_METHODS:
        sys.exit(f"LOOP_METHOD must be one of {', '.join(LOOP_METHODS)}, got {loop_method}")
    if p3_convert not in P3_CONVERSIONS:
        sys.exit(f"P3_CONVERT must be one of {', '.join(P3_CONVERSIONS)}, got {p3_convert}")
    if mode not in MODES:
        sys.exit(f"mode must be capacity or realtime, got {mode}")
    paths = config_paths(out_dir)
    yolo_engine, resnet_engine, parser_lib = (Path(os.environ[name]).resolve() for name in ("YOLO_ENGINE", "RESNET_ENGINE", "YOLOV8_PARSER_LIB"))
    configs = nvinfer_configs(yolo_engine, resnet_engine, parser_lib)
    for name, text in configs.items():
        Path(paths[name]).write_text(text)
    recorder = Recorder(mode, backend.clock, stall_s)
    session = backend.open_session(launch_description(mode, clip, paths, p3_convert, loop_method), recorder, loop_method)
    try:
        parser_bytes = measure(session, recorder, backend.clock, float(warmup_s), float(measure_s), out_dir)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        session.stop()
    report(recorder, parser_bytes, loop_method, out)
    out.flush()
    return 0


if __name__ == "__main__":
    import deepstream

    sys.exit(main(sys.argv[1:], Backend(deepstream.open_session)))
