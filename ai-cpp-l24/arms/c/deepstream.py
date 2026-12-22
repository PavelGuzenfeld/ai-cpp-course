"""Arm C's GStreamer session: the launch description with pad probes, queue overrun signals and the P3 appsink."""

import ctypes
import os
import threading
from pathlib import Path

import pipelines as stock


def build_p3_grey():
    """Arm A's P3 Lucas-Kanade on a grey frame: nvvideoconvert has already done the colour conversion."""
    import cv2
    import numpy as np

    columns, rows = np.meshgrid(np.linspace(0, 1919, stock.LK_GRID_COLUMNS), np.linspace(0, 1079, stock.LK_GRID_ROWS))
    points = np.stack([columns.ravel(), rows.ravel()], axis=1).astype(np.float32).reshape(-1, 1, 2)
    previous = []

    def run(grey):
        if previous:
            cv2.calcOpticalFlowPyrLK(previous[0], grey, points, None, winSize=stock.LK_WINDOW, maxLevel=stock.LK_MAX_LEVEL)
        previous[:] = [grey]

    return run


class Session:
    def __init__(self, description, recorder, parser_lib, loop_method):
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
        self.Gst, self.recorder, self.loop_method, self.p3 = Gst, recorder, loop_method, build_p3_grey()
        self.parser = ctypes.CDLL(parser_lib)
        self.parser.yolov8_parser_bytes_read.restype = ctypes.c_uint64
        self.pipeline = Gst.parse_launch(description)
        self.bus = self.pipeline.get_bus()
        self.seek_error = self.restart_thread = None
        self.probe("front", "sink", lambda pts: recorder.ready(pts))
        for name in ("P1", "P2"):
            self.probe(f"sink_{name}", "sink", lambda pts, name=name: recorder.done(name, pts))
        for name in recorder.latencies_ms:
            self.pipeline.get_by_name(f"queue_{name}").connect("overrun", lambda queue, name=name: recorder.overrun(name))
        if loop_method == "probe":
            source_sink = self.pipeline.get_by_name("source").get_static_pad("sink")
            source_sink.add_probe(Gst.PadProbeType.EVENT_DOWNSTREAM, self.on_source_event)
        self.pipeline.get_by_name("sink_P3").connect("new-sample", self.on_p3_sample)
        if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("pipeline refused to start")

    def probe(self, element, pad, record):
        Gst = self.Gst

        def on_buffer(pad, info):
            record(info.get_buffer().pts)
            return Gst.PadProbeReturn.OK

        self.pipeline.get_by_name(element).get_static_pad(pad).add_probe(Gst.PadProbeType.BUFFER, on_buffer)

    def on_p3_sample(self, sink):
        import numpy as np

        Gst = self.Gst
        sample = sink.emit("pull-sample")
        buffer = sample.get_buffer()
        shape = sample.get_caps().get_structure(0)
        height, width = shape.get_value("height"), shape.get_value("width")
        ok, mapped = buffer.map(Gst.MapFlags.READ)
        if not ok:
            return Gst.FlowReturn.ERROR
        try:
            stride = mapped.size // height
            grey = np.frombuffer(mapped.data, np.uint8, count=stride * height).reshape(height, stride)[:, :width].copy()
            self.recorder.copied(mapped.size)
        finally:
            buffer.unmap(mapped)
        self.p3(grey)
        self.recorder.done("P3", buffer.pts)
        return Gst.FlowReturn.OK

    def poll(self, timeout_s):
        Gst = self.Gst
        types = Gst.MessageType
        message = self.bus.timed_pop_filtered(int(timeout_s * Gst.SECOND), types.ERROR | types.EOS | types.WARNING | types.STATE_CHANGED)
        if self.seek_error:
            return self.seek_error
        if self.recorder.first_stall_seen():
            _, state, _ = self.pipeline.get_state(0)
            self.recorder.stall_state = Gst.Element.state_get_name(state)
        if message is None:
            return None
        source = message.src.get_name()
        if message.type == types.EOS:
            self.recorder.bus_event("EOS", source, "")
            self.recorder.end_of_stream()
            if self.loop_method == "seek":
                return self.restart()
            if self.recorder.mode == "capacity" and self.recorder.recording:
                return None
            return "end of stream: the clip did not loop"
        if message.type == types.STATE_CHANGED:
            old, new, _ = message.parse_state_changed()
            if new != Gst.State.PLAYING:
                self.recorder.bus_event("STATE_CHANGED", source, f"{Gst.Element.state_get_name(old)}->{Gst.Element.state_get_name(new)}")
            return None
        if message.type == types.WARNING:
            warning, _ = message.parse_warning()
            self.recorder.bus_event("WARNING", source, warning.message)
            return None
        error, debug = message.parse_error()
        self.recorder.bus_event("ERROR", source, error.message)
        return f"{source}: {error.message} ({debug})"

    def on_source_event(self, pad, info):
        Gst = self.Gst
        if info.get_event().type != Gst.EventType.EOS:
            return Gst.PadProbeReturn.OK
        self.recorder.end_of_stream()
        self.restart_thread = threading.Thread(target=self.restart_off_the_streaming_thread, daemon=True)
        self.restart_thread.start()
        return Gst.PadProbeReturn.DROP

    def restart_off_the_streaming_thread(self):
        self.seek_error = self.restart()

    def restart(self):
        Gst = self.Gst
        self.recorder.loop_started()
        if not self.pipeline.seek_simple(Gst.Format.TIME, Gst.SeekFlags.FLUSH, 0):
            return "flushing seek to the start was refused"
        return None

    def parser_bytes(self):
        return self.parser.yolov8_parser_bytes_read()

    def stop(self):
        self.pipeline.set_state(self.Gst.State.NULL)


def open_session(description, recorder, loop_method):
    return Session(description, recorder, str(Path(os.environ["YOLOV8_PARSER_LIB"]).resolve()), loop_method)
