"""Arm A: stock PyTorch FP32, one process per pipeline, each with its own decode. See the lesson README."""

import math
import multiprocessing
import queue
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

PIPELINES = ("P1", "P2", "P3")
MODES = ("capacity", "realtime")
FPS = 30
BARRIER_TIMEOUT_S = 600


@dataclass(frozen=True)
class Backend:
    open_capture: Callable
    build_pipeline: Callable
    clock: Callable = time.monotonic
    sleep: Callable = time.sleep


@dataclass
class Result:
    pipeline: str
    latencies_ms: list
    drops: int
    bytes_copied: int

    @property
    def frames_read(self):
        return len(self.latencies_ms) + self.drops


class CopyCounter:
    """Every host-to-device and device-to-host tensor copy the arm's own code makes goes through here."""

    def __init__(self):
        self.total = 0

    def to_device(self, tensor, device):
        self.total += tensor.numel() * tensor.element_size()
        return tensor.to(device)

    def to_host(self, tensor):
        self.total += tensor.numel() * tensor.element_size()
        return tensor.cpu()


class Sync:
    def __init__(self, context, parties, out_dir):
        self.ready = context.Barrier(parties)
        self.start = context.Barrier(parties, action=Path(out_dir, "window_start").touch)
        self.end = context.Barrier(parties, action=Path(out_dir, "window_end").touch)

    def abort(self):
        for barrier in (self.ready, self.start, self.end):
            barrier.abort()


def grab(capture):
    if capture.grab():
        return
    capture.rewind()
    if not capture.grab():
        raise RuntimeError("capture yields no frames after rewind")


def run_phase(name, pipeline, capture, counter, mode, seconds, backend):
    start = backend.clock()
    deadline = start + seconds
    latencies, drops, index = [], 0, 0
    counter.total = 0
    while backend.clock() < deadline:
        if mode == "realtime":
            due = start + index / FPS
            if due >= deadline:
                break
            now = backend.clock()
            if now < due:
                backend.sleep(due - now)
            else:
                while index < math.floor((now - start) * FPS):
                    grab(capture)
                    index += 1
                    drops += 1
        grab(capture)
        index += 1
        frame = capture.retrieve()
        if frame is None:
            raise RuntimeError("capture grabbed a frame it cannot decode")
        ready = backend.clock()
        pipeline(frame)
        latencies.append((backend.clock() - ready) * 1000)
    return Result(name, latencies, drops, counter.total)


def worker(name, backend, mode, clip, warmup_s, measure_s, sync, results):
    try:
        capture = backend.open_capture(clip)
        counter = CopyCounter()
        pipeline = backend.build_pipeline(name, counter)
        sync.ready.wait(BARRIER_TIMEOUT_S)
        run_phase(name, pipeline, capture, counter, mode, warmup_s, backend)
        sync.start.wait(BARRIER_TIMEOUT_S)
        result = run_phase(name, pipeline, capture, counter, mode, measure_s, backend)
        sync.end.wait(BARRIER_TIMEOUT_S)
        results.put(result)
    except BaseException:
        sync.abort()
        raise


def collect(results, processes):
    collected = []
    while len(collected) < len(processes):
        try:
            collected.append(results.get(timeout=1))
        except queue.Empty:
            if any(process.exitcode not in (None, 0) for process in processes):
                return None
    return collected


def report(collected, out):
    collected.sort(key=lambda result: result.pipeline)
    for result in collected:
        for latency in result.latencies_ms:
            print(f"frame pipeline={result.pipeline} latency_ms={latency:.3f}", file=out)
    print(f"frames_in count={max(result.frames_read for result in collected)}", file=out)
    print(f"bytes_copied total={sum(result.bytes_copied for result in collected)}", file=out)
    for result in collected:
        print(f"drops pipeline={result.pipeline} count={result.drops}", file=out)


def main(argv, backend, out=sys.stdout):
    mode, clip, warmup_s, measure_s, out_dir = argv
    if mode not in MODES:
        sys.exit(f"mode must be capacity or realtime, got {mode}")
    context = multiprocessing.get_context("fork")
    sync = Sync(context, len(PIPELINES), out_dir)
    results = context.Queue()
    processes = [
        context.Process(
            target=worker,
            args=(name, backend, mode, clip, float(warmup_s), float(measure_s), sync, results),
        )
        for name in PIPELINES
    ]
    for process in processes:
        process.start()
    collected = collect(results, processes)
    for process in processes:
        process.join()
    if collected is None or any(process.exitcode for process in processes):
        return 1
    report(collected, out)
    out.flush()
    return 0


if __name__ == "__main__":
    import pipelines

    sys.exit(main(sys.argv[1:], Backend(pipelines.open_capture, pipelines.build_pipeline)))
