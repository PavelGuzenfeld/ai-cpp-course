#!/usr/bin/env python3
"""Arm log blocks: see README "Arm interface". Repeats spread beyond UNSTABLE_SPREAD of their median
are unstable. Bytes per frame is bytes_copied over frames_in (source frames); fps sums every pipeline's frame records."""

import math
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field

UNSTABLE_SPREAD = 0.10
TRUNCATION_TEXT = {"eos": "ended at end of stream", "stall": "stream stalled"}
HEADER = re.compile(r"^@@ arm=(\S+) mode=(capacity|realtime) repeat=(\d+) measured_s=([0-9.]+)$")
FRAME = re.compile(r"^frame pipeline=(\S+) latency_ms=([0-9.]+)$")
FRAMES_IN = re.compile(r"^frames_in count=(\d+)$")
BYTES_COPIED = re.compile(r"^bytes_copied total=(\d+)$")
TRUNCATED = re.compile(r"^window_truncated streamed_s=([0-9.]+) reason=(eos|stall)$")
DROPS = re.compile(r"^drops pipeline=(\S+) count=(\d+)$")
CPU_CORES = re.compile(r"^cpu_cores=([0-9.]+)$")
PLACEMENT = re.compile(r"^placement P1=(\S+) P2=(\S+) P3=(\S+)(?: p3_window=\d+)?$")
DEFAULT_PLACEMENT = ("gpu", "dla", "gpu")
NOT_RUN = re.compile(r"^NOT_RUN reason=(.+)$")
COLUMNS = ["Arm", "Pipeline", "fps", "p50 ms", "p99 ms", "Drops", "CPU cores", "Bytes/frame", "Repeats", "Status"]


class LogError(ValueError):
    pass


@dataclass
class Repeat:
    arm: str
    mode: str
    measured_s: float
    latencies: dict = field(default_factory=lambda: defaultdict(list))
    drops: dict = field(default_factory=dict)
    frames_in: int | None = None
    bytes_copied: int | None = None
    cpu_cores: float | None = None
    streamed_s: float | None = None
    truncation_reason: str | None = None
    not_run: str | None = None

    def window_s(self):
        return self.measured_s if self.streamed_s is None else self.streamed_s

    def label(self):
        return f"arm={self.arm} mode={self.mode}"

    def require_complete(self):
        if self.not_run is not None:
            return
        missing = [
            name
            for name, value in (
                ("frames_in", self.frames_in),
                ("bytes_copied", self.bytes_copied),
                ("cpu_cores", self.cpu_cores),
                ("frame", self.latencies or None),
                ("drops", self.drops or None),
            )
            if value is None
        ]
        if missing:
            raise LogError(f"{self.label()}: no {', '.join(missing)} line")
        if self.mode == "capacity" and any(self.drops.values()):
            raise LogError(f"{self.label()}: capacity run dropped frames")


def parse_line(current, line):
    if match := FRAME.match(line):
        current.latencies[match.group(1)].append(float(match.group(2)))
    elif match := FRAMES_IN.match(line):
        current.frames_in = int(match.group(1))
    elif match := BYTES_COPIED.match(line):
        current.bytes_copied = int(match.group(1))
    elif match := DROPS.match(line):
        current.drops[match.group(1)] = int(match.group(2))
    elif match := CPU_CORES.match(line):
        current.cpu_cores = float(match.group(1))
    elif match := TRUNCATED.match(line):
        current.streamed_s = float(match.group(1))
        current.truncation_reason = match.group(2)
    elif match := NOT_RUN.match(line):
        current.not_run = match.group(1)
    elif (match := PLACEMENT.match(line)) and match.groups() != DEFAULT_PLACEMENT:
        current.arm += " (P1={} P2={} P3={})".format(*match.groups())


def read_repeats(paths):
    repeats = []
    for path in paths:
        with open(path) as handle:
            for line in handle.read().splitlines():
                if header := HEADER.match(line):
                    repeats.append(Repeat(header.group(1), header.group(2), float(header.group(4))))
                elif repeats:
                    parse_line(repeats[-1], line)
    for repeat in repeats:
        repeat.require_complete()
    return repeats


def nearest_rank(values, percent):
    ordered = sorted(values)
    return ordered[math.ceil(percent / 100 * len(ordered)) - 1]


def summarize(values, decimals):
    median = statistics.median(values)
    low, high = min(values), max(values)
    cell = f"{median:.{decimals}f} ({low:.{decimals}f}-{high:.{decimals}f})"
    return cell, (high - low) > UNSTABLE_SPREAD * median


def ended_label(runs):
    labels = []
    for reason, text in TRUNCATION_TEXT.items():
        ended = [r.streamed_s for r in runs if r.truncation_reason == reason]
        if ended:
            label = f"{text} after {statistics.median(ended):.0f} s"
            labels.append(label if len(ended) == len(runs) else f"{label} ({len(ended)} of {len(runs)} repeats)")
    return "; ".join(labels) or None


def row(arm, pipeline, runs, metrics):
    cells, unstable = [], []
    for metric in metrics:
        if metric is None:
            cells.append("-")
            continue
        name, values, decimals = metric
        cell, is_unstable = summarize(values, decimals)
        cells.append(cell)
        if is_unstable:
            unstable.append(name)
    status = f"unstable ({', '.join(unstable)} spread over {UNSTABLE_SPREAD:.0%})" if unstable else "stable"
    return [arm, pipeline, *cells, str(len(runs)), ended_label(runs) or status]


def aggregate_row(arm, runs):
    fps = [sum(len(v) for v in r.latencies.values()) / r.window_s() for r in runs]
    cpu = [r.cpu_cores for r in runs]
    bytes_per_frame = [r.bytes_copied / r.frames_in for r in runs]
    return row(arm, "all", runs, [("fps", fps, 1), None, None, None, ("cpu", cpu, 2), ("bytes", bytes_per_frame, 0)])


def pipeline_row(arm, mode, pipeline, runs):
    p50 = [nearest_rank(r.latencies[pipeline], 50) for r in runs]
    p99 = [nearest_rank(r.latencies[pipeline], 99) for r in runs]
    drops = ("drops", [r.drops[pipeline] for r in runs], 0) if mode == "realtime" else None
    return row(arm, pipeline, runs, [None, ("p50", p50, 1), ("p99", p99, 1), drops, None, None])


def not_run_row(arm, runs):
    return [arm, "all", "not run", "-", "-", "-", "-", "-", "0", runs[0].not_run]


def table(mode, groups):
    lines = [f"### {mode}", "", "| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for arm, runs in groups.items():
        completed = [r for r in runs if not r.not_run]
        failed = [r for r in runs if r.not_run]
        if not completed:
            rows = [not_run_row(arm, failed)]
        else:
            pipelines = sorted({p for r in completed for p in r.latencies})
            rows = [aggregate_row(arm, completed)] + [pipeline_row(arm, mode, p, completed) for p in pipelines]
        if completed and failed:
            reasons = "; ".join(sorted({r.not_run for r in failed}))
            rows[0][-1] += f"; {len(failed)} of {len(runs)} not run: {reasons}"
        lines += ["| " + " | ".join(cells) + " |" for cells in rows]
    return "\n".join(lines)


def render(repeats):
    by_mode = defaultdict(lambda: defaultdict(list))
    for repeat in repeats:
        by_mode[repeat.mode][repeat.arm].append(repeat)
    return "\n\n".join(table(mode, groups) for mode, groups in by_mode.items())


def main(argv):
    if not argv:
        print("usage: arm_table.py LOG...", file=sys.stderr)
        return 2
    try:
        print(render(read_repeats(argv)))
    except LogError as error:
        print(f"arm_table: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
