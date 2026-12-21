#!/usr/bin/env python3
"""Log blocks from contention_bench.sh: `@@ corunner=C repeat=N`, then VICTIM_MS, LOAD and CORUN_STATS
lines or `NOT_RUN reason=`. Slowdown is the victim median against the `none` co-runner."""

import re
import statistics
import sys
from collections import defaultdict

from stage_table import UNSTABLE_SPREAD, LogError

VICTIMS = ("yolov8", "resnet50")
LABELS = {"none": "none", "cpu": "CPU", "cuda": "GPU", "pva": "PVA", "ofa": "OFA"}
DIFFERENT_ALGORITHM = {"ofa": " [dense flow, different algorithm from sparse LK]"}
HEADER = re.compile(r"^@@ corunner=(\S+) repeat=(\d+)$")
VICTIM = re.compile(r"^VICTIM_MS stage=(\S+) median=([0-9.]+)$")
LOAD = re.compile(r"^LOAD cpu_pct=([0-9.]+) gpu_pct=([0-9.]+|n/a)$")
STATS = re.compile(r"^CORUN_STATS frames=\d+ frame_ms=([0-9.]+) cpu_ms_per_frame=([0-9.]+)$")
NOT_RUN = re.compile(r"^NOT_RUN reason=(.+)$")


class Cell:
    def __init__(self):
        self.victim = defaultdict(list)
        self.cpu_pct, self.gpu_pct, self.frame_ms, self.cpu_ms = [], [], [], []
        self.reason = None


def split_blocks(text):
    current, body = None, []
    for line in text.splitlines():
        if header := HEADER.match(line):
            if current:
                yield current, body
            current, body = header.group(1), []
        elif current:
            body.append(line)
    if current:
        yield current, body


def absorb(cell, corunner, body):
    seen = False
    for line in body:
        if match := NOT_RUN.match(line):
            cell.reason = match.group(1)
            return
        if match := VICTIM.match(line):
            cell.victim[match.group(1)].append(float(match.group(2)))
            seen = True
        elif match := LOAD.match(line):
            cell.cpu_pct.append(float(match.group(1)))
            if match.group(2) != "n/a":
                cell.gpu_pct.append(float(match.group(2)))
        elif match := STATS.match(line):
            cell.frame_ms.append(float(match.group(1)))
            cell.cpu_ms.append(float(match.group(2)))
    if not seen:
        raise LogError(f"corunner={corunner}: no victim timing and no NOT_RUN line")


def read_runs(paths):
    cells = defaultdict(Cell)
    for path in paths:
        with open(path) as handle:
            for corunner, body in split_blocks(handle.read()):
                absorb(cells[corunner], corunner, body)
    return cells


def median_text(values, places):
    return f"{statistics.median(values):.{places}f}" if values else "n/a"


def slowdown(corunner, values, baseline):
    if corunner == "none" or baseline is None or not values:
        return "-"
    return f"{(statistics.median(values) - baseline) / baseline:+.1%}"


def corunner_columns(cell, corunner):
    if corunner == "none":
        return "-", "-"
    return median_text(cell.frame_ms, 3), median_text(cell.cpu_ms, 3)


def row(victim, corunner, cell, baseline):
    label = LABELS[corunner]
    note = DIFFERENT_ALGORITHM.get(corunner, "")
    if cell.reason is not None:
        return f"| {victim} | {label} | not run | - | - | 0 | - | - | - | - | {cell.reason}{note} |"
    values = cell.victim[victim]
    median = statistics.median(values)
    spread = (max(values) - min(values)) / median
    status = "stable" if spread <= UNSTABLE_SPREAD else "unstable"
    frame_ms, cpu_ms = corunner_columns(cell, corunner)
    return (
        f"| {victim} | {label} | {median:.3f} | {min(values):.3f}-{max(values):.3f} "
        f"| {slowdown(corunner, values, baseline)} | {len(values)} | {median_text(cell.cpu_pct, 1)} "
        f"| {median_text(cell.gpu_pct, 1)} | {frame_ms} | {cpu_ms} "
        f"| {status} (spread {spread:.0%} of median){note} |"
    )


def baseline_for(cells, victim):
    none = cells.get("none")
    if none is None or none.reason is not None or not none.victim[victim]:
        return None
    return statistics.median(none.victim[victim])


def render(cells):
    lines = [
        "| Victim | P3 co-runner | Median ms | Range ms | vs none | Repeats | CPU % | GPU % "
        "| P3 frame ms | P3 CPU ms/frame | Status |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for victim in VICTIMS:
        baseline = baseline_for(cells, victim)
        lines += [row(victim, corunner, cell, baseline) for corunner, cell in cells.items()]
    return "\n".join(lines)


def main(argv):
    if not argv:
        print("usage: contention_table.py LOG...", file=sys.stderr)
        return 2
    try:
        print(render(read_runs(argv)))
    except LogError as error:
        print(f"contention_table: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
