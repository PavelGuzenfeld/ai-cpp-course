#!/usr/bin/env python3
"""Folds several stream_contention_probe runs into one table: a range per cell over the runs.
The p99 ratio is taken against each run's own 'B alone' row."""

import re
import sys

ALONE = "B alone (no neighbour)"
DEVICE = re.compile(r"^device: .+$")
CASE = re.compile(r"^(\S.*?\S)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)(?:\s+p99 x.*)?$")
LABELS = (
    ALONE,
    "A in own stream, cudaStreamSynchronize",
    "A in own stream, cudaDeviceSynchronize",
    "A in the legacy default stream",
)


class ProbeOutputError(ValueError):
    pass


def parse_run(text):
    device = next((line for line in text.splitlines() if DEVICE.match(line)), None)
    cases = {}
    for line in text.splitlines():
        match = CASE.match(line)
        if match and match.group(1) in LABELS:
            cases[match.group(1)] = (float(match.group(2)), float(match.group(3)))
    if set(cases) != set(LABELS):
        raise ProbeOutputError("no case lines for all four neighbour cases in probe output")
    return device, cases


def span(values, unit=""):
    low, high = min(values, key=float), max(values, key=float)
    return f"{low}{unit}" if low == high else f"{low}{unit}-{high}{unit}"


def render(runs):
    lines = [
        "| A's behaviour | B p50 (ms) | B p99 (ms) | B p99 vs alone |",
        "|---|---|---|---|",
    ]
    for label in LABELS:
        p50s = [f"{cases[label][0]:.4f}" for _, cases in runs]
        p99s = [f"{cases[label][1]:.4f}" for _, cases in runs]
        ratios = [f"{cases[label][1] / cases[ALONE][1]:.1f}" for _, cases in runs]
        ratio_cell = "-" if label == ALONE else span(ratios, "x")
        lines.append(f"| {label} | {span(p50s)} | {span(p99s)} | {ratio_cell} |")
    return "\n".join(lines)


def main(paths):
    if not paths:
        print("usage: stream_contention_table.py RUN...", file=sys.stderr)
        return 2
    try:
        runs = []
        for path in paths:
            with open(path) as handle:
                runs.append(parse_run(handle.read()))
    except ProbeOutputError as error:
        print(f"stream_contention_table: {error}", file=sys.stderr)
        return 1
    print(runs[0][0])
    print(f"runs: {len(runs)}")
    print()
    print(render(runs))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
