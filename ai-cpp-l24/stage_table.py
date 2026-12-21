#!/usr/bin/env python3
"""Log blocks: `@@ stage=S engine=E repeat=N [window=W]`, then a trtexec summary, `STAGE_MS median=` or
`NOT_RUN reason=`. Repeats spread beyond UNSTABLE_SPREAD of their median are unstable."""

import re
import statistics
import sys
from collections import defaultdict

UNSTABLE_SPREAD = 0.10
DIFFERENT_ALGORITHM = {"p3_flow_dense": "dense flow, different algorithm from p3_flow"}
PIPELINE_VARIANT = {
    "p3_pyramid": "two pyramid builds, no LK",
    "p3_lk": "LK submit only, pyramids built beforehand",
    "p3_submit_floor": "empty submit plus sync",
    "p3_flow_y8": "full P3 pipeline on Y8 images",
    "p3_flow_y8_er": "full P3 pipeline on Y8_ER images",
    "p3_flow_u16": "full P3 pipeline on U16 images",
}
LABELS = DIFFERENT_ALGORITHM | PIPELINE_VARIANT
HEADER = re.compile(r"^@@ stage=(\S+) engine=(\S+) repeat=\d+(?: window=(\d+))?$")
TRTEXEC_MEDIAN = re.compile(r"GPU Compute Time:.*\bmedian = ([0-9.]+) ms")
PROBE_MEDIAN = re.compile(r"^STAGE_MS median=([0-9.]+)$")
NOT_RUN = re.compile(r"^NOT_RUN reason=(.+)$")


class LogError(ValueError):
    pass


def parse_block(stage, engine, lines):
    for line in lines:
        if match := NOT_RUN.match(line):
            return None, match.group(1)
        if match := TRTEXEC_MEDIAN.search(line) or PROBE_MEDIAN.match(line):
            return float(match.group(1)), None
    raise LogError(f"stage={stage} engine={engine}: no median and no NOT_RUN line")


def split_blocks(text):
    current, body = None, []
    for line in text.splitlines():
        if header := HEADER.match(line):
            if current:
                yield current, body
            current, body = header.groups(), []
        elif current:
            body.append(line)
    if current:
        yield current, body


def read_runs(paths):
    medians = defaultdict(list)
    reasons = {}
    for path in paths:
        with open(path) as handle:
            for key, body in split_blocks(handle.read()):
                median, reason = parse_block(key[0], key[1], body)
                if reason is not None:
                    reasons[key] = reason
                else:
                    medians[key].append(median)
                medians.setdefault(key, [])
    return medians, reasons


def algorithm_note(stage):
    return f" [{LABELS[stage]}]" if stage in LABELS else ""


def row(stage, engine, window, values, reason):
    note = algorithm_note(stage)
    cells = f"| {stage} | {engine} | {window or '-'} |"
    if reason is not None:
        return f"{cells} not run | - | 0 | {reason}{note} |"
    median = statistics.median(values)
    spread = (max(values) - min(values)) / median
    status = "stable" if spread <= UNSTABLE_SPREAD else "unstable"
    return (
        f"{cells} {median:.3f} | {min(values):.3f}-{max(values):.3f} "
        f"| {len(values)} | {status} (spread {spread:.0%} of median){note} |"
    )


def fastest_by_stage(medians):
    best = {}
    for (stage, engine, window), values in medians.items():
        group = (stage, window)
        if values and (group not in best or statistics.median(values) < best[group][1]):
            best[group] = (engine, statistics.median(values))
    return {group: engine for group, (engine, _) in best.items()}


def render(medians, reasons):
    lines = [
        "| Stage | Engine | Window | Median ms | Range ms | Repeats | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, values in medians.items():
        lines.append(row(*key, values, reasons.get(key)))
    lines.append("")
    lines += [
        f"fastest alone: {s}{f' window {w}' if w else ''} -> {e}{algorithm_note(s)}"
        for (s, w), e in fastest_by_stage(medians).items()
    ]
    return "\n".join(lines)


def main(argv):
    if not argv:
        print("usage: stage_table.py LOG...", file=sys.stderr)
        return 2
    try:
        print(render(*read_runs(argv)))
    except LogError as error:
        print(f"stage_table: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
