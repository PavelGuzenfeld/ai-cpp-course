#!/usr/bin/env python3
"""Counts the DlaLayer and GpuLayer entries trtexec logs when it builds the ResNet50 DLA engine.
A DLA entry is a fused subgraph, so the counts are placement entries, not ResNet50 layers."""

import re
import sys

ENTRY = re.compile(r"\[(Dla|Gpu)Layer\]")


def count_entries(text):
    counts = {"Dla": 0, "Gpu": 0}
    for match in ENTRY.finditer(text):
        counts[match.group(1)] += 1
    return counts


def main(argv):
    if len(argv) != 1:
        print("usage: dla_placement.py BUILD_LOG", file=sys.stderr)
        return 2
    try:
        with open(argv[0]) as handle:
            counts = count_entries(handle.read())
    except OSError as error:
        print(f"dla_placement: {error}", file=sys.stderr)
        return 1
    if not any(counts.values()):
        print(f"dla_placement: no layer placement lines in {argv[0]}", file=sys.stderr)
        return 1
    print(f"ResNet50 DLA engine placement: DLA {counts['Dla']}, GPU {counts['Gpu']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
