#!/usr/bin/env python3
"""Side-by-side medians of one arm set on the normal clip and on the long clip: see README "Clip-loop comparison".
Reads DIR/ARM.log written by clip_loop_compare.sh; the difference is long minus normal."""

import statistics
import sys
from pathlib import Path

from arm_table import LogError, nearest_rank, read_repeats

HEADER = ["Arm", "Pipeline", "Metric", "Normal clip", "Long clip", "Diff"]
NOT_RUN = "not run"


def completed_repeats(directory, arm):
    path = Path(directory) / f"{arm}.log"
    if not path.is_file():
        return []
    return [repeat for repeat in read_repeats([path]) if not repeat.not_run]


def metrics(runs):
    pipelines = sorted({p for run in runs for p in run.latencies})
    fps = [sum(len(v) for v in run.latencies.values()) / run.measured_s for run in runs]
    found = [("all", "fps", fps, 1), ("all", "cpu cores", [run.cpu_cores for run in runs], 2)]
    for pipeline in pipelines:
        for percent in (50, 99):
            values = [nearest_rank(run.latencies[pipeline], percent) for run in runs]
            found.append((pipeline, f"p{percent} ms", values, 1))
    return {(pipeline, name): (statistics.median(values), decimals) for pipeline, name, values, decimals in found}


def arm_rows(arm, normal_runs, long_runs):
    if not normal_runs or not long_runs:
        cells = [f"{metrics(runs)[('all', 'fps')][0]:.1f}" if runs else NOT_RUN for runs in (normal_runs, long_runs)]
        return [[arm, "all", "fps", *cells, "-"]]
    normal, long = metrics(normal_runs), metrics(long_runs)
    rows = []
    for (pipeline, name), (before, decimals) in normal.items():
        after = long[(pipeline, name)][0]
        rows.append([arm, pipeline, name, f"{before:.{decimals}f}", f"{after:.{decimals}f}", f"{after - before:+.{decimals}f}"])
    return rows


def main(argv):
    if len(argv) < 3:
        print("usage: clip_loop_table.py NORMAL_DIR LONG_DIR ARM...", file=sys.stderr)
        return 2
    normal_dir, long_dir, *arms = argv
    lines = ["| " + " | ".join(HEADER) + " |", "|" + "---|" * len(HEADER)]
    status = 0
    for arm in arms:
        try:
            normal_runs, long_runs = completed_repeats(normal_dir, arm), completed_repeats(long_dir, arm)
        except LogError as error:
            print(f"clip_loop_table: {error}", file=sys.stderr)
            return 1
        if not normal_runs or not long_runs:
            print(f"arm {arm} failed on at least one clip", file=sys.stderr)
            status = 1
        lines += ["| " + " | ".join(cells) + " |" for cells in arm_rows(arm, normal_runs, long_runs)]
    print("\n".join(lines))
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
