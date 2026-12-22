#!/usr/bin/env python3
"""Late wakeups of the lab's timed thread, who held its cpu, and where it landed, from a sched_trace.sh trace."""

import argparse
import collections
import dataclasses
import itertools
import re

from cpu_topology import core_label, core_types, l2_groups

TIMED_COMM = "l22-timed"
UNPINNED_COMM = "l22-unpinned"
TRACED_COMMS = (TIMED_COMM, UNPINNED_COMM)
LATE_US = 500
EVENT = re.compile(r"\[(\d+)\]\s+(?:\S+\s+)?(\d+)\.(\d{6}): (sched_\w+): (.*)$")
WAKEUP = re.compile(r"comm=(.*) pid=(\d+) prio=(-?\d+).* target_cpu=(\d+)")
SWITCH = re.compile(r"prev_comm=(.*) prev_pid=(\d+) prev_prio=-?\d+ prev_state=\S+ ==> next_comm=(.*) next_pid=(\d+)")
MIGRATE = re.compile(r"comm=(.*) pid=(\d+) prio=(-?\d+) orig_cpu=(\d+) dest_cpu=(\d+)")


@dataclasses.dataclass
class Wakeup:
    pid: int
    cpu: int
    wait_us: int
    holders: list


@dataclasses.dataclass
class Thread:
    comm: str
    prio: int
    landed_on: list = dataclasses.field(default_factory=list)
    migrated: list = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Start:
    creator_cpu: int
    cpu: int
    idle_cpus: frozenset


def events(lines):
    for line in lines:
        match = EVENT.search(line)
        if match:
            cpu, seconds, micros, name, body = match.groups()
            yield int(cpu), int(seconds) * 1_000_000 + int(micros), name, body


def holders_since(switches, since_us):
    recent = itertools.takewhile(lambda switch: switch[0] >= since_us, reversed(switches))
    return list(dict.fromkeys(task for _, task in reversed(list(recent))))


def timed_wakeups(lines):
    woken_at = {}
    switches = collections.defaultdict(list)
    threads = {}
    wakeups = []
    idle = set()
    starts = {}
    for cpu, at_us, name, body in events(lines):
        if name == "sched_wakeup" and (m := WAKEUP.search(body)) and m[1] in TRACED_COMMS:
            woken_at[int(m[2])] = at_us
            threads.setdefault(int(m[2]), Thread(m[1], int(m[3]))).landed_on.append(int(m[4]))
        elif name == "sched_wakeup_new" and (m := WAKEUP.search(body)):
            starts[int(m[2])] = Start(cpu, int(m[4]), frozenset(idle))
        elif name == "sched_migrate_task" and (m := MIGRATE.search(body)) and m[1] in TRACED_COMMS:
            threads.setdefault(int(m[2]), Thread(m[1], int(m[3]))).migrated.append((int(m[4]), int(m[5])))
        elif name == "sched_switch" and (m := SWITCH.search(body)):
            switches[cpu].append((at_us, f"{m[1]}:{m[2]}"))
            (idle.add if m[4] == "0" else idle.discard)(cpu)
            if int(m[4]) in woken_at:
                since_us = woken_at.pop(int(m[4]))
                wakeups.append(Wakeup(int(m[4]), cpu, at_us - since_us, holders_since(switches[cpu], since_us)))
    return wakeups, threads, starts


def start_row(pid, comm, start, types, groups):
    idle_in = {group: len(start.idle_cpus.intersection(group)) for group in groups}
    own = next((str(n) for group, n in idle_in.items() if start.cpu in group), "n/a")
    most = [str(max((n for group, n in idle_in.items() if core_label(group[0], types) == kind), default="n/a"))
            for kind in ("P-core", "E-core")]
    return [str(pid), comm, str(start.creator_cpu), str(start.cpu), core_label(start.cpu, types), own, *most]


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(row) + " |" for row in rows]


def tally(names):
    return ", ".join(f"{name} {n}" for name, n in sorted(collections.Counter(names).items())) or "none"


def report(lines, types, groups, late_us=LATE_US):
    wakeups, threads, starts = timed_wakeups(lines)
    late = [w for w in wakeups if w.wait_us >= late_us]
    held = collections.Counter(task for w in late for task in w.holders)
    waits = [w.wait_us for w in late]
    out = [f"late wakeups of {' and '.join(TRACED_COMMS)}, run-queue wait at least {late_us} µs:"]
    out += table(["pid", "cpu", "core type", "run-queue wait µs", "held the cpu during the wait"],
                 [[str(w.pid), str(w.cpu), core_label(w.cpu, types), str(w.wait_us), ", ".join(w.holders)] for w in late])
    out += ["", "tasks that held the cpu during late wakeups:"]
    out += table(["task", "late wakeups"], [[task, str(n)] for task, n in held.most_common()])
    out += ["", f"{len(late)} of {len(wakeups)} wakeups late; their run-queue wait {sum(waits)} µs total, "
                f"{max(waits, default=0)} µs max"]
    out += ["", "wakeups and migrations of each traced thread:"]
    out += table(["pid", "thread", "prio", "wakeups", "landed on, by target_cpu", "migrations, orig_cpu to dest_cpu"],
                 [[str(pid), t.comm, str(t.prio), str(len(t.landed_on)), tally(core_label(c, types) for c in t.landed_on),
                   tally(f"{core_label(a, types)} to {core_label(b, types)}" for a, b in t.migrated)]
                  for pid, t in threads.items()])
    out += ["", "where each traced thread started, and the idle cpus at that moment, counted per group of cpus sharing an L2:"]
    out += table(["pid", "thread", "creator cpu", "first cpu", "core type", "idle in its group",
                  "most idle in a P-core group", "most idle in an E-core group"],
                 [start_row(pid, threads[pid].comm, start, types, groups)
                  for pid, start in starts.items() if pid in threads])
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=argparse.FileType())
    parser.add_argument("--late-us", type=int, default=LATE_US,
                        help="run-queue wait that makes a wakeup late; default half of wakeup's 1000 µs period")
    args = parser.parse_args()
    print(report(args.trace, core_types(), l2_groups(), args.late_us), end="")


if __name__ == "__main__":
    main()
