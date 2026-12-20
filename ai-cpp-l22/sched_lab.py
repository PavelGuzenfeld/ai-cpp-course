"""Lesson 22 lab: pin, inspect, schedule and measure. Run with no arguments for help."""

import argparse
import collections
import contextlib
import itertools
import math
import os
import pathlib
import platform
import resource
import sys
import threading

from cpu_topology import core_label, core_types, power_state, thread_siblings

try:
    import sched_native as sn
except ImportError:
    sys.exit("sched_native not built: colcon build --packages-select nanobind-l22 && source install/setup.bash")


def fail(message):
    print(message, file=sys.stderr)
    sys.exit(1)


def percentile(sorted_values, q):
    return sorted_values[max(0, math.ceil(q * len(sorted_values)) - 1)]


def p50_p99_max_us(values_ns):
    ordered = sorted(values_ns)
    return [v / 1000 for v in (percentile(ordered, 0.50), percentile(ordered, 0.99), ordered[-1])]


def format_cpus(cpus):
    return ",".join(str(c) for c in cpus)


def print_context():
    state = power_state()
    print(f"kernel {platform.release()}, python {platform.python_version()}, cpus allowed {format_cpus(sorted(os.sched_getaffinity(0)))}")
    print("power: " + ", ".join(f"{k} {v}" for k, v in state.items()))


def default_cpu(types, kind):
    allowed = sorted(os.sched_getaffinity(0))
    if types is None:
        return allowed[-1]
    candidates = [c for c in types[kind] if c in allowed]
    if not candidates:
        fail(f"no {kind}-core in this process's affinity mask")
    return candidates[len(candidates) // 2]


def cmd_topology(_args):
    types = core_types()
    if types is None:
        print("not a hybrid part: no /sys/devices/cpu_atom")
    else:
        print(f"P-cores: {format_cpus(types['P'])} ({len(types['P'])} logical cpus)")
        print(f"E-cores: {format_cpus(types['E'])} ({len(types['E'])} logical cpus)")
    print_context()


def cmd_pin(args):
    try:
        err, ran_on = sn.pinned_thread_cpu(args.cpu)
    except ValueError as e:
        fail(f"pin to cpu {args.cpu} refused: {e}")
    if err:
        fail(f"pin to cpu {args.cpu} failed: {os.strerror(err)}")
    print(f"pinned thread ran on cpu {ran_on} ({core_label(ran_on, core_types())})")


def cmd_fifo(args):
    err, policy, priority = sn.fifo_thread(args.priority)
    if err:
        fail(f"SCHED_FIFO refused: {os.strerror(err)}. Needs CAP_SYS_NICE "
             "(docker run --cap-add=SYS_NICE) or a nonzero RLIMIT_RTPRIO (ulimit -r).")
    if policy != os.SCHED_FIFO:
        fail(f"SCHED_FIFO granted but the thread reports policy {policy}")
    print(f"thread runs SCHED_FIFO priority {priority}")


def mlock_or_fail():
    err = sn.lock_all_memory()
    if err:
        limit = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
        fail(f"mlockall refused: {os.strerror(err)}. memlock limit is {limit // 1024} KiB; "
             "run with docker run --ulimit memlock=-1 (or grant CAP_IPC_LOCK).")


def cmd_mlock(_args):
    mlock_or_fail()
    status = open("/proc/self/status").read().splitlines()
    print("mlockall granted: " + next(line for line in status if line.startswith("VmLck:")).replace("\t", " "))


def print_table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(row) + " |")


def range_text(values, digits=1):
    return f"{min(values):.{digits}f}-{max(values):.{digits}f}"


def print_summary(results, digits=1):
    print()
    rows = []
    for label, (cpu_text, type_text, stats) in results.items():
        rows.append([label, cpu_text, type_text] + [range_text([s[i] for s in stats], digits) for i in range(3)])
    print_table(["config", "cpu", "core type", "p50 µs range", "p99 µs range", "max µs range"], rows)


def cmd_cores(args):
    types = core_types()
    print_context()
    print(f"workload: {args.iters} dependent xorshift steps, {args.runs} runs per repeat, {args.warmup_ms} ms warm-up")
    if types is None:
        configs = [("pinned", default_cpu(None, "P")), ("unpinned", sn.UNPINNED)]
    else:
        configs = [("pinned P", args.p_cpu if args.p_cpu is not None else default_cpu(types, "P"))]
        if args.e_cpu is not None or any(c in types["E"] for c in os.sched_getaffinity(0)):
            configs.append(("pinned E", args.e_cpu if args.e_cpu is not None else default_cpu(types, "E")))
        configs.append(("unpinned", sn.UNPINNED))
    results = {}
    rows = []
    for repeat in range(1, args.repeats + 1):
        for label, cpu in configs:
            err, elapsed, ran_on = sn.workload_ns(cpu, args.runs, args.iters, args.warmup_ms)
            if err:
                fail(f"{label} on cpu {cpu} failed: {os.strerror(err)}")
            if cpu == sn.UNPINNED:
                cpu_text = "any"
                shares = {}
                for c in ran_on:
                    shares[core_label(c, types)] = shares.get(core_label(c, types), 0) + 1
                type_text = ", ".join(f"{k} {100 * n / len(ran_on):.0f}%" for k, n in sorted(shares.items()))
            else:
                cpu_text, type_text = str(cpu), core_label(cpu, types)
            stats = p50_p99_max_us(elapsed)
            results.setdefault(label, (cpu_text, type_text, []))[2].append(stats)
            rows.append([label, cpu_text, type_text, str(repeat)] + [f"{v:.1f}" for v in stats])
    print_table(["config", "cpu", "core type", "repeat", "p50 µs", "p99 µs", "max µs"], rows)
    print_summary(results)


LATE_FRACTION_OF_PERIOD = 0.5


def note_late_samples(tally, lateness_ns, queue_wait_ns, period_ns):
    late = [(l, w) for l, w in zip(lateness_ns, queue_wait_ns) if l >= LATE_FRACTION_OF_PERIOD * period_ns]
    tally[0] += len(late)
    tally[1] += len(lateness_ns)
    tally[2] += sum(l for l, _ in late)
    tally[3] += sum(min(w, l) for l, w in late)


def print_queue_waits(queue_waits):
    print()
    print(f"samples at least {LATE_FRACTION_OF_PERIOD:.0%} of a period late, and how much of their lateness was run-queue wait:")
    rows = [[label, f"{late} of {total}", f"{wait / lateness:.0%}" if lateness else "n/a"]
            for label, (late, total, lateness, wait) in queue_waits.items()]
    print_table(["config", "late samples", "run-queue wait share"], rows)


PROC = pathlib.Path("/proc")
STAT_FIELDS_AFTER_COMM_BEFORE_PROCESSOR = 36
RUNNABLE = "R"


def runnable_comms_on(cpu, own_pid):
    seen = set()
    for process in PROC.iterdir():
        if not process.name.isdigit() or int(process.name) == own_pid:
            continue
        try:
            threads = list((process / "task").iterdir())
        except OSError:
            continue
        for thread in threads:
            try:
                stat = (thread / "stat").read_text()
            except OSError:
                continue
            comm, _, rest = stat[stat.index("(") + 1:].rpartition(")")
            fields = rest.split()
            if fields[0] == RUNNABLE and int(fields[STAT_FIELDS_AFTER_COMM_BEFORE_PROCESSOR]) == cpu:
                seen.add(comm)
    return seen


class HolderSampler:
    """Polls /proc for other processes' threads runnable on `cpu`. A poll takes milliseconds, so it misses short holders."""

    def __init__(self, cpu, sampler_cpu):
        self.cpu = cpu
        self.sampler_cpu = sampler_cpu
        self.polls = 0
        self.seen = collections.Counter()

    def run(self):
        os.sched_setaffinity(0, {self.sampler_cpu})
        while True:
            self.seen.update(runnable_comms_on(self.cpu, os.getpid()))
            self.polls += 1
            if self.stop.is_set():
                return

    def __enter__(self):
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def pick_sampler_cpu(cpu, busy_cpu):
    avoid = {cpu, busy_cpu, *thread_siblings(cpu)}
    candidates = [c for c in sorted(os.sched_getaffinity(0)) if c not in avoid]
    if not candidates:
        fail("--holders needs a second cpu, away from the timed cpu's core, in this process's affinity mask")
    return candidates[-1]


def print_holders(sampler):
    print()
    print(f"tasks seen runnable on cpu {sampler.cpu} while the idle SCHED_OTHER timed thread ran, polled from cpu "
          f"{sampler.sampler_cpu} ({sampler.polls} polls, other processes only; a task seen is not proof it caused a late sample):")
    print_table(["task", "polls seen"], [[name, str(n)] for name, n in sampler.seen.most_common()])


def cmd_wakeup(args):
    if args.holders and args.unpinned:
        fail("--holders watches the timed thread's cpu: it cannot be combined with --unpinned")
    types = core_types()
    cpu = sn.UNPINNED if args.unpinned else args.cpu if args.cpu is not None else default_cpu(types, "P")
    cpu_text = "any" if args.unpinned else str(cpu)
    type_text = "unpinned" if args.unpinned else core_label(cpu, types)
    print_context()
    placement = "unpinned" if args.unpinned else f"and {args.hogs} busy SCHED_OTHER hog thread(s) all pinned to cpu {cpu} ({type_text})"
    print(f"timed thread {placement}; period {args.period_us} µs, {args.samples} samples per repeat")
    load = f"{args.hogs} hog" + ("s" if args.hogs != 1 else "")
    configs = [("SCHED_OTHER, idle", sn.NOT_FIFO, 0)]
    if not args.unpinned:
        configs.append((f"SCHED_OTHER, {load}", sn.NOT_FIFO, args.hogs))
    err, _, _ = sn.fifo_thread(args.fifo_priority)
    if err:
        print(f"real-time rows skipped: {os.strerror(err)} (needs CAP_SYS_NICE)", file=sys.stderr)
    else:
        configs.append((f"SCHED_FIFO {args.fifo_priority}, idle", args.fifo_priority, 0))
        if not args.unpinned:
            configs.append((f"SCHED_FIFO {args.fifo_priority}, {load}", args.fifo_priority, args.hogs))
    suffix = f", busy cpu {args.busy_cpu}" if args.busy_cpu is not None else ""
    suffix += ", unpinned" if args.unpinned else ""
    busy_cpu = args.busy_cpu if args.busy_cpu is not None else sn.UNPINNED
    memory_modes = [("", False), (", mlockall", True)] if args.mlockall else [("", False)]
    sampler = HolderSampler(cpu, pick_sampler_cpu(cpu, args.busy_cpu)) if args.holders else None
    slacks = set()
    queue_waits = {}
    results = {}
    rows = []
    for repeat in range(1, args.repeats + 1):
        for mode, locked in memory_modes:
            if locked:
                mlock_or_fail()
            for label, priority, hogs in configs:
                label += mode + suffix
                watched = sampler if sampler and priority == sn.NOT_FIFO and hogs == 0 else contextlib.nullcontext()
                with watched:
                    err, lateness, slack, queue_wait = sn.wakeup_lateness_ns(cpu, args.period_us * 1000, args.samples, priority,
                                                                             hogs, args.timerslack_ns, busy_cpu)
                if err:
                    fail(f"{label} on cpu {cpu} failed: {os.strerror(err)}")
                if priority == sn.NOT_FIFO:
                    slacks.add(slack)
                stats = p50_p99_max_us(lateness)
                results.setdefault(label, (cpu_text, type_text, []))[2].append(stats)
                note_late_samples(queue_waits.setdefault(label, [0, 0, 0.0, 0.0]), lateness, queue_wait, args.period_us * 1000)
                rows.append([label, cpu_text, type_text, str(repeat)] + [f"{v:.1f}" for v in stats])
            if locked:
                sn.unlock_all_memory()
    print("wake-up lateness, µs past the absolute deadline:")
    print_table(["config", "cpu", "core type", "repeat", "p50 µs", "p99 µs", "max µs"], rows)
    print_summary(results)
    print_queue_waits(queue_waits)
    if sampler:
        print_holders(sampler)
    print("timer slack " + " and ".join(f"{s} ns" for s in sorted(slacks)) + " in the SCHED_OTHER timed thread (real-time threads get none)")


def run_repeats(repeats, configs, measure, digits=1):
    results = {}
    rows = []
    for repeat in range(1, repeats + 1):
        for label, cpu_text, type_text, arguments in configs:
            stats = measure(*arguments)
            results.setdefault(label, (cpu_text, type_text, []))[2].append(stats)
            rows.append([label, cpu_text, type_text, str(repeat)] + [f"{v:.{digits}f}" for v in stats])
    return rows, results


def cmd_switch(args):
    types = core_types()
    print_context()
    cpus = [args.cpu] if args.cpu is not None else [default_cpu(types, "P")] + ([default_cpu(types, "E")] if types else [])
    print(f"two threads pinned to one cpu, handing a token back and forth; {args.samples} round trips per repeat. "
          "One-way = half a round trip: two context switches and two syscalls, timer reads included.")

    def measure(kind, cpu):
        try:
            err, rtt = sn.switch_rtt_ns(kind, cpu, args.samples)
        except ValueError as e:
            fail(f"{kind} on cpu {cpu} refused: {e}")
        if err:
            fail(f"{kind} on cpu {cpu} failed: {os.strerror(err)}")
        return p50_p99_max_us([v / 2 for v in rtt])

    configs = [(f"{kind} ping-pong, {core_label(cpu, types)}", str(cpu), core_label(cpu, types), (kind, cpu))
               for cpu in cpus for kind in ("pipe", "futex")]
    rows, results = run_repeats(args.repeats, configs, measure, digits=2)
    print("one-way context-switch latency:")
    print_table(["config", "cpu", "core type", "repeat", "p50 µs", "p99 µs", "max µs"], rows)
    print_summary(results)


def core_pairs(types, all_e_pairs=False):
    allowed = sorted(os.sched_getaffinity(0))
    first_p = default_cpu(types, "P")
    sibling = [c for c in thread_siblings(first_p) if c in allowed]
    other_p = [c for c in (types["P"] if types else allowed) if c in allowed and c != first_p and c not in sibling]
    pairs = []
    if sibling:
        pairs.append(("same core, HT siblings", first_p, sibling[0]))
    if other_p:
        pairs.append(("different cores", first_p, other_p[len(other_p) // 2]))
    if types:
        e_cpus = [c for c in types["E"] if c in allowed]
        e_first = default_cpu(types, "E")
        if e_cpus:
            pairs.append(("P-E", first_p, e_first))
        if all_e_pairs:
            pairs += [(f"E-E {a},{b}", a, b) for a, b in itertools.combinations(e_cpus, 2)]
        elif len(e_cpus) > 1:
            pairs.append(("E-E", e_first, next(c for c in e_cpus if c > e_first) if e_first != e_cpus[-1] else e_cpus[0]))
    return pairs


def cmd_core2core(args):
    types = core_types()
    pairs = core_pairs(types, args.all_e_pairs)
    if not pairs:
        fail("need two cpus in this process's affinity mask")
    print_context()
    print(f"two spinning threads pass one cache line back and forth; {args.batches} batches of "
          f"{args.round_trips} round trips per repeat; one-way = half a round trip")

    def measure(cpu_a, cpu_b):
        try:
            err, one_way = sn.core_to_core_one_way_ns(cpu_a, cpu_b, args.batches, args.round_trips)
        except ValueError as e:
            fail(f"pair {cpu_a},{cpu_b} refused: {e}")
        if err:
            fail(f"pair {cpu_a},{cpu_b} failed: {os.strerror(err)}")
        ordered = sorted(one_way)
        return [ordered[0], percentile(ordered, 0.50), ordered[-1]]

    configs = [(name, f"{a},{b}", f"{core_label(a, types)}, {core_label(b, types)}", (a, b)) for name, a, b in pairs]
    rows, results = run_repeats(args.repeats, configs, measure)
    print("one-way cache-line latency:")
    print_table(["pair", "cpus", "core types", "repeat", "min ns", "median ns", "max ns"], rows)
    print()
    print_table(["pair", "cpus", "core types", "min ns range", "median ns range", "max ns range"],
                [[label, cpu_text, type_text] + [range_text([s[i] for s in stats]) for i in range(3)]
                 for label, (cpu_text, type_text, stats) in results.items()])


def handoff_placements(types):
    allowed = sorted(os.sched_getaffinity(0))
    kinds = [kind for kind in ("P", "E") if any(c in allowed for c in types[kind])] if types else [None]
    placements = []
    for kind in kinds:
        pool = [c for c in (types[kind] if types else allowed) if c in allowed]
        waiter = default_cpu(types, kind) if kind else allowed[-1]
        apart = [c for c in pool if c != waiter and c not in thread_siblings(waiter)]
        if apart:
            placements.append((f"{kind}-core" if kind else "cpu", waiter, apart[len(apart) // 2]))
    return placements


DIRECTIONS = ("P to E", "E to P", "P to P", "E to E", "other")


def direction(slept_cpu, woke_cpu, types):
    classes = [{"P-core": "P", "E-core": "E"}.get(core_label(c, types)) for c in (slept_cpu, woke_cpu)]
    return "other" if None in classes else " to ".join(classes)


def core_shares(tally):
    return ", ".join(f"{k} {n} ({100 * n / tally.total():.0f}%)" for k, n in sorted(tally.items()))


def cmd_handoff(args):
    types = core_types()
    placements = handoff_placements(types)
    if not placements:
        fail("need two cpus on different cores in this process's affinity mask")
    waits = args.wait or ["spin", "futex"]
    print_context()
    print(f"waker thread and waiter thread; the waker stamps the clock just before it publishes the new value and wakes "
          f"the waiter (futex: FUTEX_WAKE, condvar: store under the mutex then notify_one, atomic: notify_one), the "
          f"waiter stamps it just after its wait returns; "
          f"{args.samples} handoffs per repeat, {args.repeats} repeats, waker waits {sn.ARM_SETTLE_US} µs after the waiter is armed")
    placement = {}
    first_cpus = {}
    changes = {}

    def measure(wait, waiter, waker, label):
        try:
            err, latency, slept_on, woke_on = sn.handoff_latency_ns(wait, waiter, waker, args.samples)
        except ValueError as e:
            fail(f"{wait} waiter on cpu {waiter} refused: {e}")
        if err:
            fail(f"{wait} waiter on cpu {waiter}, waker on cpu {waker} failed: {os.strerror(err)}")
        if waiter == sn.UNPINNED:
            warmup_slept, slept_on = slept_on[:sn.WARMUP_HANDOFFS], slept_on[sn.WARMUP_HANDOFFS:]
            warmup_woke, woke_on = woke_on[:sn.WARMUP_HANDOFFS], woke_on[sn.WARMUP_HANDOFFS:]
            slept, woke, stayed = placement.setdefault(label, (collections.Counter(), collections.Counter(), [0, 0]))
            slept.update(core_label(c, types) for c in slept_on)
            woke.update(core_label(c, types) for c in woke_on)
            stayed[0] += sum(a == b for a, b in zip(slept_on, woke_on))
            stayed[1] += len(woke_on)
            first_cpus.setdefault(label, collections.Counter())[core_label(warmup_slept[0], types)] += 1
            moved, warmup_moved = changes.setdefault(label, (collections.Counter(), [0, 0]))
            moved.update(direction(a, b, types) for a, b in zip(slept_on, woke_on) if a != b)
            warmup_moved[0] += sum(a != b for a, b in zip(warmup_slept, warmup_woke))
            warmup_moved[1] += len(warmup_woke)
        return p50_p99_max_us(latency)

    configs = []
    for kind, waiter, waker in placements:
        for pinned in (True, False):
            for wait in waits:
                label = f"{wait}, {'pinned' if pinned else 'unpinned'}, {kind}"
                waiter_cpu = waiter if pinned else sn.UNPINNED
                cpus = f"{waiter if pinned else 'any'},{waker}"
                core_types_text = f"{core_label(waiter, types) if pinned else 'any'}, {core_label(waker, types)}"
                configs.append((label, cpus, core_types_text, (wait, waiter_cpu, waker, label)))
    rows, results = run_repeats(args.repeats, configs, measure, digits=2)
    print("one-way thread-to-thread wake latency (columns: waiter cpu, waker cpu):")
    print_table(["config", "waiter,waker cpus", "core types", "repeat", "p50 µs", "p99 µs", "max µs"], rows)
    print_summary(results, digits=2)
    if placement:
        print()
        print("where the unpinned waiter slept and woke:")
        print_table(["config", "armed on", "woke on", "woke on the cpu it armed on"],
                    [[label, core_shares(slept), core_shares(woke), f"{stayed} of {total}"]
                     for label, (slept, woke, (stayed, total)) in placement.items()])
        print()
        print("first cpu of each unpinned waiter thread:")
        print_table(["config", "core class of the first cpu, one thread per repeat"],
                    [[label, core_shares(tally)] for label, tally in first_cpus.items()])
        print()
        print("wakeups that changed cpu, by direction of the core class change:")
        print_table(["config", "timed wakeups that changed cpu", "warm-up wakeups that changed cpu", "timed, by direction"],
                    [[label, f"{sum(moved.values())} of {placement[label][2][1]}", f"{warmup_moved} of {warmup_total}",
                      ", ".join(f"{name} {moved[name]}" for name in DIRECTIONS)]
                     for label, (moved, (warmup_moved, warmup_total)) in changes.items()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    sub.add_parser("topology", help="P/E split and power state").set_defaults(run=cmd_topology)
    pin = sub.add_parser("pin", help="pin a std::thread by native handle, report where it ran")
    pin.add_argument("--cpu", type=int, required=True)
    pin.set_defaults(run=cmd_pin)
    fifo = sub.add_parser("fifo", help="request SCHED_FIFO for a thread")
    fifo.add_argument("--priority", type=int, default=10)
    fifo.set_defaults(run=cmd_fifo)
    sub.add_parser("mlock", help="mlockall(MCL_CURRENT | MCL_FUTURE)").set_defaults(run=cmd_mlock)
    cores = sub.add_parser("cores", help="fixed workload pinned to a P-core, an E-core, and unpinned")
    cores.add_argument("--runs", type=int, default=2000)
    cores.add_argument("--repeats", type=int, default=3)
    cores.add_argument("--iters", type=int, default=100_000)
    cores.add_argument("--warmup-ms", type=int, default=200)
    cores.add_argument("--p-cpu", type=int)
    cores.add_argument("--e-cpu", type=int)
    cores.set_defaults(run=cmd_cores)
    wakeup = sub.add_parser("wakeup", help="periodic wake-up lateness, SCHED_OTHER vs SCHED_FIFO, under load")
    wakeup.add_argument("--cpu", type=int)
    wakeup.add_argument("--period-us", type=int, default=1000)
    wakeup.add_argument("--samples", type=int, default=2000)
    wakeup.add_argument("--repeats", type=int, default=3)
    wakeup.add_argument("--hogs", type=int, default=2)
    wakeup.add_argument("--fifo-priority", type=int, default=80)
    wakeup.add_argument("--timerslack-ns", type=int, default=0, help="PR_SET_TIMERSLACK for the timed thread; 0 keeps the default")
    wakeup.add_argument("--busy-cpu", type=int, help="one more SCHED_OTHER hog on this cpu, e.g. the timed cpu's HT sibling")
    wakeup.add_argument("--unpinned", action="store_true", help="leave the timed thread on any cpu; idle rows only")
    wakeup.add_argument("--holders", action="store_true", help="poll /proc from another cpu for tasks runnable on the timed cpu during the idle SCHED_OTHER row")
    wakeup.add_argument("--mlockall", action="store_true", help="add a row group measured under mlockall(MCL_CURRENT | MCL_FUTURE)")
    wakeup.set_defaults(run=cmd_wakeup)
    switch = sub.add_parser("switch", help="context-switch latency: two threads on one cpu over a pipe and a futex")
    switch.add_argument("--cpu", type=int)
    switch.add_argument("--samples", type=int, default=2000)
    switch.add_argument("--repeats", type=int, default=3)
    switch.set_defaults(run=cmd_switch)
    core2core = sub.add_parser("core2core", help="cache-line ping-pong latency between two pinned cores")
    core2core.add_argument("--batches", type=int, default=200)
    core2core.add_argument("--round-trips", type=int, default=1000)
    core2core.add_argument("--repeats", type=int, default=3)
    core2core.add_argument("--all-e-pairs", action="store_true", help="every distinct pair of E-cores instead of one")
    core2core.set_defaults(run=cmd_core2core)
    handoff = sub.add_parser("handoff", help="thread-to-thread wake latency, waiter spinning or blocked in a futex, "
                                             "condition_variable or atomic::wait")
    handoff.add_argument("--wait", nargs="+", choices=["spin", "futex", "condvar", "atomic"],
                         help="wait modes to interleave; default spin and futex")
    handoff.add_argument("--samples", type=int, default=2000)
    handoff.add_argument("--repeats", type=int, default=3)
    handoff.set_defaults(run=cmd_handoff)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
