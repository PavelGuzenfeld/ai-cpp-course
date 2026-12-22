"""Lesson 22 through its CLI. Deterministic outcomes only: where a thread ran,
whether a request was granted, what sysfs says. No timing thresholds."""

import contextlib
import os
import pathlib
import re
import resource
import subprocess
import sys

import pytest

from cpu_topology import core_types, parse_cpulist
from sched_trace_report import TIMED_COMM, UNPINNED_COMM

LAB = pathlib.Path(__file__).resolve().parent / "sched_lab.py"
CAP_SYS_NICE = 23
CAP_IPC_LOCK = 14
EIGHT_MIB = 8 << 20
WARMUP_HANDOFFS = 100


def lab(*args):
    return subprocess.run([sys.executable, str(LAB), *args], capture_output=True, text=True)


def has_capability(bit):
    status = pathlib.Path("/proc/self/status").read_text()
    cap_eff = next(line.split()[1] for line in status.splitlines() if line.startswith("CapEff:"))
    return bool(int(cap_eff, 16) >> bit & 1)


def may_use_sched_fifo():
    return has_capability(CAP_SYS_NICE) or resource.getrlimit(resource.RLIMIT_RTPRIO)[0] > 0


def memlock_limited_to_the_default():
    limit = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    return limit != resource.RLIM_INFINITY and limit <= EIGHT_MIB


def real_hybrid_topology():
    return core_types(pathlib.Path("/sys/devices"))


def fake_sysfs(root, p_cpus=None, e_cpus=None):
    for name, cpus in (("cpu_core", p_cpus), ("cpu_atom", e_cpus)):
        if cpus is not None:
            (root / name).mkdir()
            (root / name / "cpus").write_text(cpus + "\n")
    return root


class TestCpulistParsing:
    def test_ranges_and_singletons_expand_to_every_cpu(self):
        assert parse_cpulist("0-3,8,10-11\n") == [0, 1, 2, 3, 8, 10, 11]

    def test_a_single_cpu_range_is_that_cpu(self):
        assert parse_cpulist("5-5") == [5]

    def test_empty_list_is_no_cpus(self):
        assert parse_cpulist("\n") == []


class TestHybridSplitFromSysfs:
    def test_i7_12700h_layout_gives_twelve_p_threads_and_eight_e_cores(self, tmp_path):
        types = core_types(fake_sysfs(tmp_path, "0-11", "12-19"))
        assert types == {"P": list(range(12)), "E": list(range(12, 20))}

    def test_a_part_without_cpu_atom_is_not_hybrid(self, tmp_path):
        assert core_types(fake_sysfs(tmp_path, p_cpus="0-7")) is None

    def test_a_part_with_neither_pmu_directory_is_not_hybrid(self, tmp_path):
        assert core_types(tmp_path) is None

    @pytest.mark.skipif(real_hybrid_topology() is None, reason="not a hybrid P/E part: no /sys/devices/cpu_atom")
    def test_topology_command_names_both_core_sets_and_they_cover_every_online_cpu(self):
        out = lab("topology").stdout
        types = real_hybrid_topology()
        online = parse_cpulist(pathlib.Path("/sys/devices/system/cpu/online").read_text())
        assert sorted(types["P"] + types["E"]) == online
        assert "P-cores:" in out and "E-cores:" in out


class TestPinning:
    def test_a_thread_pinned_through_its_native_handle_reports_that_cpu(self):
        cpu = max(os.sched_getaffinity(0))
        result = lab("pin", "--cpu", str(cpu))
        assert result.returncode == 0, result.stderr
        assert f"pinned thread ran on cpu {cpu} " in result.stdout

    def test_pinning_to_a_cpu_that_does_not_exist_fails_with_the_errno(self):
        result = lab("pin", "--cpu", str(os.cpu_count() + 1))
        assert result.returncode != 0
        assert "Invalid argument" in result.stderr

    def test_pinning_beyond_the_cpu_set_size_is_refused_before_the_syscall(self):
        result = lab("pin", "--cpu", "1024")
        assert result.returncode != 0
        assert "CPU_SETSIZE" in result.stderr

    @pytest.mark.skipif(real_hybrid_topology() is None, reason="not a hybrid P/E part: no /sys/devices/cpu_atom")
    def test_pin_output_names_the_core_type_of_the_cpu(self):
        allowed = os.sched_getaffinity(0)
        types = real_hybrid_topology()
        for kind in ("P", "E"):
            cpus = [c for c in types[kind] if c in allowed]
            if not cpus:
                pytest.skip(f"no {kind}-core in this process's affinity mask")
            assert f"cpu {cpus[0]} ({kind}-core)" in lab("pin", "--cpu", str(cpus[0])).stdout


class TestSchedFifo:
    @pytest.mark.skipif(may_use_sched_fifo(), reason="process holds CAP_SYS_NICE or a nonzero RLIMIT_RTPRIO")
    def test_without_the_capability_the_request_fails_and_names_the_fix(self):
        result = lab("fifo", "--priority", "10")
        assert result.returncode != 0
        assert "Operation not permitted" in result.stderr
        assert "CAP_SYS_NICE" in result.stderr

    @pytest.mark.skipif(not may_use_sched_fifo(), reason="needs CAP_SYS_NICE: docker run --cap-add=SYS_NICE")
    def test_with_the_capability_the_thread_runs_as_sched_fifo_at_that_priority(self):
        result = lab("fifo", "--priority", "10")
        assert result.returncode == 0, result.stderr
        assert "thread runs SCHED_FIFO priority 10" in result.stdout


class TestMlockall:
    @pytest.mark.skipif(
        resource.getrlimit(resource.RLIMIT_MEMLOCK)[0] != resource.RLIM_INFINITY,
        reason="needs an unlimited memlock limit: docker run --ulimit memlock=-1",
    )
    def test_with_an_unlimited_memlock_limit_every_mapped_page_is_locked(self):
        result = lab("mlock")
        assert result.returncode == 0, result.stderr
        assert "mlockall granted" in result.stdout

    @pytest.mark.skipif(
        has_capability(CAP_IPC_LOCK) or not memlock_limited_to_the_default(),
        reason="memlock limit above the 8 MiB default, or CAP_IPC_LOCK held",
    )
    def test_under_the_default_memlock_limit_the_request_fails_and_names_the_fix(self):
        result = lab("mlock")
        assert result.returncode != 0
        assert "--ulimit memlock=-1" in result.stderr


def no_p_core_in_cpuset():
    types = real_hybrid_topology()
    return types is not None and not set(types["P"]) & set(os.sched_getaffinity(0))


class TestBenchmarksLabelEveryRow:
    @pytest.mark.skipif(no_p_core_in_cpuset(), reason="no P-core in this cpuset")
    def test_core_comparison_names_the_core_type_of_every_row(self):
        result = lab("cores", "--runs", "5", "--repeats", "1", "--iters", "1000", "--warmup-ms", "0")
        assert result.returncode == 0, result.stderr
        rows = [line for line in result.stdout.splitlines() if line.startswith("|") and "cpu" not in line]
        assert any(row.startswith("| unpinned") for row in rows)
        assert all(("P-core" in row or "E-core" in row or "type unknown" in row) for row in rows if "---" not in row)

    def test_wakeup_benchmark_states_policy_and_load_for_every_row(self):
        cpu = max(os.sched_getaffinity(0))
        result = lab("wakeup", "--cpu", str(cpu), "--samples", "5", "--repeats", "1", "--hogs", "1")
        assert result.returncode == 0, result.stderr
        assert "SCHED_OTHER, idle" in result.stdout
        assert "SCHED_OTHER, 1 hog" in result.stdout
        fifo_rows = "SCHED_FIFO" in result.stdout
        assert fifo_rows == may_use_sched_fifo()


def table_rows(stdout):
    lines = [line for line in stdout.splitlines() if line.startswith("|")]
    return [line for line in lines if len(line.split("|")) > 4 and line.split("|")[4].strip().isdigit()]


class TestContextSwitch:
    @pytest.mark.parametrize("handoff", ["pipe", "futex"])
    def test_every_row_names_the_handoff_the_cpu_and_its_core_type(self, handoff):
        cpu = max(os.sched_getaffinity(0))
        result = lab("switch", "--cpu", str(cpu), "--samples", "5", "--repeats", "1")
        assert result.returncode == 0, result.stderr
        rows = [row for row in table_rows(result.stdout) if row.startswith(f"| {handoff} ")]
        assert rows and all(f"| {cpu} |" in row and ("-core" in row or "type unknown" in row) for row in rows)

    @pytest.mark.skipif(real_hybrid_topology() is None, reason="not a hybrid P/E part: no /sys/devices/cpu_atom")
    def test_without_a_cpu_it_measures_a_p_core_and_an_e_core(self):
        result = lab("switch", "--samples", "5", "--repeats", "1")
        assert result.returncode == 0, result.stderr
        assert "P-core" in result.stdout and "E-core" in result.stdout

    def test_a_cpu_beyond_the_cpu_set_size_is_refused(self):
        result = lab("switch", "--cpu", "1024")
        assert result.returncode != 0
        assert "CPU_SETSIZE" in result.stderr


def two_allowed_cpus():
    return len(os.sched_getaffinity(0)) >= 2


class TestCoreToCore:
    @pytest.mark.skipif(not two_allowed_cpus(), reason="needs two cpus in the affinity mask")
    def test_every_row_names_both_cpus_and_their_core_types(self):
        result = lab("core2core", "--batches", "2", "--round-trips", "10", "--repeats", "1")
        assert result.returncode == 0, result.stderr
        rows = table_rows(result.stdout)
        assert rows
        for row in rows:
            cpus = row.split("|")[2].strip()
            assert len(cpus.split(",")) == 2 and cpus.split(",")[0] != cpus.split(",")[1]
            assert row.count("-core") == 2 or "type unknown" in row

    @pytest.mark.skipif(real_hybrid_topology() is None, reason="not a hybrid P/E part: no /sys/devices/cpu_atom")
    def test_a_hybrid_part_gets_the_p_p_p_e_and_e_e_pairs(self):
        result = lab("core2core", "--batches", "2", "--round-trips", "10", "--repeats", "1")
        assert result.returncode == 0, result.stderr
        kinds = {row.split("|")[3].strip() for row in table_rows(result.stdout)}
        assert {"P-core, P-core", "P-core, E-core", "E-core, E-core"} <= kinds


class TestThreadToThreadHandoff:
    @pytest.mark.skipif(not two_allowed_cpus(), reason="needs two cpus in the affinity mask")
    @pytest.mark.parametrize("wait", ["spin", "futex", "condvar", "atomic"])
    def test_each_wait_mode_gives_rows_with_ordered_nonnegative_percentiles(self, wait):
        result = lab("handoff", "--wait", wait, "--samples", "20", "--repeats", "1")
        assert result.returncode == 0, result.stderr
        rows = [row for row in table_rows(result.stdout) if row.startswith(f"| {wait},")]
        assert rows
        for row in rows:
            p50, p99, worst = (float(v) for v in row.split("|")[-4:-1])
            assert 0 <= p50 <= p99 <= worst

    @pytest.mark.skipif(not two_allowed_cpus(), reason="needs two cpus in the affinity mask")
    def test_without_a_wait_option_both_modes_run_and_only_unpinned_rows_say_any(self):
        result = lab("handoff", "--samples", "20", "--repeats", "1")
        assert result.returncode == 0, result.stderr
        rows = table_rows(result.stdout)
        assert any(row.startswith("| spin,") for row in rows) and any(row.startswith("| futex,") for row in rows)
        assert any(", unpinned," in row and "| any," in row for row in rows)
        assert any(", pinned," in row and "| any," not in row for row in rows)

    @pytest.mark.skipif(not two_allowed_cpus(), reason="needs two cpus in the affinity mask")
    def test_pinned_waiter_and_waker_are_on_different_cpus(self):
        result = lab("handoff", "--samples", "20", "--repeats", "1")
        pinned = [row for row in table_rows(result.stdout) if ", pinned," in row]
        assert pinned
        for row in pinned:
            waiter, waker = (c.strip() for c in row.split("|")[2].split(","))
            assert waiter != waker

    @pytest.mark.skipif(not two_allowed_cpus(), reason="needs two cpus in the affinity mask")
    def test_blocking_waiters_in_one_run_each_report_where_every_unpinned_wakeup_slept_and_landed(self):
        samples, waits = 20, ["futex", "condvar", "atomic"]
        result = lab("handoff", "--wait", *waits, "--samples", str(samples), "--repeats", "1")
        assert result.returncode == 0, result.stderr
        assert {row.split("|")[1].split(",")[0].strip() for row in table_rows(result.stdout)} == set(waits)
        placement = result.stdout.split("where the unpinned waiter slept and woke:")[1].split("first cpu of each unpinned waiter thread:")[0]
        rows = [line.split("|")[1:-1] for line in placement.splitlines() if ", unpinned," in line]
        assert {row[0].split(",")[0].strip() for row in rows} == set(waits)
        for _, slept_on, woke_on, stayed in rows:
            assert sum(int(n) for n in re.findall(r"(\d+) \(\d+%\)", slept_on)) == samples
            assert sum(int(n) for n in re.findall(r"(\d+) \(\d+%\)", woke_on)) == samples
            assert int(stayed.split(" of ")[0]) <= samples == int(stayed.split(" of ")[1])

    @pytest.mark.skipif(not two_allowed_cpus(), reason="needs two cpus in the affinity mask")
    def test_unpinned_waiters_report_each_threads_first_cpu_and_split_changed_wakeups_by_direction(self):
        samples, repeats, waits = 20, 2, ["futex", "condvar", "atomic"]
        result = lab("handoff", "--wait", *waits, "--samples", str(samples), "--repeats", str(repeats))
        assert result.returncode == 0, result.stderr
        first = result.stdout.split("first cpu of each unpinned waiter thread:")[1].split("wakeups that changed cpu, by direction")[0]
        first_rows = [line.split("|")[1:-1] for line in first.splitlines() if ", unpinned," in line]
        assert {row[0].split(",")[0].strip() for row in first_rows} == set(waits)
        for _, classes in first_rows:
            assert sum(int(n) for n in re.findall(r"(\d+) \(\d+%\)", classes)) == repeats
        changed = result.stdout.split("wakeups that changed cpu, by direction of the core class change:")[1]
        changed_rows = [line.split("|")[1:-1] for line in changed.splitlines() if ", unpinned," in line]
        assert {row[0].split(",")[0].strip() for row in changed_rows} == set(waits)
        for _, count, warmup, directions in changed_rows:
            counts = {name: int(n) for name, n in re.findall(r"(P to E|E to P|P to P|E to E|other) (\d+)", directions)}
            assert set(counts) == {"P to E", "E to P", "P to P", "E to E", "other"}
            assert sum(counts.values()) == int(count.split(" of ")[0])
            assert int(count.split(" of ")[1]) == samples * repeats
            assert int(warmup.split(" of ")[1]) == WARMUP_HANDOFFS * repeats

    def test_an_unknown_wait_mode_is_refused_naming_the_choices(self):
        result = lab("handoff", "--wait", "sleep")
        assert result.returncode != 0
        assert all(wait in result.stderr for wait in ("spin", "futex", "condvar", "atomic"))


class TestEveryEcorePair:
    @pytest.mark.skipif(real_hybrid_topology() is None, reason="not a hybrid P/E part: no /sys/devices/cpu_atom")
    def test_all_e_pairs_measures_each_distinct_pair_of_allowed_e_cores_once(self):
        e_cpus = [c for c in real_hybrid_topology()["E"] if c in os.sched_getaffinity(0)]
        result = lab("core2core", "--batches", "2", "--round-trips", "10", "--repeats", "1", "--all-e-pairs")
        assert result.returncode == 0, result.stderr
        pairs = [row.split("|")[2].strip() for row in table_rows(result.stdout) if "E-core, E-core" in row]
        assert len(pairs) == len(set(pairs)) == len(e_cpus) * (len(e_cpus) - 1) // 2


class TestWakeupConditions:
    def test_run_queue_wait_inside_late_samples_is_reported_for_every_config(self):
        cpu = max(os.sched_getaffinity(0))
        result = lab("wakeup", "--cpu", str(cpu), "--samples", "5", "--repeats", "1", "--hogs", "1")
        assert result.returncode == 0, result.stderr
        assert "run-queue wait" in result.stdout

    def test_an_unpinned_timed_thread_is_named_in_every_row(self):
        result = lab("wakeup", "--unpinned", "--samples", "5", "--repeats", "1")
        assert result.returncode == 0, result.stderr
        rows = table_rows(result.stdout)
        assert rows and all(", unpinned |" in row for row in rows)

    def test_the_timer_slack_the_thread_held_is_reported_and_follows_the_request(self):
        cpu = max(os.sched_getaffinity(0))
        result = lab("wakeup", "--cpu", str(cpu), "--samples", "5", "--repeats", "1", "--hogs", "1",
                     "--timerslack-ns", "1")
        assert result.returncode == 0, result.stderr
        assert "timer slack 1 ns" in result.stdout

    @pytest.mark.skipif(not two_allowed_cpus(), reason="needs two cpus in the affinity mask")
    def test_a_busy_sibling_cpu_is_named_in_every_row(self):
        cpus = sorted(os.sched_getaffinity(0))
        result = lab("wakeup", "--cpu", str(cpus[-1]), "--samples", "5", "--repeats", "1", "--hogs", "1",
                     "--busy-cpu", str(cpus[0]))
        assert result.returncode == 0, result.stderr
        rows = table_rows(result.stdout)
        assert rows and all(f"busy cpu {cpus[0]}" in row for row in rows)

    @pytest.mark.skipif(
        resource.getrlimit(resource.RLIMIT_MEMLOCK)[0] != resource.RLIM_INFINITY,
        reason="needs an unlimited memlock limit: docker run --ulimit memlock=-1",
    )
    def test_mlockall_adds_a_locked_row_for_every_unlocked_one(self):
        cpu = max(os.sched_getaffinity(0))
        result = lab("wakeup", "--cpu", str(cpu), "--samples", "5", "--repeats", "1", "--hogs", "1", "--mlockall")
        assert result.returncode == 0, result.stderr
        rows = table_rows(result.stdout)
        locked = [row for row in rows if ", mlockall |" in row]
        assert locked and len(locked) * 2 == len(rows)

    @pytest.mark.skipif(
        has_capability(CAP_IPC_LOCK) or not memlock_limited_to_the_default(),
        reason="memlock limit above the 8 MiB default, or CAP_IPC_LOCK held",
    )
    def test_mlockall_under_the_default_limit_fails_and_names_the_fix(self):
        result = lab("wakeup", "--samples", "5", "--repeats", "1", "--mlockall")
        assert result.returncode != 0
        assert "--ulimit memlock=-1" in result.stderr


def holder_counts(stdout):
    lines = stdout.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("tasks seen runnable on cpu"))
    polls = int(re.search(r"(\d+) polls", lines[start]).group(1))
    rows = [line.split("|")[1:3] for line in lines[start + 3:] if line.startswith("|")]
    return polls, {name.strip(): int(count) for name, count in rows}


class TestWakeupHolders:
    @pytest.mark.skipif(not two_allowed_cpus(), reason="needs two cpus in the affinity mask")
    def test_holders_report_names_the_watched_cpu_and_counts_polls(self):
        cpu = max(os.sched_getaffinity(0))
        result = lab("wakeup", "--cpu", str(cpu), "--samples", "5", "--repeats", "1", "--hogs", "1", "--holders")
        assert result.returncode == 0, result.stderr
        polls, seen = holder_counts(result.stdout)
        assert polls >= 1
        assert all(0 < count <= polls for count in seen.values())

    def test_holders_without_a_pinned_cpu_is_refused(self):
        result = lab("wakeup", "--unpinned", "--samples", "5", "--repeats", "1", "--holders")
        assert result.returncode != 0
        assert "--holders" in result.stderr and "--unpinned" in result.stderr and "unrecognized" not in result.stderr


def thread_names(pid):
    names = set()
    for comm in pathlib.Path(f"/proc/{pid}/task").glob("*/comm"):
        with contextlib.suppress(OSError):
            names.add(comm.read_text().strip())
    return names


class TestTimedThreadName:
    @pytest.mark.skipif(not two_allowed_cpus(), reason="needs two cpus in the affinity mask")
    @pytest.mark.parametrize("args, name", [
        (["wakeup", "--cpu", str(max(os.sched_getaffinity(0))), "--hogs", "0"], TIMED_COMM),
        (["handoff", "--wait", "futex"], UNPINNED_COMM),
    ])
    def test_the_measured_thread_carries_the_name_sched_trace_report_looks_for(self, args, name):
        run = subprocess.Popen([sys.executable, str(LAB), *args, "--samples", "2000", "--repeats", "1"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        names = set()
        while run.poll() is None and name not in names:
            names |= thread_names(run.pid)
        run.kill()
        run.wait()
        assert name in names
