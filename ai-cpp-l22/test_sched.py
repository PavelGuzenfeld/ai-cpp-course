"""Lesson 22 through its CLI. Deterministic outcomes only: where a thread ran,
whether a request was granted, what sysfs says. No timing thresholds."""

import os
import pathlib
import resource
import subprocess
import sys

import pytest

from cpu_topology import core_types, parse_cpulist

LAB = pathlib.Path(__file__).resolve().parent / "sched_lab.py"
CAP_SYS_NICE = 23
CAP_IPC_LOCK = 14
EIGHT_MIB = 8 << 20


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
