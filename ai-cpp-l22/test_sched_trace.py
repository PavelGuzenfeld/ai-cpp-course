"""sched_trace.sh refusals and sched_trace_report.py on a hand-written ftrace text with known answers."""

import os
import pathlib
import subprocess

import pytest

from cpu_topology import core_types
from sched_trace_report import report

SCRIPT = pathlib.Path(__file__).resolve().parent / "sched_trace.sh"
NOBODY = 65534

TRACE = """\
# tracer: nop
#
          <idle>-0       [006] d.h2. 100.000000: sched_wakeup: comm=l22-timed pid=4242 prio=120 target_cpu=006
          <idle>-0       [006] d.h2. 100.000100: sched_wakeup: comm=kworker/6:1-events pid=77 prio=120 target_cpu=006
     Web Content-900     [006] d..2. 100.000700: sched_switch: prev_comm=Web Content prev_pid=900 prev_prio=120 prev_state=R ==> next_comm=kworker/6:1-events next_pid=77 next_prio=120
 kworker/6:1-events-77   [006] d..2. 100.001500: sched_switch: prev_comm=kworker/6:1-events prev_pid=77 prev_prio=120 prev_state=I ==> next_comm=l22-timed next_pid=4242 next_prio=120
          <idle>-0       [006] d.h2. 100.002000: sched_wakeup: comm=l22-timed pid=4242 prio=120 target_cpu=006
         python3-4240    [006] d..2. 100.002100: sched_migrate_task: comm=l22-timed pid=4242 prio=120 orig_cpu=6 dest_cpu=7
          <idle>-0       [007] d..2. 100.002500: sched_switch: prev_comm=swapper/7 prev_pid=0 prev_prio=120 prev_state=R ==> next_comm=l22-timed next_pid=4242 next_prio=120
          <idle>-0       [007] d.h2. 100.003000: sched_wakeup: comm=l22-timed pid=4242 prio=120 target_cpu=007
          <idle>-0       [007] d..2. 100.003499: sched_switch: prev_comm=swapper/7 prev_pid=0 prev_prio=120 prev_state=R ==> next_comm=l22-timed next_pid=4242 next_prio=120
       l22-timed-4242    [007] d..2. 100.003600: sched_switch: prev_comm=l22-timed prev_pid=4242 prev_prio=120 prev_state=R ==> next_comm=python3 next_pid=4240 next_prio=120
         python3-4240    [007] d..2. 100.004400: sched_switch: prev_comm=python3 prev_pid=4240 prev_prio=120 prev_state=S ==> next_comm=l22-timed next_pid=4242 next_prio=120
          <idle>-0       [007] d.h2. 100.005000: sched_wakeup: comm=l22-timed pid=4242 prio=120 target_cpu=007
          <idle>-0       [007] d..2. 100.005000: sched_switch: prev_comm=swapper/7 prev_pid=0 prev_prio=120 prev_state=R ==> next_comm=l22-timed next_pid=4242 next_prio=120
         python3-4241    [003] d..2. 100.006000: sched_migrate_task: comm=l22-unpinned pid=5000 prio=120 orig_cpu=3 dest_cpu=12
         python3-4241    [003] d..2. 100.006000: sched_wakeup: comm=l22-unpinned pid=5000 prio=120 target_cpu=012
          <idle>-0       [012] d..2. 100.006000: sched_switch: prev_comm=swapper/12 prev_pid=0 prev_prio=120 prev_state=R ==> next_comm=l22-unpinned next_pid=5000 next_prio=120
         python3-4241    [003] d..2. 100.007000: sched_wakeup: comm=l22-unpinned pid=5000 prio=120 target_cpu=011
          <idle>-0       [011] d..2. 100.007000: sched_switch: prev_comm=swapper/11 prev_pid=0 prev_prio=120 prev_state=R ==> next_comm=l22-unpinned next_pid=5000 next_prio=120
"""

EXPECTED_AT_500_US = """\
late wakeups of l22-timed and l22-unpinned, run-queue wait at least 500 µs:
| pid | cpu | core type | run-queue wait µs | held the cpu during the wait |
|---|---|---|---|---|
| 4242 | 6 | P-core | 1500 | Web Content:900, kworker/6:1-events:77 |
| 4242 | 7 | P-core | 500 | swapper/7:0 |

tasks that held the cpu during late wakeups:
| task | late wakeups |
|---|---|
| Web Content:900 | 1 |
| kworker/6:1-events:77 | 1 |
| swapper/7:0 | 1 |

2 of 6 wakeups late; their run-queue wait 2000 µs total, 1500 µs max

wakeups and migrations of each traced thread:
| pid | thread | prio | wakeups | landed on, by target_cpu | migrations, orig_cpu to dest_cpu |
|---|---|---|---|---|---|
| 4242 | l22-timed | 120 | 4 | P-core 4 | P-core to P-core 1 |
| 5000 | l22-unpinned | 120 | 2 | E-core 1, P-core 1 | P-core to E-core 1 |
"""


@pytest.fixture
def lesson_topology(tmp_path):
    for name, cpus in (("cpu_core", "0-11"), ("cpu_atom", "12-19")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "cpus").write_text(cpus + "\n")
    return core_types(tmp_path)


class TestTraceReport:
    def test_late_wakeups_their_holders_and_each_threads_placement_match_the_hand_counted_trace(self, lesson_topology):
        assert report(TRACE.splitlines(), lesson_topology, late_us=500) == EXPECTED_AT_500_US

    def test_a_zero_wait_wakeup_is_late_at_a_zero_threshold_and_cpu_12_is_the_first_e_core(self, lesson_topology):
        rows = [line for line in report(TRACE.splitlines(), lesson_topology, late_us=0).splitlines()
                if line.startswith("| 4242 | 7 |") or line.startswith("| 5000 |")][:5]
        assert rows == [
            "| 4242 | 7 | P-core | 500 | swapper/7:0 |",
            "| 4242 | 7 | P-core | 499 | swapper/7:0 |",
            "| 4242 | 7 | P-core | 0 | swapper/7:0 |",
            "| 5000 | 12 | E-core | 0 | swapper/12:0 |",
            "| 5000 | 11 | P-core | 0 | swapper/11:0 |",
        ]


class TestTraceScriptRefuses:
    def test_without_root_it_refuses_naming_root_and_writes_nothing(self, tmp_path):
        out = tmp_path / "trace.txt"
        as_nobody = {"user": NOBODY, "group": NOBODY, "extra_groups": []} if os.geteuid() == 0 else {}
        result = subprocess.run([str(SCRIPT), str(out), "wakeup"], capture_output=True, text=True,
                                env={**os.environ, "TRACEFS": str(tmp_path)}, **as_nobody)
        assert result.returncode != 0
        assert result.stderr == "sched_trace.sh: needs root: enabling sched tracepoints in tracefs is a privileged write\n"
        assert not out.exists()

    @pytest.mark.skipif(os.geteuid() != 0, reason="the tracefs check runs after the root check")
    def test_as_root_without_a_writable_tracefs_instances_dir_it_refuses_naming_the_path(self, tmp_path):
        out = tmp_path / "trace.txt"
        result = subprocess.run([str(SCRIPT), str(out), "wakeup"], capture_output=True, text=True,
                                env={**os.environ, "TRACEFS": str(tmp_path)})
        assert result.returncode != 0
        assert result.stderr == f"sched_trace.sh: tracefs not writable: {tmp_path}/instances\n"
        assert not out.exists()
