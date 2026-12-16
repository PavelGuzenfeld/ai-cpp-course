"""Lesson 23 through its CLI and its matrix. Deterministic only: what is recorded,
what is refused, which variables differ, how ranges compare. No timing thresholds."""

import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys

import pytest

import toolchain_ab as ab

HARNESS = pathlib.Path(__file__).resolve().parent / "toolchain_ab.py"
L22 = pathlib.Path(__file__).resolve().parent.parent / "ai-cpp-l22"
sys.path.insert(0, str(L22))
from cpu_topology import core_types  # noqa: E402

ALLOWED = sorted(os.sched_getaffinity(0))
ANY_CPU = str(ALLOWED[-1])


def harness(*args):
    return subprocess.run([sys.executable, str(HARNESS), *args], capture_output=True, text=True)


def loadavg_file(tmp_path, one_minute):
    path = tmp_path / "loadavg"
    path.write_text(f"{one_minute} 0.50 0.40 1/200 4242\n")
    return path


def sequence_benchmark(tmp_path, values):
    """A fake benchmark that prints the next value of a fixed sequence on each run."""
    state = tmp_path / "state"
    state.write_text("0")
    script = tmp_path / "bench.py"
    script.write_text(
        "import pathlib\n"
        f"state = pathlib.Path({str(state)!r})\n"
        "i = int(state.read_text())\n"
        "state.write_text(str(i + 1))\n"
        f"print('copy 1080p, ms', {list(values)!r}[i])\n"
    )
    return script


class TestConfigurationRecord:
    @pytest.mark.skipif(shutil.which("g++") is None, reason="no g++ to build an artifact with")
    def test_config_prints_compiler_python_libc_kernel_and_pinning(self, tmp_path):
        artifact = tmp_path / "artifact"
        source = tmp_path / "artifact.cpp"
        source.write_text("int main() {}\n")
        subprocess.run(["g++", str(source), "-o", str(artifact)], check=True)
        gcc_version = subprocess.run(["g++", "-dumpfullversion"], capture_output=True, text=True).stdout.strip()
        result = harness("config", "--cpu", ANY_CPU, "--artifact", str(artifact))
        assert result.returncode == 0, result.stderr
        lines = dict(line.split(": ", 1) for line in result.stdout.splitlines() if ": " in line)
        assert lines["python"] == platform.python_version()
        assert lines["kernel"] == f"{platform.release()} (the host's: no image changes it)"
        assert lines["libc"] == " ".join(platform.libc_ver())
        assert lines["pinning"].startswith(f"cpu {ANY_CPU} ")
        assert lines["compiler"].startswith("GCC: (") and gcc_version in lines["compiler"]

    def test_the_compiler_comes_from_the_artifact_so_a_file_without_one_says_unknown(self, tmp_path):
        text_file = tmp_path / "not_elf.txt"
        text_file.write_text("no compiler here\n")
        result = harness("config", "--cpu", ANY_CPU, "--artifact", str(text_file))
        assert result.returncode == 0, result.stderr
        assert f"compiler: unknown, no .comment section in {text_file}" in result.stdout

    @pytest.mark.skipif(len(ALLOWED) < 2, reason="this process may use only one cpu, so it cannot be unpinned")
    def test_without_a_cpu_the_record_says_not_pinned(self):
        result = harness("config")
        assert result.returncode == 0, result.stderr
        assert "pinning: not pinned" in result.stdout

    @pytest.mark.skipif(core_types() is None, reason="not a hybrid P/E part: no /sys/devices/cpu_atom")
    def test_pinning_names_the_core_type_of_the_cpu(self):
        types = core_types()
        for kind in ("P", "E"):
            cpus = [c for c in types[kind] if c in ALLOWED]
            if not cpus:
                pytest.skip(f"no {kind}-core in this process's affinity mask")
            out = harness("config", "--cpu", str(cpus[0])).stdout
            assert f"pinning: cpu {cpus[0]} ({kind}-core)" in out


class TestLoadGate:
    def test_load_just_above_the_limit_refuses_and_never_starts_the_benchmark(self, tmp_path):
        bench = sequence_benchmark(tmp_path, [1.0] * 6)
        result = harness("run", "--cpu", ANY_CPU, "--loadavg", str(loadavg_file(tmp_path, "1.01")),
                         "--metric", "copy 1080p, ms", "--", sys.executable, str(bench))
        assert result.returncode != 0
        assert "refused: 1-minute load average 1.01 is above 1.00" in result.stderr
        assert (tmp_path / "state").read_text() == "0"

    def test_load_exactly_at_the_limit_runs(self, tmp_path):
        bench = sequence_benchmark(tmp_path, [1.0] * 6)
        result = harness("run", "--cpu", ANY_CPU, "--loadavg", str(loadavg_file(tmp_path, "1.00")),
                         "--metric", "copy 1080p, ms", "--", sys.executable, str(bench))
        assert result.returncode == 0, result.stderr
        assert "load: 1.00 before" in result.stdout

    @pytest.mark.skipif(len(ALLOWED) < 2, reason="this process may use only one cpu, so it cannot be unpinned")
    def test_an_unpinned_run_is_refused(self, tmp_path):
        bench = sequence_benchmark(tmp_path, [1.0] * 6)
        result = harness("run", "--loadavg", str(loadavg_file(tmp_path, "0.10")),
                         "--metric", "copy 1080p, ms", "--", sys.executable, str(bench))
        assert result.returncode != 0
        assert "refused: not pinned" in result.stderr


class TestRunRecordsSamples:
    def test_warmup_is_discarded_and_the_rest_give_median_and_range(self, tmp_path):
        bench = sequence_benchmark(tmp_path, [50.0, 1.0, 4.0, 2.0, 3.0, 9.0])
        out = tmp_path / "results.json"
        result = harness("run", "--cpu", ANY_CPU, "--loadavg", str(loadavg_file(tmp_path, "0.20")),
                         "--label", "new", "--out", str(out), "--repeats", "5", "--warmup", "1",
                         "--metric", "copy 1080p, ms", "--", sys.executable, str(bench))
        assert result.returncode == 0, result.stderr
        assert "| copy 1080p, ms | 3.00 | 1.00-9.00 | 5 |" in result.stdout
        record = json.loads(out.read_text())[0]
        assert record["label"] == "new"
        assert record["metrics"] == {"copy 1080p, ms": [1.0, 4.0, 2.0, 3.0, 9.0]}
        assert record["config"]["kernel"] == platform.release()

    def test_a_second_run_appends_its_record_instead_of_replacing_the_first(self, tmp_path):
        bench = sequence_benchmark(tmp_path, [1.0, 2.0, 3.0, 4.0])
        out = tmp_path / "results.json"
        for label in ("old", "old again"):
            result = harness("run", "--cpu", ANY_CPU, "--loadavg", str(loadavg_file(tmp_path, "0.20")),
                             "--label", label, "--out", str(out), "--repeats", "1", "--warmup", "1",
                             "--metric", "copy 1080p, ms", "--", sys.executable, str(bench))
            assert result.returncode == 0, result.stderr
        records = json.loads(out.read_text())
        assert [(r["label"], r["metrics"]["copy 1080p, ms"]) for r in records] == [("old", [2.0]), ("old again", [4.0])]

    def test_a_metric_missing_from_the_output_fails_and_names_it(self, tmp_path):
        bench = sequence_benchmark(tmp_path, [1.0] * 6)
        result = harness("run", "--cpu", ANY_CPU, "--loadavg", str(loadavg_file(tmp_path, "0.20")),
                         "--metric", "pipe round trip, 1 B", "--", sys.executable, str(bench))
        assert result.returncode != 0
        assert "no line starting with 'pipe round trip, 1 B'" in result.stderr

    def test_the_value_is_the_last_number_on_the_metric_line(self):
        assert ab.metric_value("total = 1.2e+08  time_per_iter = 0.44 ns", "total") == 0.44
        assert ab.metric_value("malloc+free+fault, 1 MiB        630.8", "malloc+free+fault, 1 MiB") == 630.8


class TestOneVariableMatrix:
    def test_the_matrix_lists_every_variable(self):
        out = harness("matrix").stdout
        for variable in ab.VARIABLES:
            assert f"| {variable} |" in out
        assert set(ab.VARIABLES) == {"compiler", "flags", "python", "libc", "kernel", "core"}

    def test_the_kernel_cannot_vary_because_every_container_runs_on_the_host_kernel(self):
        out = harness("matrix").stdout
        assert "| kernel | cannot vary here: both images run on the host kernel |" in out

    def test_python_is_not_isolated_because_each_image_has_exactly_one(self):
        out = harness("matrix").stdout
        assert "| python | not isolated: moves only with the image |" in out

    def test_the_tickets_upgrade_changes_compiler_python_and_libc_at_once(self):
        old = ab.Build("u2204", "u2204", "g++-13", "lesson", "P", "module")
        new = ab.Build("full-run", "full-run", "g++-16", "lesson", "P", "module")
        assert ab.differing(old, new) == ["compiler", "python", "libc"]

    def test_an_old_binary_run_in_the_new_image_changes_only_libc(self):
        old = ab.Build("u2204", "u2204", "g++-13", "-O2", "P", "binary")
        swapped = ab.Build("u2204", "full-run", "g++-13", "-O2", "P", "binary")
        assert ab.differing(old, swapped) == ["libc"]

    def test_a_module_cannot_be_run_in_an_image_it_was_not_built_in(self):
        with pytest.raises(ValueError, match="built against python 3.10"):
            ab.Build("u2204", "full-run", "g++-13", "lesson", "P", "module")

    def test_a_compiler_the_build_image_lacks_is_refused(self):
        with pytest.raises(ValueError, match="g\\+\\+-16 is not in u2204"):
            ab.Build("u2204", "u2204", "g++-16", "-O2", "P", "binary")

    def test_every_comparison_differs_in_exactly_the_variable_it_claims_to_vary(self):
        for name, a, b, varies in ab.COMPARISONS:
            if varies is None:
                assert len(ab.differing(a, b)) > 1, name
            else:
                assert ab.differing(a, b) == [varies], name


class TestReportRanges:
    def test_median_of_an_odd_count_is_the_middle_sample(self):
        assert ab.summary([9.0, 1.0, 3.0]) == (3.0, 1.0, 9.0)

    def test_median_of_an_even_count_is_the_mean_of_the_middle_two(self):
        assert ab.summary([4.0, 1.0, 2.0, 3.0]) == (2.5, 1.0, 4.0)

    def test_ranges_that_touch_are_not_distinguishable(self):
        assert ab.verdict([1.0, 2.0], [2.0, 3.0]) == "not distinguishable"

    def test_ranges_that_overlap_are_not_distinguishable(self):
        assert ab.verdict([1.0, 2.5], [2.0, 3.0]) == "not distinguishable"

    def test_disjoint_ranges_name_the_direction(self):
        assert ab.verdict([1.0, 2.0], [2.1, 3.0]) == "slower"
        assert ab.verdict([2.1, 3.0], [1.0, 2.0]) == "faster"

    def test_report_compares_each_label_with_the_first_and_names_what_differs(self, tmp_path):
        base = {"python": "3.14.4", "libc": "glibc 2.43", "kernel": "7.0.0", "flags": "-O2", "core": "P-core"}
        records = [
            {"label": "g++-15", "config": {**base, "compiler": "GCC 15"}, "metrics": {"m": [1.0, 2.0, 3.0]}},
            {"label": "g++-16", "config": {**base, "compiler": "GCC 16"}, "metrics": {"m": [2.5, 3.5, 4.5]}},
            {"label": "-O3", "config": {**base, "compiler": "GCC 15", "flags": "-O3"}, "metrics": {"m": [5.0, 6.0, 7.0]}},
        ]
        path = tmp_path / "r.json"
        path.write_text(json.dumps(records))
        out = harness("report", str(path)).stdout
        assert "| m | g++-16 | 3.50 | 2.50-4.50 | +75.0% | not distinguishable | compiler |" in out
        assert "| m | -O3 | 6.00 | 5.00-7.00 | +200.0% | slower | flags |" in out

    def test_a_named_baseline_replaces_the_first_label(self, tmp_path):
        records = [
            {"label": "old", "config": {"compiler": "GCC 13"}, "metrics": {"m": [4.0]}},
            {"label": "new", "config": {"compiler": "GCC 16"}, "metrics": {"m": [2.0]}},
        ]
        path = tmp_path / "r.json"
        path.write_text(json.dumps(records))
        out = harness("report", "--baseline", "new", str(path)).stdout
        assert "| m | new | 2.00 | 2.00-2.00 | baseline |" in out
        assert "| m | old | 4.00 | 4.00-4.00 | +100.0% | slower | compiler |" in out
