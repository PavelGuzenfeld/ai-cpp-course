"""Lesson 24 full-run board script off the board: guards, arm order and failure isolation on fake arms, plus the README results contract."""

import glob
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from test_arm_table import repeat_log

LESSON = Path(__file__).resolve().parent
SCRIPT = LESSON / "full_runs_board.sh"
STAGE_BENCH = LESSON / "stage_bench.sh"
README = LESSON / "README.md"
ARMS = ("a", "b", "c", "d")
LAYER_INFO = '{"Layers": [{"Name": "fused", "LayerType": "DLA"}, {"Name": "pool", "LayerType": "CaskPooling"}, {"Name": "r", "LayerType": "Reformat"}]}'
INPUTS = ("CLIP", "YOLO_ONNX", "RESNET_ONNX", "YOLO_WEIGHTS", "RESNET_WEIGHTS")
WINDOW = 'touch -d @1000 "$5/window_start"\ntouch -d @1001 "$5/window_end"\n'
ARM_OUTPUT = (
    'for ms in 1 2 3 4; do echo "frame pipeline=P1 latency_ms=$ms"; done\n'
    "echo frames_in count=4\n"
    "echo bytes_copied total=400\n"
    "echo drops pipeline=P1 count=DROPS\n"
)


def executable(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(0o755)


def bench_arm_body(name, order, drops=0, exit_code=0, extra=""):
    return f'echo {name} >>{order}\n{extra}' + WINDOW + ARM_OUTPUT.replace("DROPS", str(drops)) + f"exit {exit_code}\n"


def board_arm_body(name, order, tmp_path, exit_code=0):
    logs = ""
    for mode in ("capacity", "realtime"):
        log = tmp_path / f"{name}-{mode}.log"
        log.write_text(repeat_log(arm=name, mode=mode))
        logs += f'cp {log} "$LOG_COPY_DIR/{name}-{mode}.log"\n'
    return f"echo {name} >>{order}\n{logs}exit {exit_code}\n"


class Rig:
    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.order = tmp_path / "order"
        self.loadavg = tmp_path / "loadavg"
        self.loadavg.write_text("0.50 0.50 0.50 1/100 1234\n")
        for name in INPUTS:
            (tmp_path / name).write_bytes(b"x")
        (tmp_path / "stat").write_text("cpu 0 0 0 1000000 0 0 0 0 0 0\n")
        self.arms = tmp_path / "arms"
        for name in ("a", "b"):
            executable(self.arms / name / "run", bench_arm_body(name, self.order))
        (self.arms / "a" / "requirements.txt").write_text("torch==2.8.0\ntorchvision==0.23.0\nultralytics==8.4.244\nnumpy==1.26.4\n")
        for name in ("c", "d"):
            executable(tmp_path / f"arm_{name}_board.sh", board_arm_body(name, self.order, tmp_path))
        executable(
            tmp_path / "stage_bench.sh",
            f'echo engines >>{self.order}\necho e >"$WORK/yolov8_gpu.engine"\necho e >"$WORK/resnet50_dla.engine"\necho e >"$WORK/resnet50_gpu.engine"\n'
            f"echo '{LAYER_INFO}' >\"$WORK/resnet50_dla.layers.json\"\n"
            "echo \"[W] [TRT] Layer 'pool' (REDUCE): Unsupported on DLA. Switching this layer's device type to GPU.\" >\"$WORK/resnet50_dla.build.log\"\n",
        )
        executable(
            tmp_path / "bin" / "python3",
            f'case "$1" in\n*.py) exec {sys.executable} "$@" ;;\n*) echo "python3 $*" >>{tmp_path}/python.calls ;;\nesac\n',
        )

    def arm_run(self, name, body):
        executable(self.arms / name / "run", body)

    def board_script(self, name, body):
        executable(self.tmp_path / f"arm_{name}_board.sh", body)

    def run(self, **overrides):
        env = {
            "PATH": f"{self.tmp_path / 'bin'}:/usr/bin:/bin", "LOADAVG": str(self.loadavg), "MAX_LOAD": "100000",
            "QUIET_WAIT_S": "0", "POLL_S": "0", "REPEATS": "1", "WARMUP_S": "0", "MEASURE_S": "1",
            "WINDOW_WAIT_S": "5", "CLK_TCK": "100", "PROC_STAT": str(self.tmp_path / "stat"),
            "ARMS_DIR": str(self.arms), "ARM_C_BOARD": str(self.tmp_path / "arm_c_board.sh"),
            "ARM_D_BOARD": str(self.tmp_path / "arm_d_board.sh"), "STAGE_BENCH": str(self.tmp_path / "stage_bench.sh"),
        } | {name: str(self.tmp_path / name) for name in INPUTS} | overrides
        env = {key: value for key, value in env.items() if value is not None}
        return subprocess.run([str(SCRIPT)], env=env, capture_output=True, text=True)

    def arms_run(self):
        if not self.order.exists():
            return []
        return self.order.read_text().split()


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def test_script_is_executable():
    assert SCRIPT.stat().st_mode & stat.S_IXUSR


def test_refuses_to_start_at_a_load_of_one_and_runs_nothing(rig):
    rig.loadavg.write_text("1.00 0.50 0.50 1/100 1234\n")
    result = rig.run(MAX_LOAD=None)
    assert result.returncode != 0
    assert "load 1.00 is not below 1.0" in result.stderr
    assert rig.arms_run() == []


def test_passes_the_load_check_just_below_one(rig):
    rig.loadavg.write_text("0.99 0.50 0.50 1/100 1234\n")
    result = rig.run(MAX_LOAD=None)
    assert "is not below" not in result.stderr


@pytest.mark.parametrize("name", INPUTS)
def test_names_a_missing_input_before_building_anything(rig, name):
    result = rig.run(**{name: "/no/such/input"})
    assert result.returncode != 0
    assert "missing: test -s /no/such/input" in result.stderr
    assert rig.arms_run() == []


@pytest.mark.parametrize("name", INPUTS)
def test_names_an_unset_input(rig, name):
    result = rig.run(**{name: None})
    assert result.returncode != 0
    assert name in result.stderr
    assert rig.arms_run() == []


def test_builds_the_engines_once_then_runs_arms_one_at_a_time_in_order(rig):
    result = rig.run()
    assert result.returncode == 0, result.stderr
    assert rig.arms_run() == ["engines", "a", "a", "b", "b", "c", "d"]


def test_prints_all_four_arms_in_both_modes_in_one_table(rig):
    result = rig.run()
    assert result.stdout.count("### capacity") == 1
    assert result.stdout.count("### realtime") == 1
    for mode in ("capacity", "realtime"):
        section = result.stdout.split(f"### {mode}")[1].split("###")[0]
        assert [line.split("|")[1].strip() for line in section.splitlines() if "| all |" in line] == list(ARMS)


def test_prints_the_dla_placement_of_the_built_engine_after_the_arm_table(rig):
    result = rig.run()
    assert result.returncode == 0, result.stderr
    placement = "ResNet50 DLA engine placement: DLA 1 fused subgraphs, GPU 1 layers"
    assert result.stdout.index("### realtime") < result.stdout.index(placement)
    assert "build log: 1 layers switched to GPU" in result.stdout


def test_layer_info_without_placement_entries_is_reported_and_fails_the_run(rig):
    executable(
        rig.tmp_path / "stage_bench.sh",
        'echo e >"$WORK/yolov8_gpu.engine"\necho e >"$WORK/resnet50_dla.engine"\necho e >"$WORK/resnet50_gpu.engine"\necho \'{"Layers": []}\' >"$WORK/resnet50_dla.layers.json"\ntouch "$WORK/resnet50_dla.build.log"\n',
    )
    result = rig.run()
    assert result.returncode != 0
    assert "no placement entries" in result.stderr


def test_failing_arm_does_not_stop_later_arms_and_is_reported(rig):
    rig.arm_run("b", bench_arm_body("b", rig.order, exit_code=1))
    result = rig.run()
    assert result.returncode != 0
    assert rig.arms_run()[-2:] == ["c", "d"]
    assert "| b | all | not run |" in result.stdout
    assert "== b capacity arm.1" in result.stdout


def test_failing_board_arm_does_not_stop_arm_d_and_is_reported(rig):
    rig.board_script("c", board_arm_body("c", rig.order, rig.tmp_path, exit_code=1))
    result = rig.run()
    assert result.returncode != 0
    assert rig.arms_run()[-2:] == ["c", "d"]
    assert "arm c failed" in result.stderr


def test_stops_and_says_so_when_the_load_does_not_drop_between_arms(rig):
    busy = f'echo "500000.00 0.50 0.50 1/100 1234" >{rig.loadavg}\n'
    rig.arm_run("a", bench_arm_body("a", rig.order, extra=busy))
    result = rig.run()
    assert result.returncode != 0
    assert "load 500000.00 did not drop below 100000" in result.stderr
    assert "arm b" in result.stderr
    assert "b" not in rig.arms_run()


def test_engine_build_failure_skips_the_engine_arms_but_arm_a_still_runs(rig):
    executable(rig.tmp_path / "stage_bench.sh", "exit 1\n")
    result = rig.run()
    assert result.returncode != 0
    assert rig.arms_run() == ["a", "a"]
    for name in ("b", "c", "d"):
        assert f"arm {name} skipped: engines not built" in result.stderr


def test_a_log_the_table_rejects_is_named_and_left_out_of_the_table(rig):
    rig.arm_run("a", bench_arm_body("a", rig.order, drops=3))
    result = rig.run()
    assert result.returncode != 0
    assert "arm_table rejected a capacity" in result.stderr
    assert "| a | all |" not in result.stdout.split("### realtime")[0]
    assert "| b | all |" in result.stdout


def test_removes_its_scratch_directory_on_exit(rig):
    before = set(glob.glob("/tmp/l24-full.*"))
    rig.run()
    assert set(glob.glob("/tmp/l24-full.*")) == before


def test_installs_arm_a_and_b_dependencies_into_scratch_only_with_the_system_opencv_kept(rig):
    rig.run()
    calls = (rig.tmp_path / "python.calls").read_text()
    assert "--no-deps" in calls
    assert "--target" in calls
    assert "torch==2.8.0" in calls
    assert "opencv" not in calls


def test_engines_only_builds_the_three_engines_and_times_nothing(tmp_path):
    trace = tmp_path / "trace"
    executable(
        tmp_path / "trtexec",
        f'echo "$@" >>{trace}\nfor a in "$@"; do case $a in --saveEngine=*) echo e >"${{a#*=}}" ;; esac; done\n',
    )
    for name in ("yolo.onnx", "resnet.onnx"):
        (tmp_path / name).write_bytes(b"x")
    work = tmp_path / "work"
    work.mkdir()
    env = {
        "PATH": "/usr/bin:/bin", "WORK": str(work), "TRTEXEC": str(tmp_path / "trtexec"), "ENGINES_ONLY": "1",
        "YOLO_ONNX": str(tmp_path / "yolo.onnx"), "RESNET_ONNX": str(tmp_path / "resnet.onnx"), "MAX_LOAD": "100000",
    }
    result = subprocess.run([str(STAGE_BENCH)], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in work.glob("*.engine")) == ["resnet50_dla.engine", "resnet50_gpu.engine", "yolov8_gpu.engine"]
    assert "--loadEngine" not in trace.read_text()
    dla_build = next(line for line in trace.read_text().splitlines() if "--useDLACore=0" in line)
    assert "--profilingVerbosity=detailed" in dla_build
    assert f"--exportLayerInfo={work}/resnet50_dla.layers.json" in dla_build
    assert trace.read_text().count("--exportLayerInfo") == 1


def test_p3_convert_reaches_the_arm_c_board_script_untouched_and_is_not_set_by_default(rig):
    record = f'echo "[${{P3_CONVERT-unset}}]" >>{rig.tmp_path}/p3\n'
    rig.board_script("c", record + board_arm_body("c", rig.order, rig.tmp_path))
    rig.run()
    rig.run(P3_CONVERT="compute_gpu")
    assert (rig.tmp_path / "p3").read_text().split() == ["[unset]", "[compute_gpu]"]


def results_section():
    return README.read_text().split("\n## Results\n", 1)[1].split("\n## ", 1)[0]


@pytest.mark.parametrize("mode", ["Capacity", "Real-time"])
def test_readme_results_has_a_row_for_every_arm_in_each_mode(mode):
    section = results_section().split(f"### {mode}\n", 1)[1].split("\n### ", 1)[0]
    assert [line.split("|")[1].strip() for line in section.splitlines() if re.match(r"\| [a-d] \| all \|", line)] == list(ARMS)


@pytest.mark.parametrize("heading", ["A to B", "B to D", "B to C"])
def test_readme_results_has_a_reading_section(heading):
    assert f"\n### {heading}" in results_section()


def test_readme_results_names_what_was_not_verified():
    line = next(line for line in results_section().splitlines() if line.startswith("Not verified:"))
    for item in ("DeepStream hand-tuning", "INT8", "power mode and clocks", "accuracy", "one clip"):
        assert item in line


def test_arm_d_is_given_the_gpu_resnet_engine_next_to_the_dla_one_and_the_placement_choice(rig):
    seen = rig.tmp_path / "arm_d.env"
    rig.board_script(
        "d",
        f'echo "$RESNET_ENGINE $RESNET_GPU_ENGINE $D_PLACEMENT_P2" >{seen}\n' + board_arm_body("d", rig.order, rig.tmp_path),
    )
    result = rig.run(D_PLACEMENT_P2="gpu")
    assert result.returncode == 0, result.stderr
    dla_engine, gpu_engine, placement = seen.read_text().split()
    assert dla_engine.endswith("/engines/resnet50_dla.engine") and gpu_engine.endswith("/engines/resnet50_gpu.engine")
    assert placement == "gpu"
