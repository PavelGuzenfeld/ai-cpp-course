"""Lesson 24 DLA placement through its CLI. Synthetic TensorRT build logs only: no board, no GPU."""

import subprocess
import sys
from pathlib import Path

LESSON = Path(__file__).resolve().parent
TOOL = LESSON / "dla_placement.py"

NOISE = "[I] [TRT] Detected 1 inputs and 1 output network tensors.\n"


def build_log(dla_entries, gpu_entries):
    lines = [NOISE, "[I] [TRT] ---------- Layers Running on DLA ----------\n"]
    lines += [f"[I] [TRT] [DlaLayer] {{ForeignNode[block{i}]}}\n" for i in range(dla_entries)]
    lines.append("[I] [TRT] ---------- Layers Running on GPU ----------\n")
    lines += [f"[I] [TRT] [GpuLayer] fallback{i}\n" for i in range(gpu_entries)]
    return "".join(lines)


def run_tool(tmp_path, text):
    path = tmp_path / "build.log"
    path.write_text(text)
    return subprocess.run([sys.executable, str(TOOL), str(path)], capture_output=True, text=True)


def test_build_log_is_reduced_to_dla_and_gpu_entry_counts(tmp_path):
    result = run_tool(tmp_path, build_log(dla_entries=2, gpu_entries=3))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ResNet50 DLA engine placement: DLA 2, GPU 3"


def test_engine_that_fell_back_entirely_reports_zero_dla(tmp_path):
    result = run_tool(tmp_path, build_log(dla_entries=0, gpu_entries=4))
    assert result.stdout.strip() == "ResNet50 DLA engine placement: DLA 0, GPU 4"


def test_log_without_placement_lines_is_rejected_not_reported_as_zero(tmp_path):
    result = run_tool(tmp_path, NOISE)
    assert result.returncode == 1
    assert "no layer placement" in result.stderr


def test_missing_log_is_rejected_with_its_name(tmp_path):
    result = subprocess.run([sys.executable, str(TOOL), str(tmp_path / "absent.log")], capture_output=True, text=True)
    assert result.returncode == 1
    assert "absent.log" in result.stderr
