"""Lesson 24 DLA placement through its CLI. Hand-written layer-info JSON and build logs shaped like trtexec's: no board, no GPU."""

import json
import subprocess
import sys
from pathlib import Path

LESSON = Path(__file__).resolve().parent
TOOL = LESSON / "dla_placement.py"

FALLBACK = "[W] [TRT] Layer '{name}' ({kind}): Unsupported on DLA. Switching this layer's device type to GPU.\n"
UNRELATED_WARNING = "[W] [TRT] Layer 'x' (CONV): Unsupported on DLA. Layer kept on DLA.\n"


def layer_info(*layer_types):
    layers = [{"Name": f"layer{i}", "LayerType": kind, "Inputs": [], "Outputs": []} for i, kind in enumerate(layer_types)]
    return json.dumps({"Layers": layers, "Bindings": ["data", "resnetv17_dense0_fwd"]})


def build_log(fallbacks):
    lines = ["[I] [TRT] Detected 1 inputs and 1 output network tensors.\n", UNRELATED_WARNING]
    lines += [FALLBACK.format(name=f"op{i}", kind="REDUCE") for i in range(fallbacks)]
    return "".join(lines)


def run_tool(tmp_path, layers_text, log_text=None):
    layers = tmp_path / "layers.json"
    layers.write_text(layers_text)
    args = [str(layers)]
    if log_text is not None:
        log = tmp_path / "build.log"
        log.write_text(log_text)
        args.append(str(log))
    return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True)


def test_layer_info_is_reduced_to_dla_subgraphs_and_gpu_layers_ignoring_reformat_and_noop(tmp_path):
    info = layer_info("DLA", "CaskPooling", "Reformat", "Reformat", "Reformat", "NoOp", "NoOp", "DLA")
    result = run_tool(tmp_path, info)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == (
        "ResNet50 DLA engine placement: DLA 2 fused subgraphs, GPU 1 layers (Reformat and NoOp not counted)"
    )


def test_fallback_warnings_in_the_build_log_are_counted_next_to_the_placement(tmp_path):
    result = run_tool(tmp_path, layer_info("DLA", "CaskPooling"), build_log(fallbacks=9))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("; build log: 9 layers switched to GPU")


def test_build_log_with_no_fallback_warnings_reports_zero_switched(tmp_path):
    result = run_tool(tmp_path, layer_info("DLA"), build_log(fallbacks=0))
    assert result.stdout.strip().endswith("; build log: 0 layers switched to GPU")


def test_engine_with_no_dla_subgraph_reports_zero_dla(tmp_path):
    result = run_tool(tmp_path, layer_info("CaskConvolution", "CaskPooling"))
    assert "DLA 0 fused subgraphs, GPU 2 layers" in result.stdout


def test_layer_info_without_layers_is_rejected_not_reported_as_zero(tmp_path):
    result = run_tool(tmp_path, layer_info("Reformat", "NoOp"))
    assert result.returncode == 1
    assert "no placement entries" in result.stderr


def test_layer_info_that_is_not_json_is_rejected(tmp_path):
    result = run_tool(tmp_path, "not json")
    assert result.returncode == 1
    assert "layers.json" in result.stderr


def test_missing_layer_info_is_rejected_with_its_name(tmp_path):
    result = subprocess.run([sys.executable, str(TOOL), str(tmp_path / "absent.json")], capture_output=True, text=True)
    assert result.returncode == 1
    assert "absent.json" in result.stderr
