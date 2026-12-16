"""Jetson detection in unified-memory-demo.cu, compiled with g++ and fed fake files."""

import subprocess
from pathlib import Path

import pytest

JETSON_DIR = Path(__file__).parent

DRIVER = r"""
#include "jetson-detect.h"
int main(int, char** argv) { return is_jetson(argv[1], argv[2]) ? 0 : 1; }
"""

TEGRA_RELEASE = (
    "# R36 (release), REVISION: 4.3, GCID: 38968081, BOARD: generic, "
    "EABI: aarch64, DATE: Wed Jan  8 01:49:37 UTC 2025\n"
)


@pytest.fixture(scope="session")
def detect_binary(tmp_path_factory):
    build_dir = tmp_path_factory.mktemp("detect")
    source = build_dir / "driver.cpp"
    source.write_text(DRIVER)
    binary = build_dir / "driver"
    subprocess.run(
        ["g++", "-std=c++17", f"-I{JETSON_DIR}", str(source), "-o", str(binary)],
        check=True,
    )
    return binary


def detects_jetson(binary, model_path, release_path):
    return subprocess.run([str(binary), str(model_path), str(release_path)]).returncode == 0


def test_tegra_release_without_device_tree_model_is_jetson(detect_binary, tmp_path):
    release = tmp_path / "nv_tegra_release"
    release.write_text(TEGRA_RELEASE)
    assert detects_jetson(detect_binary, tmp_path / "missing-model", release)


def test_device_tree_model_naming_jetson_is_jetson(detect_binary, tmp_path):
    model = tmp_path / "model"
    model.write_bytes(b"NVIDIA Jetson Orin NX Engineering Reference Developer Kit\x00")
    assert detects_jetson(detect_binary, model, tmp_path / "missing-release")


def test_neither_file_present_is_not_jetson(detect_binary, tmp_path):
    assert not detects_jetson(detect_binary, tmp_path / "missing-model", tmp_path / "missing-release")


def test_unparseable_tegra_release_is_not_jetson(detect_binary, tmp_path):
    release = tmp_path / "nv_tegra_release"
    release.write_text("not a release line\n")
    assert not detects_jetson(detect_binary, tmp_path / "missing-model", release)


def test_desktop_device_tree_model_is_not_jetson(detect_binary, tmp_path):
    model = tmp_path / "model"
    model.write_bytes(b"Raspberry Pi 5\x00")
    assert not detects_jetson(detect_binary, model, tmp_path / "missing-release")
