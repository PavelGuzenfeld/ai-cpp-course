"""Lesson 25 through its CLI. Static checks on fixture files; no board, no timing."""

import pathlib
import subprocess
import sys

import pytest

CHECK = pathlib.Path(__file__).resolve().parent / "deploy_check.py"
SLIM_FORBIDDEN = ["gcc", "g++", "cc", "ninja", "gdb", "valgrind"]
SLIM_REQUIRED = ["libnvinfer.so.10", "libcublasLt.so.12", "libcudart.so.12"]


def check(*args):
    return subprocess.run([sys.executable, str(CHECK), *args], capture_output=True, text=True)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def release(tmp_path, first_line):
    return write(tmp_path / "nv_tegra_release", first_line + "\n")


def dockerfile(tmp_path, body):
    return write(tmp_path / "Dockerfile", body)


GOOD_DOCKERFILE = (
    "FROM dustynv/l4t-pytorch:r36.4.0\n"
    "ENV PIP_INDEX_URL=https://pypi.org/simple\n"
    "RUN cmake --build build --parallel 4\n"
)


def slim_root(tmp_path, present_libs=SLIM_REQUIRED, present_tools=()):
    root = tmp_path / "rootfs"
    for lib in present_libs:
        write(root / "usr/lib/aarch64-linux-gnu" / lib, "")
    for tool in present_tools:
        write(root / "usr/bin" / tool, "")
    return root


@pytest.mark.parametrize(
    "line,expected",
    [("# R36 (release), REVISION: 4.3", "jetpack6"), ("# R35 (release), REVISION: 2.1", "jetpack5")],
)
def test_release_line_names_the_jetpack_generation(tmp_path, line, expected):
    result = check("release", str(release(tmp_path, line)))
    assert (result.returncode, result.stdout.strip()) == (0, expected)


@pytest.mark.parametrize("line", ["# R37 (release), REVISION: 0.0", "garbage", ""])
def test_release_line_other_than_r35_or_r36_fails(tmp_path, line):
    assert check("release", str(release(tmp_path, line))).returncode == 1


def test_missing_release_file_fails(tmp_path):
    assert check("release", str(tmp_path / "absent")).returncode == 1


def test_dockerfile_matching_the_release_passes(tmp_path):
    rel = release(tmp_path, "# R36 (release), REVISION: 4.3")
    result = check("dockerfile", str(dockerfile(tmp_path, GOOD_DOCKERFILE)), "--release", str(rel))
    assert result.returncode == 0


def test_dockerfile_base_for_the_wrong_release_fails(tmp_path):
    rel = release(tmp_path, "# R35 (release), REVISION: 2.1")
    result = check("dockerfile", str(dockerfile(tmp_path, GOOD_DOCKERFILE)), "--release", str(rel))
    assert (result.returncode, "base r36 does not match release r35" in result.stdout) == (1, True)


def test_dustynv_base_without_pip_index_fails(tmp_path):
    rel = release(tmp_path, "# R36 (release), REVISION: 4.3")
    body = "FROM dustynv/l4t-pytorch:r36.4.0\nRUN cmake --build build --parallel 4\n"
    result = check("dockerfile", str(dockerfile(tmp_path, body)), "--release", str(rel))
    assert (result.returncode, "PIP_INDEX_URL" in result.stdout) == (1, True)


@pytest.mark.parametrize(
    "build_line,passes",
    [
        ("RUN cmake --build build --parallel 4", True),
        ("RUN make -j4", True),
        ("RUN make -j 5", False),
        ("RUN make -j$(nproc)", False),
        ("ENV MAX_JOBS=8", False),
        ("ENV MAX_JOBS=2", True),
    ],
)
def test_parallel_compile_jobs_are_capped_at_four(tmp_path, build_line, passes):
    rel = release(tmp_path, "# R36 (release), REVISION: 4.3")
    body = "FROM dustynv/l4t-pytorch:r36.4.0\nENV PIP_INDEX_URL=https://pypi.org/simple\n" + build_line + "\n"
    result = check("dockerfile", str(dockerfile(tmp_path, body)), "--release", str(rel))
    assert (result.returncode == 0) is passes


def test_slim_root_with_runtime_libs_and_no_toolchain_passes(tmp_path):
    assert check("slim", str(slim_root(tmp_path))).returncode == 0


@pytest.mark.parametrize("tool", SLIM_FORBIDDEN)
def test_slim_root_shipping_a_build_tool_fails(tmp_path, tool):
    result = check("slim", str(slim_root(tmp_path, present_tools=[tool])))
    assert (result.returncode, f"forbidden: {tool}" in result.stdout) == (1, True)


@pytest.mark.parametrize("missing", SLIM_REQUIRED)
def test_slim_root_missing_a_runtime_lib_fails(tmp_path, missing):
    libs = [lib for lib in SLIM_REQUIRED if lib != missing]
    result = check("slim", str(slim_root(tmp_path, present_libs=libs)))
    assert (result.returncode, f"missing: {missing}" in result.stdout) == (1, True)


@pytest.mark.parametrize("gcc,passes", [("13", True), ("14", False), ("11", True)])
def test_nvcc_12_6_accepts_host_gcc_up_to_13(gcc, passes):
    assert (check("host-compiler", "--nvcc", "12.6", "--gcc", gcc).returncode == 0) is passes


def test_unknown_nvcc_version_fails():
    assert check("host-compiler", "--nvcc", "99.0", "--gcc", "11").returncode == 1
