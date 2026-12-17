import shutil
import subprocess
from pathlib import Path

import pytest

LESSON = Path(__file__).parent
SOURCE = LESSON / "memtype_sweep.cu"
GROUPS = {"rate", "async", "roundtrip", "read"}


def _gpu_present():
    if shutil.which("nvidia-smi") is None:
        return False
    return subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0


def test_source_is_listed_in_readme():
    assert "[memtype_sweep.cu](memtype_sweep.cu)" in (LESSON / "README.md").read_text()


@pytest.mark.parametrize(
    "api", ["cudaHostAlloc", "cudaHostRegister", "cudaMallocManaged", "cudaMalloc(", "malloc("]
)
def test_source_uses_each_allocation_kind(api):
    assert api in SOURCE.read_text()


@pytest.mark.skipif(
    shutil.which("nvcc") is None or not _gpu_present(), reason="needs nvcc and a GPU"
)
def test_sweep_prints_every_measurement_group(tmp_path):
    binary = tmp_path / "memtype_sweep"
    subprocess.run(["nvcc", "-O2", "-o", str(binary), str(SOURCE)], check=True)
    out = subprocess.run([str(binary), "--quick"], capture_output=True, text=True, check=True)
    seen = {line.split()[0] for line in out.stdout.splitlines() if line.strip()}
    assert GROUPS <= seen
