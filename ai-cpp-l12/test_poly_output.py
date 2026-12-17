import re
import shutil
import subprocess
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parent / "polynomial_flags.cpp"
PER_ITER_LINE = re.compile(r"time_per_iter = (\d+)\.(\d+) ns")


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
def test_time_per_iter_prints_three_decimals_so_043_and_044_differ(tmp_path):
    binary = tmp_path / "poly"
    subprocess.run(["g++", "-O2", "-std=c++23", str(SOURCE), "-o", str(binary)], check=True)
    output = subprocess.run([str(binary)], check=True, capture_output=True, text=True).stdout
    match = PER_ITER_LINE.search(output)
    assert match is not None
    assert len(match.group(2)) == 3
