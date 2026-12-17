import shutil
import subprocess
from pathlib import Path

import pytest

SOURCE = Path(__file__).with_name("tile_benchmark.cpp")
TILE_COUNTS = [1, 2, 4, 8, 16, 64, 256]
COLUMNS = ["tiles", "per_core_bytes", "ms_per_frame"]

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    out = tmp_path_factory.mktemp("tile") / "tile_benchmark"
    subprocess.run(
        ["g++", "-O2", "-std=c++20", "-pthread", str(SOURCE), "-o", str(out)],
        check=True,
    )
    return out


def test_prints_one_row_per_tile_count_with_stated_columns(binary):
    frame_bytes, cores, frames = 1048576, 2, 3
    run = subprocess.run(
        [str(binary), str(frame_bytes), str(cores), str(frames)],
        capture_output=True, text=True, check=True, timeout=120,
    )
    rows = [line.split() for line in run.stdout.strip().splitlines()]
    assert rows[0] == COLUMNS
    assert [int(r[0]) for r in rows[1:]] == TILE_COUNTS
    assert [int(r[1]) for r in rows[1:]] == [
        frame_bytes // (cores * t) for t in TILE_COUNTS
    ]
    assert all(float(r[2]) > 0 for r in rows[1:])
