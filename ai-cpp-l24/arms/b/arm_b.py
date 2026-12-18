"""Arm B: arm A's three processes with P1 and P2 on FP16 TensorRT engines. See the lesson README."""

import sys
import time
from pathlib import Path

ARM_A_DIR = Path(__file__).resolve().parents[1] / "a"
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ARM_A_DIR)]

import arm_a
import engines
import pipelines as stock


def backend(seams, clock=time.monotonic, sleep=time.sleep):
    return arm_a.Backend(stock.open_capture, engines.make_build_pipeline(seams), clock, sleep)


def main(argv, seams=engines.TENSORRT, out=sys.stdout):
    return arm_a.main(argv, backend(seams), out)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
