# Lesson 25: Jetson Deployment Checklist

## Goal

A Jetson deploy fails on the platform stack before it fails on your code:
the JetPack release, the compiler, the base image, what ships in the runtime
image, and how you time it. This lesson is a checklist, plus one script,
`deploy_check.py`, that checks the parts that are plain files and text. It
needs no board.

L9 covers packaging but not JetPack. L23 changes one variable at a time but
not the platform stack. This lesson pins the stack.

## Source data

The numbers below are the source data of ticket
[#300](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/issues/300), taken from
a talk on an Orin NX 16GB class board, JetPack 6.2 unless noted. They were
not re-measured for this lesson. The JetPack 5.1 column is coarse on purpose
and the JetPack 7 column was checked for the talk only.

| | JetPack 5.1 | JetPack 6.2 | JetPack 7 |
|---|---|---|---|
| L4T | R35 | R36.4.3 | newer |
| Ubuntu | 20.04 era | 22.04 | 24.04 |
| CUDA | 11.4 era | 12.6 (nvcc) | 13 |
| TensorRT | 8 era | 10.3 in the tested image | 11, no `IInt8Calibrator` |
| Hardware | Xavier NX | Orin family | Orin and Thor; Thor has no DLA |

CUDA cannot be upgraded on its own and x86 wheels do not run, so builds need
arm64. Test the DLA on Orin before planning an upgrade.

## 1. Pin the JetPack generation

Read `/etc/nv_tegra_release`. A first line starting `# R36` is JetPack 6, `# R35`
is JetPack 5, anything else fails.

```
deploy_check.py release /etc/nv_tegra_release
```

## 2. Know the compiler limits

On JetPack 6 (Ubuntu 22.04) stock GCC is 11.4. From the talk: `g++-15
-march=native` fails because binutils 2.38 rejects `+rcpc2`, the newest usable
GCC is `g++-14`, and nvcc 12.6 accepts host compilers up to GCC 13. `(int)NaN`
is 0 on aarch64 and `INT_MIN` on x86-64, see
[L20](../ai-cpp-l20/).

```
deploy_check.py host-compiler --nvcc 12.6 --gcc 14
```

## 3. Pick the base image from the release

The last NVIDIA `l4t-pytorch` tag on NGC is r35.2.1. `dustynv/l4t-pytorch:r36.4.0`
is the working JetPack 6 base, and its pip index points at a dead mirror, so set
`PIP_INDEX_URL`. The build shares RAM with the GPU: cap parallel compiles at
four jobs. Run containers with the NVIDIA runtime and check the device nodes
exist inside.

```
deploy_check.py dockerfile Dockerfile --release /etc/nv_tegra_release
```

It fails when the base tag's release differs from the board's, when a
`dustynv/` base has no `PIP_INDEX_URL`, and when a `-j`, `--parallel` or
`MAX_JOBS` value is above four or unbounded.

## 4. Ship a slim runtime

Build in a devel image, ship a slim one. Export the slim image's filesystem
and check it:

```
deploy_check.py slim ./slim-rootfs
```

It fails if `gcc g++ cc ninja gdb valgrind` exist in the tool directories, or
if `libnvinfer.so.10`, `libcublasLt.so.12` or `libcudart.so.12` are missing.
The check is by file name only. It does not run `ldd`: do that inside the
image on your binaries. A separate hardware job runs
`gst-launch-1.0 nvarguscamerasrc num-buffers=5 ! fakesink` only where a camera
node and the argus daemon exist.

## 5. Benchmark protocol

Not scripted here, because it needs the board. The protocol from the talk:

1. Refuse to time if other containers are running.
2. Record `nvpmodel -q`.
3. Warm up for 300 s.
4. Log `tegrastats` for the whole run.
5. Keep the median of 9 and the worst value.
6. Start the clock at the first real work. A wrong start read 60.1 ms against
   10.1 ms, +497% at 10 frames, from [L6](../ai-cpp-l6/).

## Exercises

Not measured on this board in the source talk, so open:

- INT8 versus FP16.
- One workload at 15 W and at 40 W.
- DLA versus GPU power.
- PVA and OFA engine counts.
- Mapped-host zero-copy writes.
- Pinning under load.

## Test

```
pytest ai-cpp-l25/ -v
```

The tests run `deploy_check.py` on fixture files. They need no board and make
no timing claims.
