# Lesson 24: Stage-by-Engine Placement on the Orin AGX

A Jetson has five places to run a pipeline stage: CPU, GPU, DLA, VIC and NVDEC.
Before running several pipelines together you need to know what each stage costs
alone on each engine it can run on. This lesson measures that on an Orin AGX
(JetPack 6.2, MAXN) and picks a placement per stage.

Scope: stage-alone timings only. Nothing here runs two stages at once, so the
table says nothing about contention. That is the next step of the lesson.

## Files

| File | What it is |
|---|---|
| [stage_bench.sh](stage_bench.sh) | Runs on the board: builds the FP16 engines into a scratch directory, times every stage 3 times, writes one log |
| [stage_probe.cpp](stage_probe.cpp) | VPI probe for the non-TensorRT stages: resize + colour convert on CPU, GPU, VIC; P3 on CPU, GPU |
| [stage_table.py](stage_table.py) | Parses the log into the table below. Needs no board |
| [test_stage_table.py](test_stage_table.py) | Slice test: fixture logs in, table out, no timing thresholds |

```bash
pytest ai-cpp-l24/ -v
```

## Method

- Orin AGX, JetPack 6.2, MAXN as found. Load checked below 1.0 before every run; one job at a time.
- Engines: FP16 TensorRT, built with `trtexec` into a scratch directory and deleted afterwards.
  YOLOv8s at 640x640 on GPU. ResNet50 at 1x3x224x224 on GPU and on DLA core 0 with GPU fallback allowed.
- TensorRT stages: `trtexec --noDataTransfers --useSpinWait`, 1000 ms warm-up, 500 iterations,
  the "GPU Compute Time" median of each run. Copies in and out are not in these numbers.
- VPI stages: 30 warm-up frames, 300 timed frames, wall time of submit plus stream sync, median.
  Input is 1920x1080 NV12 (full range). Resize goes to 640x640, then converts to RGBA8.
  Images are uninitialised or synthetic texture; no accuracy is claimed.
- P3 is pyramidal Lucas-Kanade optical flow: two 4-level Gaussian pyramids of 1080p grey frames
  plus tracking 1000 grid points, on the same VPI backend.
- 3 repeats of every row. The table gives the median of the three repeat medians and the range of
  the three. Spread above 10% of the median is labelled unstable.

## Stage-by-engine table

| Stage | Engine | Median ms | Range ms | Repeats | Status |
|---|---|---|---|---|---|
| resize + convert | CPU | 2.823 | 2.821-2.825 | 3 | stable |
| resize + convert | GPU | 0.108 | 0.107-0.109 | 3 | stable |
| resize + convert | VIC | 1.196 | 1.194-1.196 | 3 | stable |
| P1 YOLOv8s | GPU | 3.312 | 3.310-3.349 | 3 | stable |
| P1 YOLOv8s | DLA | not measured | - | 0 | see below |
| P2 ResNet50 | GPU | 1.135 | 1.128-1.143 | 3 | stable |
| P2 ResNet50 | DLA | 16.885 | 16.882-16.891 | 3 | stable |
| P3 optical flow | CPU | 6.056 | 6.046-6.101 | 3 | stable |
| P3 optical flow | GPU | 1.095 | 1.094-1.098 | 3 | stable |

Reproduce a table from a log with `python3 stage_table.py stage.log`.

## Chosen placement

| Stage | Engine | Why |
|---|---|---|
| resize + convert | GPU | Fastest alone, 0.108 ms. VIC is 11x slower alone; whether it wins under a loaded GPU is the L7J question and is not measured here |
| P1 YOLOv8s | GPU | Only engine measured, and the plan keeps P1 on the GPU |
| P2 ResNet50 | DLA | The plan puts DLA in for P2. Alone it is about 15x slower than the GPU, so this is a bet that freeing the GPU for P1 pays; the contention step has to confirm it |
| P3 optical flow | GPU | Fastest alone, 5.5x under the CPU. A CPU lane stays an option if the GPU is the busy engine |

Fastest alone is not the same as best placement. The table ranks each stage in isolation;
a slower engine that leaves the GPU free can still win when stages share the board.

## What was not measured

- YOLOv8s on DLA: not built, since the plan places P1 on the GPU.
- Any stage running while another runs. No contention, no concurrency.
- DLA ResNet50 is not fully on the DLA. The global average pool and the shape helper layers
  fall back to the GPU, so the DLA time includes that hand-off.
- NVDEC decode, NVENC, INT8, power, batch sizes above 1.
- Resize + convert with real frames, and any transfer in or out of the engine.

## Weights and licences

Nothing below is committed. The weights are fetched into a scratch directory and the engines are
built there.

- YOLOv8s: Ultralytics weights, AGPL-3.0. Export to ONNX:
  `yolo export model=yolov8s.pt format=onnx imgsz=640 opset=17`.
- ResNet50 v1-12: ONNX Model Zoo, `validated/vision/classification/resnet/model/resnet50-v1-12.onnx`,
  Apache-2.0.

```bash
WORK=$(mktemp -d) YOLO_ONNX=yolov8s.onnx RESNET_ONNX=resnet50-v1-12.onnx ./stage_bench.sh
python3 stage_table.py "$WORK/stage.log"
```
