# Lesson 24: Stage-by-Engine Placement on the Orin AGX

A Jetson has seven places to run a pipeline stage: CPU, GPU, DLA, PVA, OFA, VIC and NVDEC.
Before running several pipelines together you need to know what each stage costs
alone on each engine it can run on. This lesson measures that on an Orin AGX
(JetPack 6.2, MAXN) and picks a placement per stage.

Scope: stage-alone timings only. Nothing here runs two stages at once, so the
table says nothing about contention. That is the next step of the lesson.

## Files

| File | What it is |
|---|---|
| [stage_bench.sh](stage_bench.sh) | Runs on the board: builds the FP16 engines into a scratch directory, times every stage 3 times, writes one log |
| [stage_probe.cpp](stage_probe.cpp) | VPI probe for the non-TensorRT stages: resize + colour convert on CPU, GPU, VIC; P3 sparse LK on CPU, GPU, PVA; P3 dense flow on OFA |
| [stage_table.py](stage_table.py) | Parses the log into the table below. Needs no board |
| [test_stage_table.py](test_stage_table.py) | Slice test: fixture logs in, table out, no timing thresholds |
| [arm_bench.sh](arm_bench.sh) | Runs on the board: fetches the clip, runs one arm in one mode 3 times, writes one log |
| [arm_table.py](arm_table.py) | Parses that log into the arm table. Needs no board |
| [test_arm_table.py](test_arm_table.py) | Slice test: fixture arm logs in, table out, driver run against a fake arm, no timing thresholds |
| [arms/a/run](arms/a/run) | Arm A, stock PyTorch FP32 in three processes, see [Arm A](#arm-a-stock-pytorch-fp32) |
| [test_arm_a.py](test_arm_a.py) | Slice test: arm A entry with a fake capture, fake models and a fake clock, no board |
| [arms/b/run](arms/b/run) | Arm B, the same three processes on FP16 TensorRT engines, see [Arm B](#arm-b-tensorrt-fp16) |
| [test_arm_b.py](test_arm_b.py) | Slice test: arm B entry with a fake capture, fake engines and a fake clock, no board |
| [arms/c/run](arms/c/run) | Arm C, DeepStream 7.1 with the repo's YOLOv8 parser, see [Arm C](#arm-c-deepstream-71) |
| [arm_c_board.sh](arm_c_board.sh) | Runs on the board: builds the parser into a scratch directory and runs arm C in both modes through the driver |
| [test_arm_c.py](test_arm_c.py) | Arm C off the board: the parser's decode on synthetic YOLOv8 heads, the configs, the entry point on a fake session |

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
  plus tracking 1000 grid points, on the same VPI backend. The PVA row uses the same pyramids, points and
  input. One parameter differs: the PVA backend only accepts a 7, 9 or 11 pixel LK window, so it runs the
  VPI default of 11 where the CPU and GPU rows run the VPI default of 15. Iterations and the rest are defaults on all three.
- P3 dense flow on OFA is a different algorithm: VPI dense optical flow, one level, grid size 4,
  medium quality, 1080p, output 480x270 motion vectors. The OFA only accepts block-linear input, so the
  frames are `NV12_ER_BL` images (the output is `2S16_BL`). The frames are uninitialised, so no flow quality is claimed.
  It is not a like-for-like P3 number and is never ranked against the LK rows.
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
| P3 optical flow | PVA | 3.138 | 3.131-3.142 | 3 | stable |
| P3 dense optical flow, different algorithm | OFA | 2.332 | 2.331-2.335 | 3 | stable |

Reproduce a table from a log with `python3 stage_table.py stage.log`.
Time only the P3 PVA and OFA rows with `STAGES="p3_flow:PVA p3_flow_dense:OFA"`; `STAGES` takes `stage:engine` pairs and skips the engine builds.

## Chosen placement

| Stage | Engine | Why |
|---|---|---|
| resize + convert | GPU | Fastest alone, 0.108 ms. VIC is 11x slower alone; whether it wins under a loaded GPU is the L7J question and is not measured here |
| P1 YOLOv8s | GPU | Only engine measured, and the plan keeps P1 on the GPU |
| P2 ResNet50 | DLA | The plan puts DLA in for P2. Alone it is about 15x slower than the GPU, so this is a bet that freeing the GPU for P1 pays; the contention step has to confirm it |
| P3 optical flow | GPU | Fastest alone, 1.095 ms. PVA is 2.9x slower and the CPU 5.5x slower. If the GPU is the busy engine, PVA is the lane to try before the CPU (1.9x faster than the CPU alone) |
| P3 optical flow on PVA | not chosen | PVA does not beat the GPU alone. It keeps both the GPU and the CPU free, but whether that pays is a contention question and is not measured |
| P3 dense optical flow on OFA | not chosen | A different algorithm from the sparse LK in P3, so it replaces P3 only if the requirement changes to dense flow. Alone it is 2.1x slower than LK on the GPU |

Fastest alone is not the same as best placement. The table ranks each stage in isolation;
a slower engine that leaves the GPU free can still win when stages share the board.

## What was not measured

- YOLOv8s on DLA: not built, since the plan places P1 on the GPU.
- Any stage running while another runs. No contention, no concurrency.
- DLA ResNet50 is not fully on the DLA. The global average pool and the shape helper layers
  fall back to the GPU, so the DLA time includes that hand-off.
- Whether PVA or OFA leaves the GPU and CPU free: the probe never ran next to another stage, and the CPU time spent submitting and waiting was not measured.
- PVA at a 15 pixel window (not offered) and CPU or GPU at an 11 pixel window (not re-timed).
- OFA on real frames, other grid sizes or quality levels, and the quality of any flow field.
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

## Arm benchmark driver

`arm_bench.sh` runs one arm in one mode: load below 1.0 before every run (it waits, then refuses),
10 s warm-up, 60 s measured, 3 repeats. CPU cores come from `/proc/stat` between the arm's `window_start` and `window_end`, as busy jiffies
(all but idle and iowait) over the window length; no sudo. The figure is system-wide busy time, not
the arm's own, so the board must be idle apart from the arm.

```bash
ARM=a MODE=capacity ./arm_bench.sh
python3 arm_table.py "$WORK/arm.log"
```

`arm_table.py` gives one table per mode: aggregate fps, per-pipeline p50 and p99 (nearest rank over
all frame records of a repeat), CPU cores, bytes copied per frame, each as median with range over
the repeats. Spread above 10% of the median is labelled unstable. Real-time mode adds the drop
count next to p50 and p99. A capacity log with drops is rejected.

### Clip

- Source: [DiagonalCrosswalkYongeDundas.webm](https://commons.wikimedia.org/wiki/File:DiagonalCrosswalkYongeDundas.webm)
  on Wikimedia Commons, a Toronto street crossing with people and cars.
- Licence: CC0 1.0, stated on the file page.
- The source is 1080p at 23.976 fps VP9, 57 s. The driver transcodes it in a docker container
  (`jrottenberg/ffmpeg`, pinned by digest in `FFMPEG_IMAGE`) to 1080p30 H.264 and loops it to 75 s, so the 70 s window fits.
  The transcode duplicates frames to reach 30 fps.
- It is fetched into the scratch directory and never committed. Set `CLIP` to use another file.
- The ffmpeg image is a single linux/amd64 manifest with no linux/arm64 variant. On the board, transcode
  off-board with the same command and pass the result in with `CLIP`; the driver skips the fetch when `CLIP` exists.
  Running the driver on the AGX itself is not verified.

### Arm interface

An arm is an executable at `arms/<name>/run`, called as:

```
run MODE CLIP WARMUP_S MEASURE_S OUT_DIR
```

- `MODE`: `capacity` or `realtime`.
  Capacity: the source free-runs, a full queue blocks, nothing is dropped.
  Real-time: the source is paced at 30 fps, queues drop the oldest frame, drops are counted.
- `CLIP`: path to the 1080p30 H.264 file.
- `WARMUP_S`, `MEASURE_S`: seconds. The arm runs both and exits; it records only the measured window.
  It creates `OUT_DIR/window_start` when the window begins and `OUT_DIR/window_end` when it ends, after
  any engine loading and warm-up. The driver samples CPU at those two files, takes the window length from
  their modification times, and marks the repeat not run if a file does not appear within `WINDOW_WAIT_S`
  (default 300 s) or the arm exits first.
- `OUT_DIR`: empty directory the arm may use for its own files.

It prints these lines to stdout, in any order. Other lines are ignored. A non-zero exit marks the
repeat as not run.

```
frame pipeline=<P1|P2|P3> latency_ms=<float>
frames_in count=<int>
bytes_copied total=<int>
drops pipeline=<P1|P2|P3> count=<int>
```

- `frame`: one line per frame a pipeline finished in the measured window, latency from source
  frame ready to pipeline result.
- `frames_in`: source frames (clip frames) read in the window, counted once whatever the number of decodes.
  The table's Bytes/frame is `bytes_copied` over `frames_in`.
- `bytes_copied`: bytes moved by counted copies in the window, from a counter in the code.
- `drops`: one line per pipeline, 0 in capacity mode.

The driver wraps each repeat in the log as `@@ arm=<name> mode=<mode> repeat=<n> measured_s=<s>`
(the real window length, not `MEASURE_S`), appends the arm output and `cpu_cores=<float>`.

## Arm A: stock PyTorch FP32

`arms/a/run` is the out-of-the-box baseline and is not tuned. It starts three processes and each one opens the clip
itself with `cv2.VideoCapture` (software decode), resizes and converts colour in OpenCV, and runs on its own:

- P1: Ultralytics YOLOv8s, FP32 on the GPU, 640x640 input, Ultralytics' own NMS at its predict defaults (0.25 confidence, 0.7 IoU).
  The weights are Ultralytics' and AGPL-3.0, like everything else from that package.
- P2: torchvision ResNet50 (`IMAGENET1K_V2` weights), FP32 on the GPU, 224x224 input, softmax on the GPU.
- P3: pyramidal Lucas-Kanade on the CPU, `cv2.calcOpticalFlowPyrLK` with a 15x15 window, 4 levels, 1000 grid points on a 1080p grey frame.
  OpenCV runs it with its default thread pool.

No TensorRT, no pinned memory, no shared bus: host copies are pageable and every process decodes its own frames.
The three processes load, wait for each other, warm up for `WARMUP_S`, then meet at a barrier that creates `window_start`.
They measure for `MEASURE_S` and meet again at a barrier that creates `window_end`.
The clip is looped if the window outlasts it. Any process that fails makes the arm exit non-zero.

Needs `YOLO_WEIGHTS` (a `yolov8s.pt`) and `RESNET_WEIGHTS` (a torchvision ResNet50 state dict, `resnet50-11ad3fa6.pth`)
in the environment. Neither is committed and the arm never downloads. It needs a CUDA build of PyTorch (on a Jetson, a JetPack 6
wheel), torchvision, `ultralytics` and OpenCV with FFmpeg. Set `YOLO_CONFIG_DIR` somewhere writable you own,
since Ultralytics writes a settings file there.

The Python pins are in [arms/a/requirements.txt](arms/a/requirements.txt), as run on an Orin AGX with JetPack 6.2: torch 2.8.0 (CUDA 12.6),
torchvision 0.23.0, ultralytics 8.4.244 (from 8.4 the NMS import path is `ultralytics.utils.nms`), numpy 1.26.4, and the system OpenCV 4.8.0 with FFmpeg.
The plain PyPI index returns a CPU-only torch first, and installing ultralytics pulls it in. Install the Jetson wheels first, then the rest.
Ultralytics also pulls in a pip OpenCV that shadows the system 4.8.0, so remove it last:

    pip install --no-deps --index-url https://pypi.jetson-ai-lab.io/jp6/cu126 torch==2.8.0 torchvision==0.23.0
    pip install -r ai-cpp-l24/arms/a/requirements.txt
    pip uninstall -y opencv-python opencv-python-headless

How stock behaviour maps to the interface:

- Capacity: each process reads, decodes and processes as fast as it can with no pacing. Nothing queues, so nothing is dropped and `drops` is 0.
- Real-time: each process takes frame `k` of the window to be due at `k/30` s. When it is late it grabs the overdue frames without
  decoding them (`grab` without `retrieve`) and counts each as a drop. When it is early it sleeps. A stock process has no queue to
  drop the oldest frame from; skipping the overdue frames is the same policy.
- Latency: from the moment the process has the decoded frame (after `retrieve`) to its result: resize, colour convert,
  host-to-device copy, model, and result back on the host for P1 and P2, the flow for P3. Decode is not in it.
- `frames_in`: the largest per-process count of frames read, processed or skipped as a drop. Each process walks the same clip,
  so this is the source frames, not the sum over the three processes.
- `bytes_copied`: summed over the processes from a counter in the code (`CopyCounter`), reset when the window starts. It counts the uint8
  frame tensors copied to the GPU for P1 and P2, and the NMS detections (P1) and softmax scores (P2) copied back. P3 has no tensors and counts 0.
  It does not count decode or OpenCV buffers in host memory, copies inside CUDA, cuDNN or Ultralytics, the one-off model load, or device-to-device copies.

Test it with `pytest ai-cpp-l24/test_arm_a.py`: a fake capture, fake models and a fake clock drive the entry point in both modes.

## Arm B: TensorRT FP16

`arms/b/run` is arm A with one change, the engine format. It reuses arm A's code by import: the same three processes, the same
`cv2.VideoCapture` decode per process, OpenCV resize and colour convert, pageable host copies, barriers, pacing, drop counting,
latency definition and `CopyCounter`. Comparing A to B isolates the engine format; B is not tuned either.

- P1: the YOLOv8s FP16 engine on the GPU, 640x640 input, the same Ultralytics NMS (0.25 confidence, 0.7 IoU) on the engine output.
- P2: the ResNet50 FP16 engine on DLA core 0 with GPU fallback allowed, the placement the table above chose. 224x224 input, ImageNet
  mean and standard deviation applied on the GPU, softmax on the GPU.
- P3: arm A's CPU pyramidal Lucas-Kanade, unchanged. Only P1 and P2 differ from arm A.

The engines are the ones `stage_bench.sh` builds (`yolov8_gpu.engine`, `resnet50_dla.engine` in its scratch directory), built from the same ONNX files.
Needs `YOLO_ENGINE` and `RESNET_ENGINE` in the environment, the system TensorRT 10 Python bindings, and the same CUDA PyTorch as arm A
(torch supplies the device buffers and stream), `ultralytics` for the NMS, and OpenCV with FFmpeg. No new dependency beyond arm A's:
`ultralytics` is used for its NMS only. Set `YOLO_CONFIG_DIR` somewhere writable you own. An engine built for the DLA is
only valid on a board with that DLA, so build on the board that runs it.

`bytes_copied` counts what arm A counts: the uint8 frame tensors copied to the GPU for P1 and P2, and the NMS detections (P1) and softmax scores (P2)
copied back; P3 counts 0. It does not count what TensorRT does inside the engine, including the GPU to DLA hand-off at the fallback layers.

Test it with `pytest ai-cpp-l24/test_arm_b.py`.

## Arm C: DeepStream 7.1

`arms/c/run` is DeepStream 7.1 on the same two engines as arm B, set up with documented config keys only and no custom plugins.
It is one process running the launch description in [arms/c/pipeline.launch](arms/c/pipeline.launch):

```
nvurisrcbin (nvv4l2decoder, file-loop) -> identity -> nvstreammux (batch 1) -> tee
    tee -> queue -> nvinfer P1 (YOLOv8s engine, GPU, repo parser) -> fakesink
    tee -> queue -> nvinfer P2 (ResNet50 engine, DLA core 0)        -> fakesink
    tee -> queue -> nvvideoconvert -> GRAY8 in system memory -> appsink -> P3
```

- Decode happens once on NVDEC. `nvurisrcbin` loops the clip with `file-loop=true`.
- P1: [p1_yolov8.txt](arms/c/p1_yolov8.txt). Arm B's 640x640 stretch with no letterbox, RGB scaled by 1/255. The YOLOv8 head goes through the repo parser,
  then nvinfer's own NMS (`cluster-mode=2`) at arm B's thresholds: 0.25 confidence, 0.7 IoU, at most 300 boxes, as Ultralytics' `max_det` does.
- P2: [p2_resnet50.txt](arms/c/p2_resnet50.txt). The DLA engine on core 0 as a classifier on the full frame.
  nvinfer takes per-channel means (`offsets`) but only one scale factor, so ImageNet's three standard deviations become their mean, 0.226. Arm B divides per channel.
- P3: arm A's Lucas-Kanade (15x15 window, 4 levels, 1000 grid points) on the CPU. `nvvideoconvert` does the grey conversion that arm A does in OpenCV.

The parser is [arms/c/yolov8_parser.cpp](arms/c/yolov8_parser.cpp), loaded through nvinfer's `custom-lib-path` and `parse-bbox-func-name`.
The decode is in [arms/c/yolov8_decode.hpp](arms/c/yolov8_decode.hpp). It reads the 84x8400 head attribute-major and keeps the best class per anchor
when its score is strictly above that class's threshold, as Ultralytics does. The parser counts in the arm two ways. P1's latency ends after nvinfer has
parsed and clustered, so the parser's time is in it. The head nvinfer copies to the host for the parser (84 x 8400 x 4 bytes a frame)
is in `bytes_copied`, from a counter in the parser.

How the arm maps to the interface:

- Capacity: `identity sync=false`, so the source free-runs. Each branch queue holds 2 buffers and blocks when full.
- Real-time: `identity sync=true` paces the source at the clip's timestamps, 30 fps. The branch queues are `leaky=downstream`, so they drop the oldest frame,
  and each queue `overrun` in the window counts as one drop for that branch.
- Latency: from the frame reaching the tee (decoded and muxed) to the end of the branch: the `fakesink` after nvinfer for P1 and P2, and
  the end of the flow for P3. Frames are matched by buffer timestamp. Decode is not in it, as in arms A and B.
- `frames_in`: buffers through the tee in the window.
- `bytes_copied`: the appsink buffers (the NVMM-to-CPU grey copy, 1920x1080 bytes a frame) plus the parser's head bytes. It does not count
  P2's 1000 scores copied to the host for nvinfer's stock classifier parser, which has no counter in this repo. It also skips the copy the arm keeps of each grey frame
  for the next flow step, and anything inside nvinfer, TensorRT or the DLA hand-off.
- `window_start` is created once a frame has left all three branches (engines loaded) and `WARMUP_S` has passed.
- CPU cores include the arm's Python pad probes and `overrun` callbacks, which run inside the measured process.

Needs DeepStream 7.1, the GStreamer 1.0 Python bindings (`gi`), OpenCV and numpy. It also needs `YOLO_ENGINE`, `RESNET_ENGINE` and
`YOLOV8_PARSER_LIB` (the built parser) in the environment. `arm_c_board.sh` does all of that on the board.
It needs `CLIP`, `YOLO_ENGINE` and `RESNET_ENGINE`: the clip transcoded off-board as in [Clip](#clip), and the two engines `stage_bench.sh` builds in its `WORK`.

```bash
CLIP=clip.mp4 YOLO_ENGINE=yolov8_gpu.engine RESNET_ENGINE=resnet50_dla.engine ai-cpp-l24/arm_c_board.sh
```

It refuses to start unless the load is below 1.0. It writes only to one `mktemp -d` directory under `/tmp`, removed on exit, with the config and cache
directories pointed into it. It builds the parser there with `g++`, runs both modes through `arm_bench.sh`, and prints each log without its
`frame` lines, then the table. When a repeat does not run, it also prints the arm's output.

Arm C numbers: pending the full protocol runs in [#345](https://github.com/PavelGuzenfeld/ai-cpp-course/issues/345). A one-repeat smoke run on an Orin AGX built the parser and ran both modes without a failure.
That run dropped no frames, so whether every `overrun` is one dropped frame is still untried.
`nvurisrcbin` logs "Got data flow before segment event" on its decoder's sink pad during the run; it did not stop the pipeline.

Test it with `pytest ai-cpp-l24/test_arm_c.py`. It needs `g++` for the decode tests.
