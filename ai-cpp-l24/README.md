# Lesson 24: Stage-by-Engine Placement on Orin AGX and Orin NX

A Jetson has seven places to run a pipeline stage: CPU, GPU, DLA, PVA, OFA, VIC and NVDEC.
Before running several pipelines together you need to know what each stage costs
alone on each engine it can run on. This lesson measures that on an Orin AGX
(JetPack 6.2, MAXN) and picks a placement per stage. The Orin NX 16GB Super (JetPack 6.2) is run
with the same scripts and recorded separately, see [Orin NX 16GB Super results](#orin-nx-16gb-super-results).
Every number outside that section is from the Orin AGX.

Scope: stage-alone timings, plus one contention run of P3 next to P1 and P2. Every other stage pair
is untimed together, so the other rows say nothing about contention.

## Files

| File | What it is |
|---|---|
| [stage_bench.sh](stage_bench.sh) | Runs on the board: builds the FP16 engines into a scratch directory, times every stage 3 times, writes one log |
| [stage_probe.cpp](stage_probe.cpp) | VPI probe for the non-TensorRT stages: resize + colour convert on CPU, GPU, VIC; P3 sparse LK on CPU, GPU, PVA; P3 dense flow on OFA |
| [stage_table.py](stage_table.py) | Parses the log into the table below. Needs no board |
| [test_stage_table.py](test_stage_table.py) | Slice test: fixture logs in, table out, no timing thresholds |
| [contention_bench.sh](contention_bench.sh) | Runs on the board: times P1 and P2 on the GPU with and without P3 next to them on PVA, OFA, GPU or CPU, see [P3 next to P1 and P2](#p3-next-to-p1-and-p2) |
| [contention_table.py](contention_table.py) | Parses that log into the side-by-side table. Needs no board |
| [test_contention.py](test_contention.py) | Slice test: the bench on a fake `trtexec` and fake probe, then the table, no timing thresholds |
| [arm_bench.sh](arm_bench.sh) | Runs on the board: fetches the clip, runs one arm in one mode 3 times, writes one log |
| [arm_table.py](arm_table.py) | Parses that log into the arm table. Needs no board |
| [test_arm_table.py](test_arm_table.py) | Slice test: fixture arm logs in, table out, driver run against a fake arm, no timing thresholds |
| [dla_placement.py](dla_placement.py) | Counts DLA vs GPU entries in the ResNet50 DLA engine layer-info JSON, plus the build log's fallback warnings. Needs no board |
| [test_dla_placement.py](test_dla_placement.py) | Slice test: hand-written layer-info JSON and build logs in, counts out |
| [arms/a/run](arms/a/run) | Arm A, stock PyTorch FP32 in three processes, see [Arm A](#arm-a-stock-pytorch-fp32) |
| [test_arm_a.py](test_arm_a.py) | Slice test: arm A entry with a fake capture, fake models and a fake clock, no board |
| [arms/b/run](arms/b/run) | Arm B, the same three processes on FP16 TensorRT engines, see [Arm B](#arm-b-tensorrt-fp16) |
| [test_arm_b.py](test_arm_b.py) | Slice test: arm B entry with a fake capture, fake engines and a fake clock, no board |
| [arms/c/run](arms/c/run) | Arm C, DeepStream 7.1 with the repo's YOLOv8 parser, see [Arm C](#arm-c-deepstream-71) |
| [arm_c_board.sh](arm_c_board.sh) | Runs on the board: builds the parser into a scratch directory and runs arm C in both modes through the driver |
| [test_arm_c.py](test_arm_c.py) | Arm C off the board: the parser's decode on synthetic YOLOv8 heads, the configs, the entry point on a fake session |
| [arms/d/run](arms/d/run) | Arm D, the converged C++20 build, see [Arm D](#arm-d-converged-c20) |
| [arm_d_board.sh](arm_d_board.sh) | Runs on the board: builds arm D into a scratch directory with `nvcc` and `g++` and runs it in both modes through the driver |
| [arm_d_fixture.cpp](arm_d_fixture.cpp) | Arm D's core on a fixture backend: no CUDA, used by the tests as a fake arm D |
| [test_arm_d.py](test_arm_d.py) | Arm D off the board: pool, refcounts, index queues and the copy counter on fixtures, NMS and softmax, the driver run, the board script's guards |
| [full_runs_board.sh](full_runs_board.sh) | Runs on the board: builds the engines and arm A to D once, runs the four arms one at a time in both modes, prints one table |
| [test_full_runs.py](test_full_runs.py) | The full-run script on fake arms: guards, arm order, a failing arm, plus the Results section contract |
| [clip_loop_compare.sh](clip_loop_compare.sh) | Runs on the board: runs chosen arms in one mode on the normal clip and on a longer clip, prints the two side by side, see [Clip-loop comparison](#clip-loop-comparison) |
| [clip_loop_table.py](clip_loop_table.py) | Parses those two sets of logs into the side-by-side table. Needs no board |
| [test_clip_loop.py](test_clip_loop.py) | Slice test: fake bench and board scripts, fixture logs in, comparison table out, no timing thresholds |

```bash
pytest ai-cpp-l24/ -v
```

## Method

- Orin AGX, JetPack 6.2, MAXN as found. Load checked below 1.0 before every run; one job at a time.
- Orin NX 16GB Super, JetPack 6.2, run as found with the same scripts: the power mode is not changed, and the load is checked below 1.0 before every run.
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
  window of 11 where the first CPU and GPU rows run the VPI default of 15. CPU and GPU are also timed at 11 so all three share one window. Iterations and the rest are defaults on all three.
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
| P3 optical flow, LK window 15 | CPU | 6.056 | 6.046-6.101 | 3 | stable |
| P3 optical flow, LK window 15 | GPU | 1.095 | 1.094-1.098 | 3 | stable |
| P3 optical flow, LK window 11 | CPU | 4.187 | 4.178-4.200 | 3 | stable |
| P3 optical flow, LK window 11 | GPU | 1.054 | 1.051-1.055 | 3 | stable |
| P3 optical flow, LK window 11 | PVA | 3.131 | 3.121-3.133 | 3 | stable |
| P3 optical flow, LK window 7 | PVA | 2.763 | 2.755-2.764 | 3 | stable |
| P3 optical flow, LK window 9 | PVA | 2.991 | 2.980-2.992 | 3 | stable |
| P3 two pyramid builds, no LK | CPU | 1.247 | 1.236-1.256 | 3 | stable |
| P3 two pyramid builds, no LK | GPU | 0.363 | 0.357-0.476 | 3 | unstable (spread 33% of median) |
| P3 two pyramid builds, no LK | PVA | 1.061 | 1.054-1.063 | 3 | stable |
| P3 LK submit only, window 11 | CPU | 2.896 | 2.891-2.896 | 3 | stable |
| P3 LK submit only, window 11 | GPU | 0.369 | 0.365-0.371 | 3 | stable |
| P3 LK submit only, window 11 | PVA | 2.292 | 2.287-2.293 | 3 | stable |
| Empty submit plus sync (128x128 2-level pyramid stand-in) | PVA | 0.215 | 0.212-0.223 | 3 | stable |
| P3 optical flow on Y8 images, window 11 | PVA | not run | - | 0 | Pyramid format must have U8 or U16 format |
| P3 optical flow on Y8_ER images, window 11 | PVA | not run | - | 0 | Pyramid format must have U8 or U16 format |
| P3 optical flow on U16 images, window 11 | PVA | 3.862 | 3.854-3.864 | 3 | stable |
| P3 dense optical flow, different algorithm | OFA | 2.332 | 2.331-2.335 | 3 | stable |

Reproduce a table from a log with `python3 stage_table.py stage.log`.
Time only the P3 PVA and OFA rows with `STAGES="p3_flow:PVA p3_flow_dense:OFA"`; `STAGES` takes `stage:engine` pairs and skips the engine builds.
Time only the P3 CPU and GPU rows at window 11 with `STAGES="p3_flow:CPU:11 p3_flow:GPU:11"`; a `stage:engine:window` triple selects one window, a pair selects both.
The probe takes the LK window as an optional third argument (`stage_probe p3_flow cpu 11`) and uses the VPI default without it. `stage_table.py` shows the window of each P3 row and ranks within a window.

The PVA split for ticket [#397](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/issues/397) is timed by `STAGES="p3_pyramid:PVA p3_lk:PVA:11 p3_submit_floor:PVA p3_flow:PVA p3_flow_y8:PVA p3_flow_y8_er:PVA p3_flow_u16:PVA"`. `p3_pyramid` is the two pyramid builds with their own sync, `p3_lk` is the LK submit alone with its own sync (pyramids built once before timing), `p3_submit_floor` is a submit of a 128x128 2-level pyramid plus sync (fixed cost of one submit), and `p3_flow_y8`, `p3_flow_y8_er` and `p3_flow_u16` run the full P3 pipeline on that image format (`stage_probe p3_flow pva 11 Y8`). A part of the pipeline is never ranked against the full pipeline. The rows above are one session on an Orin AGX with JetPack 6.2 in MAXN, 3 repeats. The PVA window 11 row from the first run (3.131) and this session (3.136) are the same stage. The empty submit is a stand-in: a 128x128 2-level pyramid submit plus sync, not a literally empty submit.

## Chosen placement

| Stage | Engine | Why |
|---|---|---|
| resize + convert | GPU | Fastest alone, 0.108 ms. VIC is 11x slower alone; whether it wins under a loaded GPU is the L7J question and is not measured here |
| P1 YOLOv8s | GPU | Only engine measured, and the plan keeps P1 on the GPU |
| P2 ResNet50 | DLA | The plan puts DLA in for P2. Alone it is about 15x slower than the GPU, so this is a bet that freeing the GPU for P1 pays; the contention step has to confirm it |
| P3 optical flow | GPU | Fastest alone at window 11, 1.054 ms. PVA is 3.0x slower and the CPU 4.0x slower. If the GPU is the busy engine, PVA is the lane to try before the CPU for latency (1.3x faster than the CPU alone, down from 1.9x at the CPU's window 15, so the margin over the CPU is small). Ratios are all at window 11; the window 15 CPU and GPU rows are kept for reference |
| P3 optical flow on PVA | not chosen | PVA does not beat the GPU alone. Of the 3.136 ms pipeline, the two pyramid builds are 1.061 ms and the LK submit 2.292 ms, about two thirds; timed alone they sum to 3.353 ms, 0.217 above the pipeline, which matches the 0.215 ms submit floor. PVA LK is 6.2x the GPU LK and 1.26x faster than the CPU LK; PVA pyramids are 2.9x the GPU and 1.2x faster than the CPU. Window 7 is 13% faster than 11. Y8 and Y8_ER are refused for the LK pyramid and U16 is 23% slower than U8, so the image format does not explain the PVA time. Next to P1 and P2 it keeps the GPU free (P1 +0.6%, P2 +0.4%, against +7.3% and +5.1% with P3 on the GPU), but it is not free on the CPU: the submit and wait loop costs 1.549 CPU ms per 3.400 ms frame, about 0.46 of a core, see [P3 next to P1 and P2](#p3-next-to-p1-and-p2) |
| P3 dense optical flow on OFA | not chosen | A different algorithm from the sparse LK in P3, so it replaces P3 only if the requirement changes to dense flow. Alone it is 2.2x slower than LK on the GPU at window 11. Next to P1 and P2 it leaves the GPU free (+0.8% and +0.5%) and costs 0.210 CPU ms per 2.339 ms frame, about 0.09 of a core |

Fastest alone is not the same as best placement. The table ranks each stage in isolation;
a slower engine that leaves the GPU free can still win when stages share the board.
The table above still ranks the DLA for ResNet50 as a stage that frees the GPU, but in arm D capacity P2 on the GPU beats it on both boards, see [Arm D placement comparison](#arm-d-placement-comparison). The table above is unchanged.

## P3 next to P1 and P2

[contention_bench.sh](contention_bench.sh) times P1 and P2 together on the GPU, with and without P3 running next to them on PVA, OFA, GPU or CPU.
Same protocol: load below 1.0 before every cell, 3 repeats, median and range, one board job at a time.

```bash
WORK=/path/to/scratch YOLO_ONNX=yolov8s.onnx RESNET_ONNX=resnet50.onnx ./contention_bench.sh && python3 contention_table.py "$WORK/contention.log"
```

- The two TensorRT engines are the ones `stage_bench.sh` builds (`yolov8_gpu`, `resnet50_gpu`); they are built the same way when missing.
- Each cell starts the P3 loop (`stage_probe --corun`), waits `SETTLE_S` (3 s) for it to warm up, then runs both engines at once with `trtexec` for `WINDOW_S` (10 s) and stops P3. `CORUNNERS` picks the cells, default `none pva ofa cuda cpu`.
- The P3 rows on PVA, GPU and CPU run sparse LK at window 11 (`LK_WINDOW`), the one window all three accept. OFA runs dense flow, a different algorithm, and has no LK window. Its row compares load, not like-for-like flow.
- Victim latency is the "GPU Compute Time" median. `vs none` is its change against the `none` cell.
- CPU % is whole-system busy time from `/proc/stat` over the window, so it includes the two `trtexec` spin-waits; read it as a difference against `none`.
- GPU % is the mean of the GPU load file, sampled every 0.2 s, read-only and without sudo: `/sys/devices/platform/bus@0/17000000.gpu/load` or `/sys/devices/platform/gpu.0/load` (override with `GPU_LOAD_FILE`). If none is readable the column says `n/a`.
- P3 CPU ms/frame is the process CPU time of the P3 loop (submit, wait and any driver threads) divided by its frames. P3 frame ms is its wall time per frame while sharing the board.

| Victim | P3 co-runner | Median ms | Range ms | vs none | Repeats | CPU % | GPU % | P3 frame ms | P3 CPU ms/frame | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| yolov8 | none | 7.991 | 7.970-8.004 | - | 3 | 16.8 | 94.8 | - | - | stable |
| yolov8 | PVA | 8.037 | 8.024-8.040 | +0.6% | 3 | 21.1 | 94.6 | 3.400 | 1.549 | stable |
| yolov8 | OFA (dense, different algorithm) | 8.058 | 8.032-8.060 | +0.8% | 3 | 17.6 | 94.8 | 2.339 | 0.210 | stable |
| yolov8 | GPU | 8.574 | 8.558-8.585 | +7.3% | 3 | 17.6 | 96.0 | 2.710 | 0.640 | stable |
| yolov8 | CPU | 8.025 | 8.023-8.036 | +0.4% | 3 | 66.5 | 92.2 | 5.419 | 39.874 | stable |
| resnet50 | none | 3.495 | 3.492-3.504 | - | 3 | 16.8 | 94.8 | - | - | stable |
| resnet50 | PVA | 3.507 | 3.505-3.510 | +0.4% | 3 | 21.1 | 94.6 | 3.400 | 1.549 | stable |
| resnet50 | OFA (dense, different algorithm) | 3.512 | 3.505-3.518 | +0.5% | 3 | 17.6 | 94.8 | 2.339 | 0.210 | stable |
| resnet50 | GPU | 3.673 | 3.668-3.684 | +5.1% | 3 | 17.6 | 96.0 | 2.710 | 0.640 | stable |
| resnet50 | CPU | 3.508 | 3.501-3.509 | +0.4% | 3 | 66.5 | 92.2 | 5.419 | 39.874 | stable |

Measured on one Orin AGX, JetPack 6.2, MAXN, one session, 3 repeats, a 10 s window per cell. CPU % and GPU % are per cell, so both victims share them.

- P3 on PVA or OFA leaves P1 and P2 on the GPU within 0.8% of running alone. P3 on the GPU slows them by 7.3% and 5.1%. P3 on the CPU costs them 0.4%.
- PVA's CPU price is the submit and wait loop: 1.549 CPU ms per 3.400 ms frame, about 0.46 of a core. OFA costs 0.210 ms per 2.339 ms frame (about 0.09 of a core) and the GPU backend 0.640 ms per 2.710 ms frame (about 0.24 of a core).
- Whole-machine CPU load goes from 16.8% to 21.1% with PVA, 17.6% with OFA or GPU, and 66.5% with P3 on the CPU. This includes the `trtexec` spin-waits, so read it against `none`.
- P3 frame times are with the co-runners busy. The OFA row is dense flow, a different algorithm, so it compares load, not like-for-like flow.

## What was not measured

- YOLOv8s on DLA: not built, since the plan places P1 on the GPU.
- Any stage pair other than P3 next to P1 and P2: no other contention or concurrency.
- ResNet50 DLA placement beyond one build (below). The engine is built with GPU fallback allowed, so any layer the DLA rejects runs on the GPU and the
  DLA time includes that hand-off. `stage_bench.sh` exports the engine's layer info next to its build log, and
  `python3 dla_placement.py resnet50_dla.layers.json resnet50_dla.build.log` counts the DLA subgraphs and GPU layers in it (a DLA entry is a fused subgraph, not one layer).
  `full_runs_board.sh` prints that line under the arm tables. Measured on one build, one session, one Orin AGX with JetPack 6.2 and TensorRT 10.3: `DLA 2 fused subgraphs, GPU 1 layers; build log: 9 layers switched to GPU`. The 2 are fused subgraphs, not 2 layers. The 9 fallbacks are the pool1 REDUCE, the shape, cast, constant, gather and shuffle ops and the dense0 weight and bias constants; the 1 GPU layer is the pooling layer between the two subgraphs. So P2 runs on the DLA with that GPU hand-off.
- Contention beyond this one run: other P3 rates, more than two victims, power, boards other than the Orin AGX and the Orin NX 16GB Super, other JetPack versions, repeats beyond 3, windows longer than 10 s.
- PVA at a 15 pixel window (not offered).
- Why PVA LK is slower than GPU LK: engine compute throughput and the memory path were not measured. The fixed submit cost is 0.215 ms and is not the cause.
- Boards other than the Orin AGX and the Orin NX 16GB Super, other JetPack versions, and more than 3 repeats of the split rows.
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
count next to p50 and p99. A capacity log with drops is rejected. Repeats that did not run are left out
of the numbers; the arm's status says how many and why, or the arm is listed as not run if none completed.

### Clip

- First source: [DiagonalCrosswalkYongeDundas.webm](https://commons.wikimedia.org/wiki/File:DiagonalCrosswalkYongeDundas.webm)
  on Wikimedia Commons, a Toronto street crossing with people and cars. Licence: CC0 1.0, stated on the file page.
  1080p at 23.976 fps VP9, 56.6 s.
- Second source: [Gau-Bischofsheim - Eine Minute an der L 415.webm](https://commons.wikimedia.org/wiki/File:Gau-Bischofsheim_-_Eine_Minute_an_der_L_415.webm)
  by ManuelB701 on Wikimedia Commons, taken on 3 December 2025: a fixed camera at a rural road junction, cars and trucks only.
  Licence: CC0 1.0, stated on the file page. 1080p at 30 fps AV1, 61.4 s.
- The clip is the two sources one after the other, 118 s, so in real-time mode the 70 s warm-up plus window fits
  without a loop and without repeating content. The old clip looped one 57 s source to 75 s and so repeated its first 18 s.
- The one scene cut, the seam, is at 56.6 s. There are pedestrians in the first 57 s only; the second half is vehicles only.
- The driver checks each download against a pinned sha256 (`CLIP_A_SHA256`, `CLIP_B_SHA256`) and stops on a mismatch. It then transcodes in a docker container
  (`jrottenberg/ffmpeg`, pinned by digest in `FFMPEG_IMAGE`): both inputs are scaled to 1920x1080, set to 30 fps and yuv420p
  before the concat filter, and the output is 1080p30 H.264. The transcode duplicates frames of the 23.976 fps source to reach 30 fps.
- It is fetched into the scratch directory and never committed. Set `CLIP` to use another file.
- The ffmpeg image is a single linux/amd64 manifest with no linux/arm64 variant. On the board, transcode
  off-board with the same command and pass the result in with `CLIP`; the driver skips the fetch when `CLIP` exists.
  Running the driver on a board itself is not verified.

### Clip-loop comparison

What repeats in a run, from the code:

- The clip no longer repeats content inside the file. The transcode concatenates two distinct sources, 56.6 s and 61.4 s, into 118 s
  with no `-stream_loop`, so in real-time mode nothing plays twice inside the 70 s warm-up plus window; the one cut is at 56.6 s. The runs of 75 s and 480 s below
  were measured on the old clip, which read one 57 s source twice (`-stream_loop 1`) and cut at 75 s, repeating its first 18 s from second 57.
- The file ends after 118 s, which is 3538 frames at 30 fps. Arms A and B rewind it, arm C loops with `file-loop=true`, arm D with
  a flushing seek. In real-time mode the source is paced at 30 fps, so the file end falls just after the window. In capacity mode an arm
  that runs faster than 30 fps reads the 3538 frames in less than 118 s and, above about 51 fps, reaches the end of the file inside the window. Arm C still does on both boards, see [Orin AGX full session](#orin-agx-full-session-118-s-clip) and [NX full session](#nx-full-session-118-s-clip). On the old 75 s clip arm C stopped delivering frames there, see [Clip loop](#clip-loop).

`clip_loop_compare.sh` runs the protocol on the normal clip and on a longer clip, one arm at a time, and prints the medians side by side
with the difference (long minus normal). Arms C and D go through their board scripts, which run both modes; the table uses the chosen one.
Before every run it waits for the load to drop below `MAX_LOAD` (polling every `POLL_S`, up to `QUIET_WAIT_S`) and stops without a table if it never does.

```
MODE=capacity ARMS="a b" CLIP=clip.mp4 LONG_CLIP=clip_long.mp4 ai-cpp-l24/clip_loop_compare.sh
```

Make the long clip off-board from the first source of [Clip](#clip); it is not committed. `LOOPS` is the `-stream_loop`
count and `DURATION_S` the length, at least warm-up plus measure times the fastest arm's capacity fps over 30, plus margin:

```
ffmpeg -stream_loop LOOPS -i source.webm -t DURATION_S -vf scale=1920:1080,fps=30,format=yuv420p -an -c:v libx264 -preset veryfast -crf 23 -g 30 clip_long.mp4
```

With this source the 57 s content seam stays, because the source is shorter than the window. The comparison then isolates the file-end
loop and not repeated content. To also remove the repeated content, build the long clip
from a source longer than `DURATION_S` and drop `-stream_loop`.

Clip-loop effect: measured in [Results](#clip-loop) ([#374](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/issues/374)). Arm C in capacity mode reads 83.9 fps on the 75 s clip and 168.7 on the 480 s clip; the 83.9 is an artifact of arm C stopping at end of stream, measured before the streamed-seconds label of [#408](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/pull/408), and the fixed row is 169.0 fps in [Clip loop](#clip-loop); arms A, B and D do not change and real-time does not change.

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
  The grey frame reaches system memory through a VIC copy (`copy-hw=2`). `P3_CONVERT` picks `copy_vic` (the default), `compute_gpu` (`compute-hw=1`, conversion on the GPU)
  or `stock` (no property: nvvideoconvert's own GPU copy, `copy-hw=1`). `stock` can die with an illegal memory access: the GPU copy engine faults on a read of address 0,
  more often after other GPU work ([#385](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/issues/385)). One session on an Orin AGX, JetPack 6.2, 3 repeats per mode:
  `stock` failed 1 of 3 capacity repeats; `copy_vic` and `compute_gpu` completed 3 of 3 in both modes and cost about 7.7% of capacity fps against stock's 2 completed repeats (90.9 to 83.9 and 84.0); those figures come from 75 s clip capacity runs and carry the end-of-stream artifact described under Loop cost, measured before the streamed-seconds label of [#408](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/pull/408).
  `compute_gpu` had the faster P3 (capacity p50 6.2 ms against 16.5 ms) but the less steady P1 and P3 (capacity P1 p99 41.8 ms against 17.4 ms).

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
- `bytes_copied`: the appsink buffers (the NVMM-to-CPU grey copy, 1920x1080 bytes a frame), the parser's head bytes, and the 1000 float32 scores
  nvinfer copies to the host for P2 (4000 bytes a frame, a constant in the arm, as arm B counts the same copy). It skips the copy the arm keeps of each grey frame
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

Arm C numbers: see [Results](#results). A one-repeat smoke run on an Orin AGX built the parser and ran both modes without a failure. The first protocol run then hit the P3 copy fault above.
That run dropped no frames, so whether every `overrun` is one dropped frame is still untried.
`nvurisrcbin` logs "Got data flow before segment event" on its decoder's sink pad during the run; it did not stop the pipeline.

Loop cost ([#399](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/issues/399)): the arm prints one `timeline second=N frames=K` line per second of the window, the frames through the tee.
`LOOP_METHOD` picks how the clip loops: `file_loop` (the default) is `file-loop=true` on `nvurisrcbin`; `seek` sets `file-loop=false` and, when end of stream reaches the bus,
does a flushing seek to 0. The log names the method (`loop_method name=`) and counts the seeks (`loop_seeks count=`). `loop restart_ms=` is the time from a seek to the next frame at the tee
and is printed only when a frame follows the seek inside the window.

End of stream ([#404](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/issues/404)): when a capacity window ends with no frame for `STREAM_STALL_S` seconds (default 3), or end of stream reached the bus and no frame followed, the arm prints `window_truncated streamed_s=S reason=stall` or `reason=eos`.
`arm_table.py` then divides frames by `S` instead of the window and labels the row `stream stalled after N s` or `ended at end of stream after N s`, never `stable`.
`LOOP_METHOD=probe` drops the end-of-stream event on the sink pad of the `source` identity and does the flushing seek from a separate thread.
The log also carries up to 20 `bus t_s=T event=E src=NAME` lines from the window (EOS, warnings, errors, state changes away from playing), `T` seconds after the window opened.
After each seek inside the window, `loop_resume seek_t_s=T frames_after_1s=N frames_after_5s=M` counts the frames that followed (`n/a` when the window ended first). At the first stall, `stall_state state=S` names the pipeline state.

One board session on an Orin AGX, capacity mode, 75 s clip: about 56 frames per second until second 29 of the window, then 0 frames from second 30 to the end of the window, in every repeat,
with both `LOOP_METHOD` values. `seek` logged `loop_seeks count=1` in capacity and 0 in real-time, and no `restart_ms` line. On the 480 s clip the arm streamed about 56 frames per second for all 60 s.
The capacity fps divides frames by the full window, so the 75 s clip's lower number comes from a stream that stops, not from a slower loop.
So on the 75 s clip arm C does not loop with either method: the stream ends at end of stream and the flushing seek does not restart delivery. The cause of that stall is not measured.

```bash
LOOP_METHOD=seek CLIP=clip.mp4 YOLO_ENGINE=yolov8_gpu.engine RESNET_ENGINE=resnet50_dla.engine LOG_COPY_DIR=logs-seek ai-cpp-l24/arm_c_board.sh
```

Test it with `pytest ai-cpp-l24/test_arm_c.py`. It needs `g++` for the decode tests.

## Arm D: converged C++20

`arms/d/run` is one C++20 process with CUDA, TensorRT 10 and VPI 3, built with `nvcc` and `g++` by `arm_d_board.sh`.
It runs the same two engines as arms B and C and is laid out as decisions 9 to 13 of [#338](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/issues/338) say:

```
NVDEC --1 counted copy--> pool[16 mapped pinned slots, refcount] --slot index queues-->
    GPU lane: P1 resize + YOLOv8s, P2 resize, P3 pyramidal LK
    DLA lane: P2 ResNet50 on DLA core 0
    CPU lane: P1 decode + NMS, P2 softmax
--> a slot is free again when its refcount reaches 0
```

- Frame bus: one pool of NV12 1920x1080 slots in `cudaHostAllocMapped` memory, allocated once. Ingest publishes a slot with one
  reference per pipeline; each pipeline releases it after its last stage or when the slot is dropped. A slot is writable only
  between `acquire` and `publish`; a write after that throws.
- Queues: a bounded queue of 2 slot indices per stage, as arm C's branch queues hold 2 buffers. Nothing else moves between stages:
  each slot index also names that slot's preallocated engine inputs (on the device) and engine outputs (mapped pinned).
- Lanes: one worker thread per engine (GPU, DLA, CPU), each serving the queues of the stages placed on it. Every pipeline moves to a
  later lane at each stage, so a worker never waits on its own queue. The pool has room for every queue, every worker and the slot
  being filled (6 stages x 2 + 3 + 1 = 16), so ingest never waits on the pool.
- Placement, from the table above: resize and convert on the GPU (a CUDA kernel, NV12 to planar RGB, bilinear), P1 on the GPU,
  P2 on DLA core 0 with GPU fallback, P3 on the GPU (VPI pyramidal LK, CUDA backend). The CPU lane only does what the engines leave:
  P1's YOLOv8 decode and NMS, P2's softmax.
- Workload as arm B: P1 is a 640x640 stretch with no letterbox, RGB scaled by 1/255, the repo decode from arm C, then class-aware
  NMS at 0.25 confidence and 0.7 IoU, at most 300 boxes. P2 is 224x224 with the ImageNet mean and standard deviation per channel, then softmax.
  P3 is LK with a 15x15 window (VPI's CUDA default), 4 levels and arm A's 40x25 grid over the luma plane, which is the grey frame.

Ingest is GStreamer, `filesrc ! qtdemux ! h264parse ! nvv4l2decoder ! video/x-raw(memory:NVMM),format=NV12 ! appsink`, the decoder arm C
already runs on this board. The decoder's surfaces are block linear, so a CPU map of them is not usable, and an `nvvidconv` to system
memory would add a second copy nobody counts. Instead each surface reaches CUDA through `NvBufSurfaceMapEglImage` and
`cuGraphicsEGLRegisterImage`, and one `cuMemcpy2D` per plane moves it into the slot. That is the ingest copy: 1 copy per frame,
1920 x 1080 x 1.5 = 3,110,400 bytes, counted. The clip loops by a flushing seek to the start at end of stream.

How the arm maps to the interface:

- Capacity: ingest free-runs and a full queue blocks its producer. Nothing is dropped.
- Real-time: ingest paces frame `k` to `k/30` s in the arm's own code. A full queue drops its oldest slot index, and each drop counts one for that pipeline.
- Latency: from the slot being published (decoded and copied in) to the end of the pipeline's last stage. Decode is not in it, as in arms A to C.
- `frames_in`: frames ingested in the window.
- `bytes_copied`: the ingest copies plus any copy a stage reports to the copy counter after ingest. The arm's own code copies no pixels after ingest:
  the kernel reads the slot in place, VPI wraps the luma plane in place, and the engines write their outputs to mapped pinned memory
  that the CPU lane reads in place. Not counted, as in arms A to C: what TensorRT does inside an engine (including the GPU to DLA hand-off),
  and VPI's Gaussian pyramid, which copies its input into level 0 on the device (1920x1080 bytes a frame, per VPI's documentation).
  P3 keeps the previous frame's pyramid, not the previous slot.
- An extra line, `copies ingest=<n> after_ingest=<n>`, splits the counter. The driver ignores it.
- `window_start` is created once a frame has left all three pipelines (engines loaded) and `WARMUP_S` has passed.
- A stage or ingest that fails makes the arm exit non-zero without `window_end`. So does a slot still referenced at exit.

Needs CUDA 12.6, TensorRT 10, VPI 3, GStreamer with `nvv4l2decoder`, `nvbufsurface.h` and the EGL headers (both in the Jetson
Multimedia API include directory), and `YOLO_ENGINE` and `RESNET_ENGINE` in the environment. `arm_d_board.sh` checks all of that, builds
the arm, and runs both modes. The include and library directories, `NVCC` and `CUDA_ARCH` (default `sm_87`) can be overridden.

```bash
CLIP=clip.mp4 YOLO_ENGINE=yolov8_gpu.engine RESNET_ENGINE=resnet50_dla.engine ai-cpp-l24/arm_d_board.sh
```

It follows `arm_c_board.sh`'s rules: it refuses to start unless the load is below 1.0, writes only to one `mktemp -d` directory under
`/tmp` that is removed on exit, points config and cache directories into it, and prints each log without its `frame` lines, then the table.

Arm D numbers: see [Results](#results). A one-repeat smoke run on an Orin AGX
built the arm and ran both modes without a failure, with one ingest copy and no copy after ingest per frame. Its 20 s window never reached the end
of the clip, so the loop by seek is still untried. In capacity mode the decoder printed `cbAllocPictureBuffer ErrorInfo = VideoErrorInfo_OutputBufferUnavailable`
once; it did not stop the run. Capacity latencies include the time a slot waits in full queues, so they are not per-stage compute times.

Test it with `pytest ai-cpp-l24/test_arm_d.py`. It needs `g++` with C++20 for the fixture and probes, and runs no CUDA.
The fixture checks every frame a stage reads against the one its slot was published with, so a slot reused while referenced fails the run.

### Arm D placement comparison

`D_PLACEMENT_P2=dla` (default) or `gpu` puts P2's ResNet50 on the DLA or on the GPU, which fuses P2's resize and classify into one GPU stage.
With `gpu`, `arm_d_board.sh` runs `RESNET_GPU_ENGINE` (the `resnet50_gpu` engine `stage_bench.sh` builds) as the ResNet50 engine, and `full_runs_board.sh` sets it.
Any other value exits 2. Every run logs `placement P1=<engine> P2=<engine> P3=<engine>`, and `arm_table.py` labels a non-default placement in the Arm column.
`D_PLACEMENT_P3=gpu` (default) or `pva` runs P3's optical flow on the VPI CUDA or PVA backend. PVA cannot wrap CUDA pointers, so each frame's luma is copied into a U8 image, counted in Bytes/frame.
PVA uses an 11x11 window (the GPU default is 15) and the log line then reads `placement P1=<engine> P2=<engine> P3=pva p3_window=11`. Any other value exits 2.
Ticket [#407](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/issues/407). Arm D only, 75 s clip, one session per board, 3 repeats, load below 1.0 before every run, capacity and real-time modes.
Three placements per board: the default (`P2=dla P3=gpu`, label `d`), `D_PLACEMENT_P2=gpu`, and `D_PLACEMENT_P3=pva` (log line `p3_window=11`). Orin AGX, JetPack 6.2 and Orin NX 16GB Super, JetPack 6.2.

#### Orin AGX capacity

| Arm | Pipeline | fps | p50 ms | p99 ms | Drops | CPU cores | Bytes/frame | Repeats | Status |
|---|---|---|---|---|---|---|---|---|---|
| d | all | 140.0 (139.8-142.1) | - | - | - | 0.35 (0.35-0.35) | 3110400 (3110400-3110400) | 3 | stable |
| d | P1 | - | 48.0 (48.0-48.1) | 48.6 (48.5-48.6) | - | - | - | 3 | stable |
| d | P2 | - | 64.5 (64.4-64.6) | 65.3 (65.0-71.1) | - | - | - | 3 | stable |
| d | P3 | - | 64.8 (64.7-64.8) | 65.4 (65.3-65.5) | - | - | - | 3 | stable |
| d (P1=gpu P2=gpu P3=gpu) | all | 513.7 (512.6-514.6) | - | - | - | 1.05 (1.04-1.06) | 3110400 (3110400-3110400) | 3 | stable |
| d (P1=gpu P2=gpu P3=gpu) | P1 | - | 16.7 (16.6-16.7) | 17.2 (17.0-17.2) | - | - | - | 3 | stable |
| d (P1=gpu P2=gpu P3=gpu) | P2 | - | 16.7 (16.7-16.7) | 17.2 (17.0-17.2) | - | - | - | 3 | stable |
| d (P1=gpu P2=gpu P3=gpu) | P3 | - | 17.8 (17.8-17.8) | 18.5 (18.2-18.5) | - | - | - | 3 | stable |
| d (P1=gpu P2=dla P3=pva) | all | 142.0 (142.0-142.6) | - | - | - | 0.43 (0.43-0.43) | 5184000 (5184000-5184000) | 3 | stable |
| d (P1=gpu P2=dla P3=pva) | P1 | - | 46.8 (46.7-46.8) | 47.2 (47.2-47.3) | - | - | - | 3 | stable |
| d (P1=gpu P2=dla P3=pva) | P2 | - | 63.8 (63.7-63.9) | 64.3 (64.3-72.8) | - | - | - | 3 | unstable (p99 spread over 10%) |
| d (P1=gpu P2=dla P3=pva) | P3 | - | 7.6 (7.6-7.6) | 7.8 (7.8-7.9) | - | - | - | 3 | stable |

#### Orin AGX real-time

| Arm | Pipeline | fps | p50 ms | p99 ms | Drops | CPU cores | Bytes/frame | Repeats | Status |
|---|---|---|---|---|---|---|---|---|---|
| d | all | 90.0 (90.0-90.0) | - | - | - | 0.15 (0.15-0.24) | 3110400 (3110400-3110400) | 3 | unstable (cpu spread over 10%) |
| d | P1 | - | 5.0 (5.0-5.0) | 5.1 (5.1-5.1) | 0 (0-0) | - | - | 3 | stable |
| d | P2 | - | 21.1 (21.1-21.1) | 21.1 (21.1-21.1) | 0 (0-0) | - | - | 3 | stable |
| d | P3 | - | 4.5 (4.5-4.5) | 4.6 (4.6-4.7) | 0 (0-0) | - | - | 3 | stable |
| d (P1=gpu P2=gpu P3=gpu) | all | 90.0 (90.0-90.0) | - | - | - | 0.20 (0.18-0.23) | 3110400 (3110400-3110400) | 3 | unstable (cpu spread over 10%) |
| d (P1=gpu P2=gpu P3=gpu) | P1 | - | 5.6 (5.0-5.6) | 5.7 (5.6-5.7) | 0 (0-0) | - | - | 3 | unstable (p50 spread over 10%) |
| d (P1=gpu P2=gpu P3=gpu) | P2 | - | 5.6 (5.0-5.6) | 5.7 (5.7-5.7) | 0 (0-0) | - | - | 3 | unstable (p50 spread over 10%) |
| d (P1=gpu P2=gpu P3=gpu) | P3 | - | 0.9 (0.9-5.6) | 1.0 (1.0-5.7) | 0 (0-0) | - | - | 3 | unstable (p50, p99 spread over 10%) |
| d (P1=gpu P2=dla P3=pva) | all | 90.0 (90.0-90.0) | - | - | - | 0.26 (0.23-0.35) | 5184000 (5184000-5184000) | 3 | unstable (cpu spread over 10%) |
| d (P1=gpu P2=dla P3=pva) | P1 | - | 5.6 (5.0-5.7) | 5.8 (5.1-5.8) | 0 (0-0) | - | - | 3 | unstable (p50, p99 spread over 10%) |
| d (P1=gpu P2=dla P3=pva) | P2 | - | 18.2 (18.2-21.1) | 18.3 (18.3-21.2) | 0 (0-0) | - | - | 3 | unstable (p50, p99 spread over 10%) |
| d (P1=gpu P2=dla P3=pva) | P3 | - | 4.4 (3.4-4.4) | 4.5 (3.6-4.5) | 0 (0-0) | - | - | 3 | unstable (p50, p99 spread over 10%) |

#### Orin NX capacity

| Arm | Pipeline | fps | p50 ms | p99 ms | Drops | CPU cores | Bytes/frame | Repeats | Status |
|---|---|---|---|---|---|---|---|---|---|
| d | all | 143.9 (141.3-144.9) | - | - | - | 0.43 (0.42-0.44) | 3110400 (3110400-3110400) | 3 | stable |
| d | P1 | - | 50.2 (50.2-50.3) | 50.9 (50.8-50.9) | - | - | - | 3 | stable |
| d | P2 | - | 64.0 (63.9-64.0) | 64.9 (64.8-65.3) | - | - | - | 3 | stable |
| d | P3 | - | 64.4 (64.2-64.4) | 65.3 (65.1-65.3) | - | - | - | 3 | stable |
| d (P1=gpu P2=gpu P3=gpu) | all | 334.6 (332.9-335.1) | - | - | - | 0.87 (0.87-0.87) | 3110400 (3110400-3110400) | 3 | stable |
| d (P1=gpu P2=gpu P3=gpu) | P1 | - | 25.7 (25.7-25.8) | 26.2 (26.1-26.3) | - | - | - | 3 | stable |
| d (P1=gpu P2=gpu P3=gpu) | P2 | - | 26.0 (26.0-26.1) | 26.5 (26.3-26.6) | - | - | - | 3 | stable |
| d (P1=gpu P2=gpu P3=gpu) | P3 | - | 27.4 (27.3-27.5) | 28.0 (27.8-28.1) | - | - | - | 3 | stable |
| d (P1=gpu P2=dla P3=pva) | all | 149.5 (147.4-161.5) | - | - | - | 0.54 (0.54-0.57) | 5184000 (5184000-5184000) | 3 | stable |
| d (P1=gpu P2=dla P3=pva) | P1 | - | 47.9 (47.5-48.0) | 48.9 (48.8-53.0) | - | - | - | 3 | stable |
| d (P1=gpu P2=dla P3=pva) | P2 | - | 62.3 (62.2-62.3) | 64.7 (64.3-67.3) | - | - | - | 3 | stable |
| d (P1=gpu P2=dla P3=pva) | P3 | - | 9.8 (9.8-9.9) | 11.4 (11.3-11.4) | - | - | - | 3 | stable |

#### Orin NX real-time

| Arm | Pipeline | fps | p50 ms | p99 ms | Drops | CPU cores | Bytes/frame | Repeats | Status |
|---|---|---|---|---|---|---|---|---|---|
| d | all | 90.0 (90.0-90.0) | - | - | - | 0.27 (0.24-0.33) | 3110400 (3110400-3110400) | 3 | unstable (cpu spread over 10%) |
| d | P1 | - | 10.3 (10.2-10.3) | 10.5 (10.4-10.5) | 0 (0-0) | - | - | 3 | stable |
| d | P2 | - | 15.9 (15.9-16.0) | 16.0 (16.0-16.1) | 0 (0-0) | - | - | 3 | stable |
| d | P3 | - | 1.4 (1.4-1.4) | 1.6 (1.5-1.6) | 0 (0-0) | - | - | 3 | stable |
| d (P1=gpu P2=gpu P3=gpu) | all | 90.0 (90.0-90.0) | - | - | - | 0.23 (0.23-0.31) | 3110400 (3110400-3110400) | 3 | unstable (cpu spread over 10%) |
| d (P1=gpu P2=gpu P3=gpu) | P1 | - | 10.3 (10.3-10.3) | 10.4 (10.4-10.4) | 0 (0-0) | - | - | 3 | stable |
| d (P1=gpu P2=gpu P3=gpu) | P2 | - | 2.2 (2.2-2.2) | 2.2 (2.2-2.3) | 0 (0-0) | - | - | 3 | stable |
| d (P1=gpu P2=gpu P3=gpu) | P3 | - | 3.1 (3.0-3.1) | 3.2 (3.2-3.2) | 0 (0-0) | - | - | 3 | stable |
| d (P1=gpu P2=dla P3=pva) | all | 90.0 (90.0-90.0) | - | - | - | 0.30 (0.27-0.30) | 5184000 (5184000-5184000) | 3 | stable |
| d (P1=gpu P2=dla P3=pva) | P1 | - | 9.3 (7.5-9.3) | 9.4 (9.4-9.4) | 0 (0-0) | - | - | 3 | unstable (p50 spread over 10%) |
| d (P1=gpu P2=dla P3=pva) | P2 | - | 16.1 (16.1-20.7) | 16.2 (16.2-20.7) | 0 (0-0) | - | - | 3 | unstable (p50, p99 spread over 10%) |
| d (P1=gpu P2=dla P3=pva) | P3 | - | 5.0 (4.5-5.0) | 5.1 (5.0-5.1) | 0 (0-0) | - | - | 3 | stable |

P2 on the GPU raises arm D capacity on both boards, 140.0 to 513.7 fps on the Orin AGX and 143.9 to 334.6 fps on the Orin NX, and cuts P2 real-time p50 from 21.1 to 5.6 ms on the Orin AGX and from 15.9 to 2.2 ms on the Orin NX. The DLA lane limits arm D capacity.

P3 on the PVA leaves capacity about where the default is, 142.0 fps on the Orin AGX and 149.5 (147.4-161.5) on the Orin NX, and adds a U8 copy: Bytes/frame goes from 3110400 to 5184000. P3 real-time p50 on the Orin NX goes from 1.4 to 5.0 ms.

The default placement did not visibly move with the extra PVA lane present: the earlier arm D rows are 140.7 fps on the Orin AGX and 149.8 fps on the Orin NX, against 140.0 and 143.9 here.

Not measured: P2 on the GPU together with P3 on the PVA, a load heavier than three pipelines, other clips. Each board is a single session. No cause is claimed beyond what the tables show.

## Results

Full protocol from [#338](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/issues/338) on one Orin AGX, JetPack 6.2, MAXN as found: every arm in both modes,
3 repeats of 10 s warm-up and 60 s measured, median with range. One session, from the tree at the head of [#384](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/pull/384), for [#345](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/issues/345). All 24 repeats completed.

```bash
CLIP=clip.mp4 YOLO_ONNX=yolov8s.onnx RESNET_ONNX=resnet50-v1-12.onnx YOLO_WEIGHTS=yolov8s.pt RESNET_WEIGHTS=resnet50-11ad3fa6.pth \
    ai-cpp-l24/full_runs_board.sh
```

It builds the YOLOv8s FP16 GPU engine and the ResNet50 FP16 DLA engine once, installs arm A and B's Python packages into its scratch directory,
and runs arms a, b, c, d in that order, one at a time, waiting for the load to drop below 1.0 between runs. A failing arm is reported and the next one still runs.
It writes only to one `mktemp -d` directory under `/tmp`, removed on exit, and prints one table at the end.

### Capacity

| Arm | Pipeline | fps | p50 ms | p99 ms | Drops | CPU cores | Bytes/frame | Repeats | Status |
|---|---|---|---|---|---|---|---|---|---|
| a | all | 155.0 (154.9-155.1) | - | - | - | 7.16 (7.14-7.18) | 417241 (413864-420899) | 3 | stable |
| a | P1 | - | 32.8 (32.6-32.9) | 36.6 (36.2-37.3) | - | - | - | 3 | stable |
| a | P2 | - | 20.2 (20.0-20.3) | 23.8 (22.8-24.0) | - | - | - | 3 | stable |
| a | P3 | - | 5.3 (5.2-5.3) | 11.4 (11.1-11.8) | - | - | - | 3 | stable |
| b | all | 180.9 (180.8-181.3) | - | - | - | 6.74 (6.71-6.78) | 764697 (759248-765388) | 3 | stable |
| b | P1 | - | 13.4 (13.4-13.4) | 15.2 (15.2-15.3) | - | - | - | 3 | stable |
| b | P2 | - | 20.9 (20.9-20.9) | 25.8 (25.7-25.9) | - | - | - | 3 | stable |
| b | P3 | - | 5.1 (5.0-5.1) | 11.2 (10.7-11.2) | - | - | - | 3 | stable |
| c | all | 83.8 (83.8-83.9) | - | - | - | 1.28 (1.27-1.30) | 4902930 (4902928-4902932) | 3 | stable |
| c | P1 | - | 13.4 (13.3-16.3) | 23.1 (23.0-40.7) | - | - | - | 3 | unstable (p50, p99 spread over 10%) |
| c | P2 | - | 52.9 (52.9-53.0) | 53.7 (53.6-53.7) | - | - | - | 3 | stable |
| c | P3 | - | 16.7 (15.1-16.8) | 19.1 (18.8-19.5) | - | - | - | 3 | unstable (p50 spread over 10%) |
| d | all | 140.4 (139.9-140.5) | - | - | - | 0.35 (0.35-0.36) | 3110400 (3110400-3110400) | 3 | stable |
| d | P1 | - | 48.1 (48.0-48.1) | 48.6 (48.5-48.7) | - | - | - | 3 | stable |
| d | P2 | - | 64.5 (64.4-64.6) | 65.2 (65.0-65.3) | - | - | - | 3 | stable |
| d | P3 | - | 64.8 (64.6-64.9) | 65.5 (65.2-65.5) | - | - | - | 3 | stable |

### Real-time

| Arm | Pipeline | fps | p50 ms | p99 ms | Drops | CPU cores | Bytes/frame | Repeats | Status |
|---|---|---|---|---|---|---|---|---|---|
| a | all | 88.2 (88.1-88.3) | - | - | - | 4.01 (3.97-4.06) | 1310884 (1308152-1317031) | 3 | stable |
| a | P1 | - | 30.0 (29.7-30.1) | 32.1 (32.0-32.3) | 107 (98-111) | - | - | 3 | unstable (drops spread over 10%) |
| a | P2 | - | 19.4 (19.3-19.4) | 21.3 (21.0-21.4) | 0 (0-0) | - | - | 3 | stable |
| a | P3 | - | 5.4 (5.3-5.4) | 12.7 (12.2-12.7) | 0 (0-0) | - | - | 3 | stable |
| b | all | 90.0 (90.0-90.0) | - | - | - | 2.93 (2.93-3.00) | 1383967 (1383967-1383967) | 3 | stable |
| b | P1 | - | 12.6 (12.5-12.6) | 13.4 (13.3-13.4) | 0 (0-0) | - | - | 3 | stable |
| b | P2 | - | 20.4 (20.4-20.5) | 21.7 (21.6-21.8) | 0 (0-0) | - | - | 3 | stable |
| b | P3 | - | 5.1 (5.1-5.1) | 11.4 (11.2-11.5) | 0 (0-0) | - | - | 3 | stable |
| c | all | 90.0 (90.0-90.0) | - | - | - | 1.36 (1.35-1.43) | 4900000 (4900000-4900000) | 3 | stable |
| c | P1 | - | 15.2 (11.2-15.3) | 20.4 (20.3-20.6) | 0 (0-0) | - | - | 3 | unstable (p50 spread over 10%) |
| c | P2 | - | 22.4 (22.3-27.4) | 32.0 (31.9-32.1) | 0 (0-0) | - | - | 3 | unstable (p50 spread over 10%) |
| c | P3 | - | 20.1 (20.0-20.3) | 21.9 (21.7-22.0) | 0 (0-0) | - | - | 3 | stable |
| d | all | 90.0 (90.0-90.0) | - | - | - | 0.23 (0.19-0.30) | 3110400 (3110400-3110400) | 3 | unstable (cpu spread over 10%) |
| d | P1 | - | 6.4 (6.4-6.4) | 6.6 (6.5-6.6) | 0 (0-0) | - | - | 3 | stable |
| d | P2 | - | 18.0 (17.9-18.0) | 18.0 (18.0-18.1) | 0 (0-0) | - | - | 3 | stable |
| d | P3 | - | 1.2 (1.1-1.2) | 1.3 (1.3-1.3) | 0 (0-0) | - | - | 3 | stable |

One session, 3 repeats, 60 s windows. Spread above 10% of the median is labelled unstable, as in the table. Real-time fps of 90.0 is the cap (3 pipelines at 30 fps).
Bytes/frame is counted per arm by the definitions in each arm's section above, so it compares what each arm's counter sees, not total memory traffic.

### A to B

Engine format alone, same three processes. In capacity B is faster, 180.9 against 155.0 fps, and P1 p50 falls from 32.8 to 13.4 ms.
P2 p50 is slightly higher on B, 20.9 against 20.2 ms; B runs it on the DLA. P3 is the same CPU code and barely moves, 5.3 and 5.1 ms.
In real-time A drops 107 P1 frames (98-111, unstable) and B drops none. Why bytes/frame is higher on B, 764697 against 417241: not measured.

### B to D

Convergence alone, same engines. D has the lowest CPU of the four arms, 0.35 cores in capacity and 0.23 in real-time (that figure unstable),
and in real-time the lowest latencies: P1 6.4 ms against 12.6 on B, P2 18.0 against 20.4, P3 1.2 against 5.1, with no drops.
D's capacity throughput is lower than A's and B's: 140.4 fps against 155.0 and 180.9. D does not win capacity.
Its capacity P2 and P3 p99 sit near 65 ms. D's capacity latencies include the time a slot waits in full queues, so they are not per-stage costs.
Why D's capacity fps is below B's: not measured. D's 3110400 bytes/frame is its one counted ingest copy; B's counter covers different copies.

### B to C

DeepStream at equal engines. On the 75 s clip C's capacity row as measured here, 83.8 fps and 1.28 CPU cores against 180.9 and 6.74 on B, was an artifact (the fixed row is 169.0 fps labelled `stream stalled after 30 s`, see [Clip loop](#clip-loop)): after [#408](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/pull/408) such a row is computed over the streamed seconds and labelled, and the Orin NX second full session reads 187.6 fps labelled `stream stalled after 26 s` on the 75 s clip, see [Orin NX 16GB Super results](#orin-nx-16gb-super-results). C stopped delivering frames at end of stream about 29 s into the window and the fps divides by the full 60 s. On the 480 s clip C streams all 60 s and is 168.7 fps on 2.60 cores, see [Clip loop](#clip-loop). A, B and D did not change with the clip.
Its P1 and P3 capacity latencies are unstable across repeats (P1 p99 23.0 to 40.7 ms), and P2 p50 is 52.9 ms against 20.9 on B.
C carries the VIC copy in P3 described under [Arm C](#arm-c-deepstream-71), measured earlier at about 7.7% of capacity fps. On the 480 s clip C is 168.7 fps against 180.9 on B; the 75 s clip row is not a measure of C's capacity.
In real-time all of B, C and D hold 90.0 fps with no drops. C's P1 and P2 p50 are unstable, and its P3 p50 is 20.1 ms against 5.1 on B.

### Clip loop

[#374](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/issues/374): the 75 s clip above against a 480 s clip made with `-stream_loop 8`, one Orin AGX, JetPack 6.2, MAXN,
3 repeats, median. Arms a and b ran in one board job and arms c and d in a second, each job rebuilding, so compare the two clips inside an arm, not across arms.
Cells are 75 s clip then 480 s clip; `-` is not recorded here.

| Mode | Arm | fps | CPU cores | P1 p50 ms | P2 p50 ms | P3 p50 ms |
|---|---|---|---|---|---|---|
| capacity | a | 155.3, 153.6 | 7.18, 7.21 | 32.9, 33.0 | 20.1, 20.2 | 5.2, 5.3 |
| capacity | b | 181.8, 180.7 | 6.77, 6.80 | 13.4, 13.4 | 20.9, 20.9 | 5.0, 5.0 |
| capacity | c | 83.9, 168.7 | 1.33, 2.60 | 13.0, 13.6 | 53.0, 53.0 | 16.5, 16.6 |
| capacity | d | 140.7, 140.1 | 0.35, 0.33 | 48.0, 48.0 | 64.4, 64.3 | 64.7, 64.6 |
| realtime | a | 88.1, 88.1 | 3.99, 4.03 | 30.2, 30.0 | 19.4, 19.3 | - |
| realtime | b | 90.0, 90.0 | 2.96, 2.93 | 12.5, 12.5 | - | - |
| realtime | c | 90.0, 90.0 | 1.41, 1.37 | 11.4, 15.2 | 27.3, 27.3 | 20.2, 20.1 |
| realtime | d | 90.0, 90.0 | 0.20, 0.24 | 6.4, 6.4 | - | 1.2, 1.2 |

- Arms a, b and d: no clip effect we can see in either mode. Capacity fps is within about 1% and the p50 latencies within 0.4 ms.
- Real-time: no effect on any arm. The 75 s file ends after the 70 s window. C's real-time P1 p50 is bimodal, 11.2 to 15.4 ms across repeats on both clips, so that difference is not a clip effect; d's real-time CPU cores are unstable.
- Arm C in capacity: the table values are as measured, 83.9 and 168.7 fps (both stable), 1.33 and 2.60 cores, but the 75 s clip column is not a loop cost. P1 p99 goes 17.5 to 40.7 ms, and P1 is unstable on both clips (p99 range 17.4 to 40.7).
- Timeline: the per-second `timeline second=N frames=K` lines for arm C in capacity mode on the 75 s clip, one Orin AGX, JetPack 6.2, 3 repeats, show 56 or 57 frames per second for seconds 0 to 28, 42 to 48 at second 29, then 0 for seconds 30 to 60. That holds with `LOOP_METHOD=file_loop` and with `LOOP_METHOD=seek`; the seek fired once (`loop_seeks count=1`) and no `restart_ms` line was printed. On the 480 s clip it is 56 or 57 per second for all 60 s. In real-time mode it is a steady 30 per second for 60 s on both clips.
- So on the 75 s clip arm C stops delivering frames at end of stream and does not loop inside the window, and the fps divides about 1,700 frames by the full 60 s per pipeline: 3 pipelines at 28 per second is 84, against 3 at 56 per second, 168, on the 480 s clip. The 168.7 fps, 2.60 cores row is the one where C streams all 60 s. Why `nvurisrcbin` stops at end of stream: not measured.
- The 480 s clip still repeats the 57 s source every 57 s, so the 480 s clip removes the file end from the window, not repeated content.

#### Arm C after the end-of-stream fix, 75 s clip

[#404](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/issues/404): arm C only, one Orin AGX, JetPack 6.2, one session, 3 repeats, on the code of [#408](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/pull/408), once per loop method. The tables are arm C after the end-of-stream fix, 75 s clip, with `file_loop` (the default).
The capacity log carries `window_truncated streamed_s=29.763 reason=stall`, `stall_state state=PLAYING` and `loop_seeks count=0`.

| Arm | Pipeline | fps | p50 ms | p99 ms | Drops | CPU cores | Bytes/frame | Repeats | Status |
|---|---|---|---|---|---|---|---|---|---|
| c | all | 169.0 (168.9-169.1) | - | - | - | 1.28 (1.28-1.29) | 4902927 (4900005-4902930) | 3 | stream stalled after 30 s |
| c | P1 | - | 10.7 (10.5-12.9) | 17.4 (17.3-17.4) | - | - | - | 3 | stream stalled after 30 s |
| c | P2 | - | 53.0 (53.0-53.0) | 53.4 (53.4-53.5) | - | - | - | 3 | stream stalled after 30 s |
| c | P3 | - | 15.2 (14.8-16.6) | 19.1 (19.0-19.1) | - | - | - | 3 | stream stalled after 30 s |

Real-time, `file_loop`:

| Arm | Pipeline | fps | p50 ms | p99 ms | Drops | CPU cores | Bytes/frame | Repeats | Status |
|---|---|---|---|---|---|---|---|---|---|
| c | all | 90.0 (90.0-90.0) | - | - | - | 1.39 (1.37-1.41) | 4900000 (4898848-4900000) | 3 | stable |
| c | P1 | - | 15.2 (11.2-15.2) | 20.3 (20.0-20.4) | 0 (0-0) | - | - | 3 | unstable (p50 spread over 10%) |
| c | P2 | - | 27.3 (22.4-27.4) | 31.9 (31.8-32.0) | 0 (0-0) | - | - | 3 | unstable (p50 spread over 10%) |
| c | P3 | - | 20.2 (20.1-20.2) | 21.7 (21.7-22.0) | 0 (0-0) | - | - | 3 | stable |

Capacity, `probe`, all row:

| Arm | Pipeline | fps | p50 ms | p99 ms | Drops | CPU cores | Bytes/frame | Repeats | Status |
|---|---|---|---|---|---|---|---|---|---|
| c | all | 169.0 (168.9-169.0) | - | - | - | 1.30 (1.30-1.32) | 4900007 (4900007-4901686) | 3 | stream stalled after 30 s |

On the Orin AGX the 75 s clip also stops delivering frames after about 30 s. The row is now labelled `stream stalled after 30 s`, and its 169.0 fps agrees with the 168.7 measured on the 480 s clip. Real-time stays 90.0 fps.
The `probe` method logged `loop_seeks count=1`, `loop restart_ms=17.036` and `loop_resume seek_t_s=29.775 frames_after_1s=3 frames_after_5s=3`: the restart delivers three frames and delivery stops again. The cause of the stall is not measured.

Not verified: DeepStream hand-tuning, INT8, power mode and clocks, accuracy, one clip, boards other than the Orin AGX and the Orin NX 16GB Super, other JetPack versions, repeats beyond 3, repeated content (the 57 s seam), why arm C stops delivering frames on the 75 s clip, why the `probe` restart delivers only 3 frames, DLA placement on boards other than the Orin AGX, other JetPack or TensorRT versions and repeated builds ([#373](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/issues/373)).


### Orin AGX full session, 118 s clip

[#415](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/issues/415): all four arms on the two-source clip from [Clip](#clip), same Orin AGX, JetPack 6.2, 3 repeats of 10 s warm-up and 60 s measured, one session.
Arm C capacity rows carry `window_truncated streamed_s=52.699 / 52.760 / 52.704 reason=stall`.

#### AGX capacity, 118 s clip

| Arm | Pipeline | fps | p50 ms | p99 ms | Drops | CPU cores | Bytes/frame | Repeats | Status |
|---|---|---|---|---|---|---|---|---|---|
| a | all | 156.1 (155.5-156.6) | - | - | - | 7.12 (7.12-7.13) | 412470 (408077-415228) | 3 | stable |
| a | P1 | - | 33.1 (32.5-33.2) | 36.7 (36.4-37.3) | - | - | - | 3 | stable |
| a | P2 | - | 20.0 (19.9-20.2) | 23.0 (22.9-23.1) | - | - | - | 3 | stable |
| a | P3 | - | 5.1 (5.1-5.2) | 11.2 (10.6-11.8) | - | - | - | 3 | unstable (p99 spread over 10%) |
| b | all | 182.0 (181.9-182.1) | - | - | - | 6.64 (6.64-6.67) | 758274 (750192-759322) | 3 | stable |
| b | P1 | - | 13.4 (13.4-13.5) | 15.0 (14.7-15.5) | - | - | - | 3 | stable |
| b | P2 | - | 20.9 (20.8-20.9) | 25.6 (25.6-25.8) | - | - | - | 3 | stable |
| b | P3 | - | 5.0 (5.0-5.0) | 10.2 (10.1-10.6) | - | - | - | 3 | stable |
| c | all | 168.8 (168.7-168.9) | - | - | - | 2.27 (2.27-2.27) | 4901655 (4901655-4901656) | 3 | stream stalled after 53 s |
| c | P1 | - | 13.4 (12.8-13.7) | 23.0 (17.4-40.8) | - | - | - | 3 | stream stalled after 53 s |
| c | P2 | - | 53.0 (53.0-53.0) | 53.6 (53.6-53.8) | - | - | - | 3 | stream stalled after 53 s |
| c | P3 | - | 16.8 (16.6-16.8) | 19.5 (19.1-19.6) | - | - | - | 3 | stream stalled after 53 s |
| d | all | 140.1 (140.1-140.1) | - | - | - | 0.35 (0.34-0.36) | 3110400 (3110400-3110400) | 3 | stable |
| d | P1 | - | 48.0 (48.0-48.1) | 48.6 (48.5-48.7) | - | - | - | 3 | stable |
| d | P2 | - | 64.5 (64.4-64.5) | 65.3 (65.3-65.6) | - | - | - | 3 | stable |
| d | P3 | - | 64.8 (64.7-64.8) | 65.4 (65.4-65.5) | - | - | - | 3 | stable |

#### AGX real-time, 118 s clip

| Arm | Pipeline | fps | p50 ms | p99 ms | Drops | CPU cores | Bytes/frame | Repeats | Status |
|---|---|---|---|---|---|---|---|---|---|
| a | all | 88.0 (88.0-88.2) | - | - | - | 3.96 (3.96-4.00) | 1305315 (1303948-1313510) | 3 | stable |
| a | P1 | - | 30.2 (29.9-30.3) | 32.2 (32.0-32.7) | 115 (103-117) | - | - | 3 | unstable (drops spread over 10%) |
| a | P2 | - | 19.4 (19.4-19.4) | 21.2 (21.2-21.3) | 0 (0-0) | - | - | 3 | stable |
| a | P3 | - | 5.4 (5.4-5.4) | 12.6 (12.5-13.3) | 0 (0-0) | - | - | 3 | stable |
| b | all | 90.0 (90.0-90.0) | - | - | - | 3.11 (2.89-3.12) | 1383855 (1383855-1383855) | 3 | stable |
| b | P1 | - | 12.5 (12.5-12.6) | 13.3 (13.3-13.3) | 0 (0-0) | - | - | 3 | stable |
| b | P2 | - | 20.3 (20.3-20.4) | 21.7 (21.6-21.8) | 0 (0-0) | - | - | 3 | stable |
| b | P3 | - | 5.2 (5.1-5.2) | 11.5 (10.7-11.8) | 0 (0-0) | - | - | 3 | stable |
| c | all | 90.0 (90.0-90.0) | - | - | - | 1.39 (1.34-1.49) | 4900000 (4900000-4900000) | 3 | unstable (cpu spread over 10%) |
| c | P1 | - | 15.2 (15.1-15.3) | 20.4 (20.0-20.5) | 0 (0-0) | - | - | 3 | stable |
| c | P2 | - | 27.1 (22.3-27.2) | 32.0 (31.8-32.0) | 0 (0-0) | - | - | 3 | unstable (p50 spread over 10%) |
| c | P3 | - | 20.0 (17.7-20.3) | 22.0 (21.8-22.3) | 0 (0-0) | - | - | 3 | unstable (p50 spread over 10%) |
| d | all | 90.0 (90.0-90.0) | - | - | - | 0.16 (0.15-0.23) | 3110400 (3110400-3110400) | 3 | unstable (cpu spread over 10%) |
| d | P1 | - | 6.4 (6.3-6.4) | 6.5 (6.5-6.6) | 0 (0-0) | - | - | 3 | stable |
| d | P2 | - | 18.0 (18.0-18.0) | 18.0 (18.0-18.1) | 0 (0-0) | - | - | 3 | stable |
| d | P3 | - | 1.1 (1.1-1.1) | 1.2 (1.2-1.3) | 0 (0-0) | - | - | 3 | stable |

Arm C reads about 56 frames per second per pipeline, so warm-up and window need about 3,940 frames and the clip has 3538: it still reaches the end of the file, now after 53 s instead of 30 s.
Its 168.8 fps agrees with the 168.7 on the 480 s clip. Its CPU cores are averaged over the full 60 s window, not the streamed seconds, so 2.27 is low against the 2.60 there.
Arm B averages 60.7 fps per pipeline, so it rewinds and replays the start of the clip inside the window. Arm A averages 52.0, right at the limit; per-pipeline rewinds were not logged.

## Orin NX 16GB Super results

Ticket [#401](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/issues/401). Orin NX 16GB Super, JetPack 6.2, with the same scripts as the Orin AGX tables above and nothing tuned for the board.
Protocol: every arm in both modes, 3 repeats of 10 s warm-up and 60 s measured, median with range. The board is run as found: the power mode is not changed and the load is checked below 1.0 before every run.
Whatever the scripts do not support on this board (arm C, DLA or PVA placement, memory limits) is recorded here as it fails. The capacity, real-time, stage timings, PVA split and contention tables are measured.

### NX capacity

| Arm | Pipeline | fps | p50 ms | p99 ms | Drops | CPU cores | Bytes/frame | Repeats | Status |
|---|---|---|---|---|---|---|---|---|---|
| a | all | 110.0 (109.7-110.1) | - | - | - | 6.04 (6.04-6.06) | 462435 (461630-463445) | 3 | stable |
| a | P1 | - | 45.0 (45.0-45.1) | 51.9 (51.2-52.9) | - | - | - | 3 | stable |
| a | P2 | - | 25.6 (25.6-25.7) | 32.5 (32.1-32.5) | - | - | - | 3 | stable |
| a | P3 | - | 9.2 (9.1-9.2) | 16.8 (16.7-18.1) | - | - | - | 3 | stable |
| b | all | 137.0 (136.3-137.0) | - | - | - | 5.78 (5.78-5.79) | 864397 (859878-867986) | 3 | stable |
| b | P1 | - | 18.7 (18.6-18.7) | 24.2 (23.8-24.5) | - | - | - | 3 | stable |
| b | P2 | - | 19.3 (19.3-19.3) | 25.4 (25.4-25.4) | - | - | - | 3 | stable |
| b | P3 | - | 9.1 (8.9-9.1) | 16.4 (15.8-16.7) | - | - | - | 3 | stable |
| c (75 s clip, stream stops at end of stream) | all | 80.8 (80.7-80.8) | - | - | - | 1.41 (1.39-1.41) | 4904331 (4903041-4904793) | 3 | stable |
| c (75 s clip, stream stops at end of stream) | P1 | - | 15.8 (15.8-16.8) | 17.8 (17.8-39.5) | - | - | - | 3 | unstable (p99 spread over 10%) |
| c (75 s clip, stream stops at end of stream) | P2 | - | 47.4 (47.2-47.5) | 48.7 (48.6-50.4) | - | - | - | 3 | stable |
| c (75 s clip, stream stops at end of stream) | P3 | - | 19.8 (19.6-35.8) | 22.5 (22.3-39.7) | - | - | - | 3 | unstable (p50, p99 spread over 10%) |
| c (480 s clip) | all | 187.2 (187.1-187.3) | - | - | - | 3.20 (3.19-3.31) | 4900200 (4900000-4900554) | 3 | stable |
| c (480 s clip) | P1 | - | 16.4 (16.2-17.0) | 32.6 (18.0-39.5) | - | - | - | 3 | unstable (p99 spread over 10%) |
| c (480 s clip) | P2 | - | 47.6 (47.4-47.6) | 49.4 (48.7-50.4) | - | - | - | 3 | stable |
| c (480 s clip) | P3 | - | 19.8 (19.8-19.9) | 36.1 (22.6-53.6) | - | - | - | 3 | unstable (p99 spread over 10%) |
| d | all | 149.8 (143.4-151.5) | - | - | - | 0.44 (0.43-0.46) | 3110400 (3110400-3110400) | 3 | stable |
| d | P1 | - | 49.9 (49.9-50.0) | 50.5 (50.5-50.6) | - | - | - | 3 | stable |
| d | P2 | - | 63.6 (63.6-63.6) | 65.4 (64.6-65.5) | - | - | - | 3 | stable |
| d | P3 | - | 64.0 (64.0-64.0) | 64.8 (64.7-64.8) | - | - | - | 3 | stable |

### NX real-time

| Arm | Pipeline | fps | p50 ms | p99 ms | Drops | CPU cores | Bytes/frame | Repeats | Status |
|---|---|---|---|---|---|---|---|---|---|
| a | all | 79.8 (79.8-79.9) | - | - | - | 4.56 (4.43-4.56) | 967324 (966640-970739) | 3 | stable |
| a | P1 | - | 43.2 (43.2-43.3) | 47.7 (47.1-47.9) | 610 (605-610) | - | - | 3 | stable |
| a | P2 | - | 24.8 (24.7-25.1) | 27.5 (27.3-27.5) | 0 (0-0) | - | - | 3 | stable |
| a | P3 | - | 9.4 (9.4-9.5) | 21.8 (21.4-22.4) | 0 (0-0) | - | - | 3 | stable |
| b | all | 90.0 (90.0-90.0) | - | - | - | 3.55 (3.51-3.71) | 1383967 (1383967-1383967) | 3 | stable |
| b | P1 | - | 18.0 (17.9-18.0) | 24.3 (24.1-24.3) | 0 (0-0) | - | - | 3 | stable |
| b | P2 | - | 18.9 (18.9-18.9) | 27.4 (27.4-27.5) | 0 (0-0) | - | - | 3 | stable |
| b | P3 | - | 9.2 (9.2-9.2) | 18.4 (18.2-18.5) | 0 (0-0) | - | - | 3 | stable |
| c (75 s clip, stream stops at end of stream) | all | 90.0 (90.0-90.0) | - | - | - | 1.54 (1.48-1.56) | 4900000 (4900000-4900000) | 3 | stable |
| c (75 s clip, stream stops at end of stream) | P1 | - | 14.3 (14.2-18.7) | 23.6 (23.5-23.7) | 0 (0-0) | - | - | 3 | unstable (p50 spread over 10%) |
| c (75 s clip, stream stops at end of stream) | P2 | - | 25.2 (25.2-25.2) | 29.7 (29.7-29.7) | 0 (0-0) | - | - | 3 | stable |
| c (75 s clip, stream stops at end of stream) | P3 | - | 22.1 (21.9-22.2) | 24.7 (24.7-24.8) | 0 (0-0) | - | - | 3 | stable |
| c (480 s clip) | all | 90.0 (90.0-90.0) | - | - | - | 1.48 (1.45-1.61) | 4900000 (4900000-4900000) | 3 | unstable (cpu spread over 10%) |
| c (480 s clip) | P1 | - | 18.8 (14.3-19.3) | 23.6 (23.4-24.1) | 0 (0-0) | - | - | 3 | unstable (p50 spread over 10%) |
| c (480 s clip) | P2 | - | 25.2 (20.6-25.2) | 29.8 (29.7-29.8) | 0 (0-0) | - | - | 3 | unstable (p50 spread over 10%) |
| c (480 s clip) | P3 | - | 22.1 (19.4-22.6) | 25.0 (24.6-25.2) | 0 (0-0) | - | - | 3 | unstable (p50 spread over 10%) |
| d | all | 90.0 (90.0-90.0) | - | - | - | 0.24 (0.23-0.26) | 3110400 (3110400-3110400) | 3 | unstable (cpu spread over 10%) |
| d | P1 | - | 10.2 (10.1-10.2) | 10.4 (10.4-10.4) | 0 (0-0) | - | - | 3 | stable |
| d | P2 | - | 15.9 (15.9-15.9) | 16.0 (16.0-16.0) | 0 (0-0) | - | - | 3 | stable |
| d | P3 | - | 1.4 (1.4-1.4) | 1.5 (1.5-1.6) | 0 (0-0) | - | - | 3 | stable |

One session, 3 repeats; the run is as found on the board, and DLA core 0 existed. The ResNet50 DLA placement line matched the Orin AGX: `DLA 2 fused subgraphs, GPU 1 layers (Reformat and NoOp not counted); build log: 9 layers switched to GPU`.

In capacity the first session ran at 110.0 (A), 137.0 (B), 187.2 (C, 480 s clip) and 149.8 (D) fps on 6.04, 5.78, 3.20 and 0.44 CPU cores. The second full session, all four arms on the 75 s clip, ran at 110.5 (A), 136.7 (B), 187.6 (C) and 142.7 (D) fps on 6.06, 5.79, 1.40 and 0.43 CPU cores. Arm C on the 75 s clip now agrees with the 480 s clip, 187.6 against 187.2, because the row is computed over the streamed seconds ([#408](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/pull/408)); on the NX the 75 s clip stops after 26 s of streaming. No cause is claimed for the stop. In the first session the capacity ranking is read from the 480 s clip row for arm C: 187.2 fps against A 110.0, B 137.0 and D 149.8. The 480 s clip repeats the 57 s source, and arms D, A and B were measured on the 75 s clip, so that comparison is not like for like on the clip; no cause is claimed. In the second session all four arms are on the same 75 s clip. In real-time B, C and D hold 90.0 fps with 3.55, 1.48 (C, 480 s clip) and 0.24 cores, A drops to 79.8 fps on 4.56 cores, and only A drops frames, 610 on P1. D has the lowest p50 on all three pipelines in real-time (10.2, 15.9 and 1.4 ms); D's capacity latencies are queue-bound. The cells labelled unstable are D's real-time cpu, C's capacity P1 p99 and P3 p99 on the 480 s clip, C's real-time cpu and P1, P2 and P3 p50 on the 480 s clip, and on the 75 s clip C's capacity P1 p99 and P3 p50 and p99 and real-time P1 p50. The 80.8 fps arm C capacity row on the 75 s clip in the first session was measured before [#408](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/pull/408): arm C stops delivering frames at end of stream and the fps divided by the full window, see [Clip loop](#clip-loop). The second session labels that row `stream stalled after 26 s` and reads 187.6 fps.

### NX second full session, fixed arm C

Same board, JetPack 6.2 and scripts, run after [#408](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/pull/408): all four arms on the 75 s clip, 3 repeats of 10 s warm-up and 60 s measured. Arm C capacity rows carry `window_truncated streamed_s=25.924 / 25.859 / 25.800 reason=stall`.

#### Capacity

| Arm | Pipeline | fps | p50 ms | p99 ms | Drops | CPU cores | Bytes/frame | Repeats | Status |
|---|---|---|---|---|---|---|---|---|---|
| a | all | 110.5 (110.1-110.7) | - | - | - | 6.06 (6.05-6.07) | 460584 (460498-462990) | 3 | stable |
| a | P1 | - | 45.2 (45.0-45.3) | 51.3 (50.4-52.0) | - | - | - | 3 | stable |
| a | P2 | - | 25.4 (25.2-25.4) | 31.6 (30.9-32.2) | - | - | - | 3 | stable |
| a | P3 | - | 9.1 (9.1-9.3) | 16.9 (16.7-17.2) | - | - | - | 3 | stable |
| b | all | 136.7 (136.7-136.8) | - | - | - | 5.79 (5.78-5.80) | 862602 (860702-867005) | 3 | stable |
| b | P1 | - | 18.7 (18.6-18.8) | 24.1 (23.9-24.2) | - | - | - | 3 | stable |
| b | P2 | - | 19.3 (19.3-19.4) | 26.2 (24.9-26.4) | - | - | - | 3 | stable |
| b | P3 | - | 9.0 (9.0-9.0) | 16.2 (16.2-16.3) | - | - | - | 3 | stable |
| c | all | 187.6 (187.4-187.7) | - | - | - | 1.40 (1.40-1.41) | 4904318 (4903037-4904334) | 3 | stream stalled after 26 s |
| c | P1 | - | 16.1 (16.0-17.0) | 18.0 (17.4-39.5) | - | - | - | 3 | stream stalled after 26 s |
| c | P2 | - | 47.5 (47.3-47.6) | 48.7 (48.7-50.4) | - | - | - | 3 | stream stalled after 26 s |
| c | P3 | - | 35.8 (19.7-36.0) | 39.1 (23.3-39.4) | - | - | - | 3 | stream stalled after 26 s |
| d | all | 142.7 (141.9-143.6) | - | - | - | 0.43 (0.42-0.43) | 3110400 (3110400-3110400) | 3 | stable |
| d | P1 | - | 50.0 (49.9-50.0) | 50.6 (50.6-50.7) | - | - | - | 3 | stable |
| d | P2 | - | 63.7 (63.7-63.8) | 64.5 (64.4-64.7) | - | - | - | 3 | stable |
| d | P3 | - | 64.1 (64.0-64.2) | 64.9 (64.8-65.0) | - | - | - | 3 | stable |

#### Real-time

| Arm | Pipeline | fps | p50 ms | p99 ms | Drops | CPU cores | Bytes/frame | Repeats | Status |
|---|---|---|---|---|---|---|---|---|---|
| a | all | 79.8 (79.7-79.9) | - | - | - | 4.46 (4.40-4.51) | 965872 (964592-970056) | 3 | stable |
| a | P1 | - | 43.3 (43.1-43.4) | 47.3 (47.3-47.7) | 611 (605-614) | - | - | 3 | stable |
| a | P2 | - | 24.7 (24.6-24.9) | 27.6 (27.2-27.9) | 0 (0-1) | - | - | 3 | unstable (drops spread over 10%) |
| a | P3 | - | 9.5 (9.5-9.5) | 21.2 (20.9-22.8) | 0 (0-0) | - | - | 3 | stable |
| b | all | 90.0 (90.0-90.0) | - | - | - | 3.56 (3.52-3.72) | 1383967 (1383967-1383967) | 3 | stable |
| b | P1 | - | 17.9 (17.9-18.0) | 24.2 (23.9-24.4) | 0 (0-0) | - | - | 3 | stable |
| b | P2 | - | 18.9 (18.9-19.0) | 27.4 (26.7-27.4) | 0 (0-0) | - | - | 3 | stable |
| b | P3 | - | 9.2 (9.2-9.2) | 17.3 (17.0-18.5) | 0 (0-0) | - | - | 3 | stable |
| c | all | 90.0 (90.0-90.0) | - | - | - | 1.43 (1.42-1.66) | 4900000 (4898848-4900000) | 3 | unstable (cpu spread over 10%) |
| c | P1 | - | 14.6 (14.2-18.9) | 23.5 (23.4-23.7) | 0 (0-0) | - | - | 3 | unstable (p50 spread over 10%) |
| c | P2 | - | 25.2 (20.7-25.3) | 29.7 (29.7-29.9) | 0 (0-0) | - | - | 3 | unstable (p50 spread over 10%) |
| c | P3 | - | 22.4 (22.1-22.5) | 24.8 (24.7-25.0) | 0 (0-0) | - | - | 3 | stable |
| d | all | 90.0 (90.0-90.0) | - | - | - | 0.24 (0.23-0.33) | 3110400 (3110400-3110400) | 3 | unstable (cpu spread over 10%) |
| d | P1 | - | 10.1 (7.3-10.2) | 10.4 (7.5-10.4) | 0 (0-0) | - | - | 3 | unstable (p50, p99 spread over 10%) |
| d | P2 | - | 15.9 (15.9-20.5) | 16.1 (16.0-20.6) | 0 (0-0) | - | - | 3 | unstable (p50, p99 spread over 10%) |
| d | P3 | - | 1.4 (1.4-7.0) | 1.6 (1.5-7.2) | 0 (0-0) | - | - | 3 | unstable (p50, p99 spread over 10%) |

Against the first session, no capacity cell of arms A, B and D differs by more than 10% of the median of the two sessions; the largest are D fps, 149.8 against 142.7 (4.9%), and B P2 p99 (3.1%). On arm C the fps differs, 80.8 (75 s clip, first session) against 187.6, because of the [#408](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/pull/408) labelling, and 187.2 (480 s clip) against 187.6 agrees to 0.2%. The other arm C cells over 10% are P3 p50 and p99 on the 75 s clip, 19.8 against 35.8 and 22.5 against 39.1 ms, and against the 480 s clip row CPU cores, 3.20 against 1.40, P1 p99, 32.6 against 18.0, and P3 p50, 19.8 against 35.8 ms.

### NX full session, 118 s clip

[#415](https://github.com/PavelGuzenfeld/edge-ai-performance-aware-course/issues/415): same board, JetPack 6.2 and scripts, all four arms on the two-source clip from [Clip](#clip), 3 repeats of 10 s warm-up and 60 s measured, one session.
Arm C capacity rows carry `window_truncated streamed_s=46.474 / 46.447 / 46.464 reason=stall`.

#### NX capacity, 118 s clip

| Arm | Pipeline | fps | p50 ms | p99 ms | Drops | CPU cores | Bytes/frame | Repeats | Status |
|---|---|---|---|---|---|---|---|---|---|
| a | all | 111.0 (110.6-111.1) | - | - | - | 6.02 (5.99-6.04) | 456628 (456416-460248) | 3 | stable |
| a | P1 | - | 45.2 (45.2-45.2) | 51.6 (51.3-52.5) | - | - | - | 3 | stable |
| a | P2 | - | 25.3 (25.2-25.4) | 30.8 (30.6-31.5) | - | - | - | 3 | stable |
| a | P3 | - | 9.1 (9.0-9.1) | 16.3 (16.3-17.2) | - | - | - | 3 | stable |
| b | all | 136.3 (136.2-137.1) | - | - | - | 5.69 (5.68-5.72) | 855848 (855051-860526) | 3 | stable |
| b | P1 | - | 18.8 (18.7-18.8) | 24.2 (23.9-24.3) | - | - | - | 3 | stable |
| b | P2 | - | 19.3 (19.3-19.3) | 24.8 (24.8-25.3) | - | - | - | 3 | stable |
| b | P3 | - | 9.0 (8.9-9.0) | 15.9 (15.6-16.1) | - | - | - | 3 | stable |
| c | all | 187.6 (187.4-187.7) | - | - | - | 2.55 (2.52-2.56) | 4901691 (4900717-4903635) | 3 | stream stalled after 46 s |
| c | P1 | - | 16.9 (14.2-17.0) | 39.4 (17.8-39.6) | - | - | - | 3 | stream stalled after 46 s |
| c | P2 | - | 47.5 (47.3-47.5) | 50.4 (48.7-50.5) | - | - | - | 3 | stream stalled after 46 s |
| c | P3 | - | 19.8 (19.8-35.8) | 22.5 (22.3-38.7) | - | - | - | 3 | stream stalled after 46 s |
| d | all | 142.3 (141.1-145.9) | - | - | - | 0.42 (0.42-0.43) | 3110400 (3110400-3110400) | 3 | stable |
| d | P1 | - | 50.2 (50.2-50.2) | 50.9 (50.8-50.9) | - | - | - | 3 | stable |
| d | P2 | - | 63.9 (63.9-63.9) | 64.7 (64.6-65.0) | - | - | - | 3 | stable |
| d | P3 | - | 64.3 (64.3-64.4) | 65.1 (65.1-65.1) | - | - | - | 3 | stable |

#### NX real-time, 118 s clip

| Arm | Pipeline | fps | p50 ms | p99 ms | Drops | CPU cores | Bytes/frame | Repeats | Status |
|---|---|---|---|---|---|---|---|---|---|
| a | all | 79.8 (79.7-79.9) | - | - | - | 4.47 (4.45-4.55) | 969298 (964518-969299) | 3 | stable |
| a | P1 | - | 43.2 (43.1-43.3) | 47.4 (47.1-48.2) | 607 (607-614) | - | - | 3 | stable |
| a | P2 | - | 24.6 (24.5-24.7) | 27.5 (27.1-27.5) | 0 (0-0) | - | - | 3 | stable |
| a | P3 | - | 9.5 (9.4-9.5) | 21.2 (20.7-22.1) | 0 (0-1) | - | - | 3 | unstable (drops spread over 10%) |
| b | all | 89.7 (89.6-89.8) | - | - | - | 3.60 (3.51-3.63) | 1382395 (1376505-1382996) | 3 | stable |
| b | P1 | - | 18.0 (18.0-18.0) | 24.3 (24.1-24.7) | 0 (0-9) | - | - | 3 | unstable (drops spread over 10%) |
| b | P2 | - | 18.9 (18.9-19.0) | 27.4 (27.2-27.6) | 14 (10-17) | - | - | 3 | unstable (drops spread over 10%) |
| b | P3 | - | 9.1 (9.0-9.1) | 17.7 (17.6-17.8) | 0 (0-0) | - | - | 3 | stable |
| c | all | 90.0 (90.0-90.0) | - | - | - | 1.48 (1.46-1.63) | 4899584 (4898848-4901152) | 3 | unstable (cpu spread over 10%) |
| c | P1 | - | 18.8 (14.2-18.9) | 23.5 (23.2-23.7) | 0 (0-0) | - | - | 3 | unstable (p50 spread over 10%) |
| c | P2 | - | 25.2 (25.2-25.2) | 29.7 (29.7-29.7) | 0 (0-0) | - | - | 3 | stable |
| c | P3 | - | 22.4 (22.1-22.5) | 24.9 (24.8-25.0) | 0 (0-0) | - | - | 3 | stable |
| d | all | 90.0 (90.0-90.0) | - | - | - | 0.26 (0.24-0.27) | 3110400 (3110400-3110400) | 3 | unstable (cpu spread over 10%) |
| d | P1 | - | 7.4 (7.4-7.4) | 7.6 (7.5-7.6) | 0 (0-0) | - | - | 3 | stable |
| d | P2 | - | 20.6 (20.6-20.6) | 20.6 (20.6-20.7) | 0 (0-0) | - | - | 3 | stable |
| d | P3 | - | 7.1 (7.0-7.1) | 7.2 (7.2-7.2) | 0 (0-0) | - | - | 3 | stable |

Arm C stops at the end of the file after 46 s instead of 26 s, and its 187.6 fps agrees with the 187.2 on the 480 s clip. Its CPU cores are averaged over the full 60 s window, so 2.55 is low against the 3.20 there.
Arms A, B and D average under 51 fps per pipeline in capacity.
In real-time B drops 14 P2 frames (10-17) and reads 89.7 fps, where both earlier sessions had 0 drops and 90.0. D's real-time p50 is 7.4, 20.6 and 7.1 ms against 10.1, 15.9 and 1.4 in the second session, whose ranges already reached 7.3, 20.5 and 7.0. No cause is claimed for either.

### NX stage timings

| Stage | Engine | Median ms | Range ms | Repeats | Status |
|---|---|---|---|---|---|
| resize + convert | CPU | 3.700 | 3.699-3.701 | 3 | stable |
| resize + convert | GPU | 0.171 | 0.169-0.171 | 3 | stable |
| resize + convert | VIC | 1.488 | 1.447-1.488 | 3 | stable |
| P1 YOLOv8s | GPU | 5.399 | 5.393-5.401 | 3 | stable |
| P2 ResNet50 | GPU | 1.619 | 1.609-1.627 | 3 | stable |
| P2 ResNet50 | DLA | 14.040 | 14.032-14.051 | 3 | stable |
| P3 optical flow, LK window 15 | CPU | 10.906 | 10.901-10.945 | 3 | stable |
| P3 optical flow, LK window 15 | GPU | 1.343 | 1.022-1.347 | 3 | unstable (spread 24% of median) |
| P3 optical flow, LK window 11 | CPU | 7.184 | 7.167-7.186 | 3 | stable |
| P3 optical flow, LK window 11 | GPU | 1.270 | 0.971-1.271 | 3 | unstable (spread 24% of median) |
| P3 optical flow, LK window 7 | PVA | 3.636 | 3.631-3.636 | 3 | stable |
| P3 optical flow, LK window 9 | PVA | 3.995 | 3.995-4.004 | 3 | stable |
| P3 optical flow, LK window 11 | PVA | 4.254 | 4.245-4.261 | 3 | stable |
| P3 two pyramid builds, no LK | CPU | 1.646 | 1.635-1.647 | 3 | stable |
| P3 LK submit only, window 11 | CPU | 5.486 | 5.476-5.487 | 3 | stable |
| P3 two pyramid builds, no LK | GPU | 0.533 | 0.533-0.534 | 3 | stable |
| P3 LK submit only, window 11 | GPU | 0.578 | 0.571-0.589 | 3 | stable |
| P3 two pyramid builds, no LK | PVA | 1.421 | 1.412-1.424 | 3 | stable |
| P3 LK submit only, window 11 | PVA | 3.100 | 3.100-3.110 | 3 | stable |
| Empty submit plus sync | PVA | 0.258 | 0.256-0.273 | 3 | stable |
| P3 optical flow on Y8 images, window 11 | PVA | not run | - | 0 | Pyramid format must have U8 or U16 format |
| P3 optical flow on Y8_ER images, window 11 | PVA | not run | - | 0 | Pyramid format must have U8 or U16 format |
| P3 optical flow on U16 images, window 11 | PVA | 4.963 | 4.957-4.969 | 3 | stable |
| P3 dense optical flow, different algorithm | OFA | 2.810 | 2.808-2.811 | 3 | stable |

Second session:

| Stage | Engine | Median ms | Range ms | Repeats | Status |
|---|---|---|---|---|---|
| resize + convert | CPU | 3.699 | 3.698-3.706 | 3 | stable |
| resize + convert | GPU | 0.170 | 0.169-0.173 | 3 | stable |
| resize + convert | VIC | 1.449 | 1.440-1.459 | 3 | stable |
| P1 YOLOv8s | GPU | 5.384 | 5.376-5.394 | 3 | stable |
| P2 ResNet50 | GPU | 1.620 | 1.617-1.629 | 3 | stable |
| P2 ResNet50 | DLA | 14.035 | 14.034-14.036 | 3 | stable |
| P3 optical flow, LK window 15 | CPU | 10.914 | 10.906-10.922 | 3 | stable |
| P3 optical flow, LK window 15 | GPU | 1.023 | 1.022-1.353 | 3 | unstable (spread 32% of median) |
| P3 optical flow, LK window 11 | CPU | 7.175 | 7.165-7.187 | 3 | stable |
| P3 optical flow, LK window 11 | GPU | 0.954 | 0.945-1.270 | 3 | unstable (spread 34% of median) |
| P3 optical flow, LK window 7 | PVA | 3.637 | 3.634-3.645 | 3 | stable |
| P3 optical flow, LK window 9 | PVA | 3.998 | 3.993-4.000 | 3 | stable |
| P3 optical flow, LK window 11 | PVA | 4.250 | 4.248-4.256 | 3 | stable |
| P3 two pyramid builds, no LK | CPU | 1.626 | 1.626-1.640 | 3 | stable |
| P3 LK submit only, window 11 | CPU | 5.494 | 5.488-5.499 | 3 | stable |
| P3 two pyramid builds, no LK | GPU | 0.537 | 0.533-0.538 | 3 | stable |
| P3 LK submit only, window 11 | GPU | 0.576 | 0.575-0.678 | 3 | unstable (spread 18% of median) |
| P3 two pyramid builds, no LK | PVA | 1.425 | 1.416-1.426 | 3 | stable |
| P3 LK submit only, window 11 | PVA | 3.101 | 3.100-3.102 | 3 | stable |
| Empty submit plus sync | PVA | 0.256 | 0.252-0.313 | 3 | unstable (spread 24% of median) |
| P3 optical flow on Y8 images, window 11 | PVA | not run | - | 0 | Pyramid format must have U8 or U16 format |
| P3 optical flow on Y8_ER images, window 11 | PVA | not run | - | 0 | Pyramid format must have U8 or U16 format |
| P3 optical flow on U16 images, window 11 | PVA | 4.963 | 4.956-4.970 | 3 | stable |
| P3 dense optical flow, different algorithm | OFA | 2.809 | 2.808-2.816 | 3 | stable |

Comparing the printed medians of the two sessions, two cells differ by more than 10% of the median: P3 optical flow on the GPU at LK window 15 (1.343 and 1.023 ms) and at window 11 (1.270 and 0.954 ms). Both are labelled unstable in both sessions. Every other median differs by 3% or less.

### NX PVA split

| Stage | Engine | Median ms | Range ms | Repeats | Status |
|---|---|---|---|---|---|
| p3_flow (window 11) | CPU | 7.164 | 7.157-7.175 | 3 | stable |
| p3_flow (window 11) | GPU | 1.267 | 1.030-1.267 | 3 | unstable (spread 19% of median) |
| p3_flow (window 11) | PVA | 4.256 | 4.254-4.259 | 3 | stable |
| p3_pyramid | CPU | 1.627 | 1.623-1.632 | 3 | stable |
| p3_lk (window 11) | CPU | 5.490 | 5.481-5.495 | 3 | stable |
| p3_pyramid | GPU | 0.533 | 0.416-0.534 | 3 | unstable (spread 22% of median) |
| p3_lk (window 11) | GPU | 0.574 | 0.568-0.575 | 3 | stable |
| p3_pyramid | PVA | 1.421 | 1.418-1.422 | 3 | stable |
| p3_lk (window 11) | PVA | 3.103 | 3.099-3.106 | 3 | stable |
| p3_submit_floor | PVA | 0.254 | 0.250-0.267 | 3 | stable |
| p3_flow_y8 | PVA | not run | - | 0 | Pyramid format must have U8 or U16 format |
| p3_flow_y8_er | PVA | not run | - | 0 | Pyramid format must have U8 or U16 format |
| p3_flow_u16 | PVA | 4.956 | 4.945-4.962 | 3 | stable |

Second session:

| Stage | Engine | Median ms | Range ms | Repeats | Status |
|---|---|---|---|---|---|
| p3_flow (window 11) | CPU | 7.176 | 7.167-7.178 | 3 | stable |
| p3_flow (window 11) | GPU | 1.271 | 0.934-1.272 | 3 | unstable (spread 27% of median) |
| p3_flow (window 11) | PVA | 4.256 | 4.249-4.259 | 3 | stable |
| p3_pyramid | CPU | 1.641 | 1.631-1.644 | 3 | stable |
| p3_lk (window 11) | CPU | 5.492 | 5.491-5.495 | 3 | stable |
| p3_pyramid | GPU | 0.535 | 0.534-0.535 | 3 | stable |
| p3_lk (window 11) | GPU | 0.678 | 0.584-0.679 | 3 | unstable (spread 14% of median) |
| p3_pyramid | PVA | 1.420 | 1.419-1.429 | 3 | stable |
| p3_lk (window 11) | PVA | 3.102 | 3.095-3.103 | 3 | stable |
| p3_submit_floor | PVA | 0.262 | 0.253-0.264 | 3 | stable |
| p3_flow_y8 | PVA | not run | - | 0 | Pyramid format must have U8 or U16 format |
| p3_flow_y8_er | PVA | not run | - | 0 | Pyramid format must have U8 or U16 format |
| p3_flow_u16 | PVA | 4.952 | 4.952-4.956 | 3 | stable |

Comparing the printed medians of the two sessions, one cell differs by more than 10% of the median: p3_lk (window 11) on the GPU (0.574 and 0.678 ms), labelled stable in the first session and unstable in the second. Every other median differs by 3.1% or less, including p3_flow on the GPU (1.267 and 1.271 ms).

### NX contention

| Victim | P3 co-runner | Median ms | Range ms | vs none | Repeats | CPU % | GPU % | P3 frame ms | P3 CPU ms/frame | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| yolov8 | none | 12.717 | 12.708-12.719 | - | 3 | 22.9 | 95.5 | - | - | stable |
| yolov8 | PVA | 12.789 | 12.785-12.801 | +0.6% | 3 | 28.0 | 95.8 | 4.521 | 1.857 | stable |
| yolov8 | OFA (dense, different algorithm) | 12.782 | 12.775-12.800 | +0.5% | 3 | 24.2 | 95.4 | 2.824 | 0.233 | stable |
| yolov8 | GPU | 13.782 | 13.729-13.806 | +8.4% | 3 | 24.0 | 97.8 | 3.220 | 0.706 | stable |
| yolov8 | CPU | 12.732 | 12.727-12.765 | +0.1% | 3 | 67.7 | 94.8 | 9.410 | 50.179 | stable |
| resnet50 | none | 4.062 | 4.056-4.063 | - | 3 | 22.9 | 95.5 | - | - | stable |
| resnet50 | PVA | 4.076 | 4.071-4.088 | +0.3% | 3 | 28.0 | 95.8 | 4.521 | 1.857 | stable |
| resnet50 | OFA (dense, different algorithm) | 4.090 | 4.082-4.109 | +0.7% | 3 | 24.2 | 95.4 | 2.824 | 0.233 | stable |
| resnet50 | GPU | 4.308 | 4.300-4.308 | +6.0% | 3 | 24.0 | 97.8 | 3.220 | 0.706 | stable |
| resnet50 | CPU | 4.075 | 4.074-4.076 | +0.3% | 3 | 67.7 | 94.8 | 9.410 | 50.179 | stable |

Second session:

| Victim | P3 co-runner | Median ms | Range ms | vs none | Repeats | CPU % | GPU % | P3 frame ms | P3 CPU ms/frame | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| yolov8 | none | 12.708 | 12.703-12.734 | - | 3 | 23.0 | 95.5 | - | - | stable |
| yolov8 | PVA | 12.808 | 12.801-12.819 | +0.8% | 3 | 28.1 | 95.8 | 4.519 | 1.862 | stable |
| yolov8 | OFA (dense, different algorithm) | 12.808 | 12.800-12.817 | +0.8% | 3 | 24.0 | 95.9 | 2.825 | 0.235 | stable |
| yolov8 | GPU | 13.781 | 13.733-13.790 | +8.4% | 3 | 24.0 | 97.8 | 3.298 | 0.711 | stable |
| yolov8 | CPU | 12.749 | 12.748-12.758 | +0.3% | 3 | 66.9 | 94.5 | 9.459 | 50.157 | stable |
| resnet50 | none | 4.058 | 4.048-4.073 | - | 3 | 23.0 | 95.5 | - | - | stable |
| resnet50 | PVA | 4.095 | 4.092-4.104 | +0.9% | 3 | 28.1 | 95.8 | 4.519 | 1.862 | stable |
| resnet50 | OFA (dense, different algorithm) | 4.110 | 4.107-4.118 | +1.3% | 3 | 24.0 | 95.9 | 2.825 | 0.235 | stable |
| resnet50 | GPU | 4.309 | 4.292-4.320 | +6.2% | 3 | 24.0 | 97.8 | 3.298 | 0.711 | stable |
| resnet50 | CPU | 4.082 | 4.079-4.093 | +0.6% | 3 | 66.9 | 94.5 | 9.459 | 50.157 | stable |

Comparing the printed medians of the two sessions, no victim median differs by more than 10% of the median. The largest differences are 0.026 ms on yolov8 (OFA co-runner) and 0.020 ms on resnet50 (OFA co-runner), both under 1%. The two sessions agree.

Same columns and co-runner cells as [P3 next to P1 and P2](#p3-next-to-p1-and-p2).

Two sessions, 3 repeats each. The contention numbers are from the 10 s cells. No cause is claimed for why PVA LK is slower than GPU LK.

On the NX the GPU is the fastest engine for every stage timed on more than one engine: resize + convert 0.171 ms against 3.700 (CPU) and 1.488 (VIC), ResNet50 1.619 ms against 14.040 on the DLA, and P3 at window 11 1.270 ms. For P3 at window 11, PVA takes 4.254 ms, between the GPU at 1.270 and the CPU at 7.184. P3 on Y8 and Y8_ER images is refused with `Pyramid format must have U8 or U16 format`, and U16 runs at 4.963 ms. In contention P3 on PVA or OFA moves P1 and P2 by +0.6%/+0.3% and +0.5%/+0.7%, P3 on the GPU by +8.4% and +6.0%, and P3 on the CPU by +0.1% and +0.3%. The p3_flow GPU rows are labelled unstable, with a spread of 24% of the median at both windows.

Not verified: the cause of anything unstable.
