# Section 0: Course Introduction

## Video 0.1: Welcome and Course Overview (~8 min)

### Slides
- Slide 1: Course title -- "Performance-aware Edge AI for AI/CV Developers." Who is teaching, what the course covers at a high level.
- Slide 2: The problem statement -- Your pipeline works on the desktop. On the edge it has to keep up with live video, on a board with a power limit and memory shared between the CPU and GPU.
- Slide 3: Why guessing fails -- Three pipelines on an Orin AGX, with ResNet50 on the DLA to keep the GPU free: 140 fps in total. ResNet50 moved to the busy GPU: 514 fps. Only measuring them together showed it (L24).
- Slide 4: The method -- Work out how fast the hardware could go, measure where the time really goes, fix what matters, prove it helped.
- Slide 5: What this course is NOT -- Not "learn C++ from scratch" and not a rewrite. Python stays in charge, and only the hot paths move to C++ or CUDA.
- Slide 6: The running example -- my_pipeline, a Python tracker with measurable performance bottlenecks.
- Slide 7: Course structure overview -- 25 lessons, a Jetson edition of L7, and a capstone. L1-L11 are the core path. L12-L25 go deeper: compiler flags, vendor APIs, threading, test oracles, hardware ceilings, real-time scheduling, engine placement and deployment.
- Slide 8: What you will build -- fast_tracker_utils, a pip-installable package that replaces four Python bottlenecks with C++. Target: at least 2x faster each.

### Key Takeaway
- Know the limit, measure, then fix what matters. Do not rewrite everything.

## Video 0.2: Who This Course Is For (~7 min)

### Slides
- Slide 1: Audience profile A -- Edge AI developers. You deploy models on a Jetson Orin and need live-video speed within a power budget.
- Slide 2: Audience profile B -- AI/CV developers working in Python. You use numpy, OpenCV and PyTorch daily, your code misses its latency target, and you have little or no C++ experience.
- Slide 3: Prerequisites -- Python proficiency (comfortable with numpy, classes, decorators). Basic command line and Docker usage. No C++ experience required -- Lesson 1 introduces the basics.
- Slide 4: Learning paths -- Path A (Edge AI on Jetson, 4 days), Path B (Python-only, 4-6 hours), Path C (C++ integration, 2-3 days), Path D (complete course, 8 days), Path E (problem-specific lookup table).
- Slide 5: Tools you will use -- Docker, CMake/colcon (build system), pybind11 and nanobind (Python-C++ bindings), CUDA, TensorRT and VPI (Jetson engines), perf/ASan/nsys (profiling and debugging).
- Slide 6: What needs a board -- L7J and the L24 measurement need a Jetson Orin. Everything else runs in Docker on a PC, and L24 includes the results from an Orin AGX and an Orin NX.

### Key Takeaway
- You start from Python. A Jetson helps, but you can follow most of the course without one.

## Video 0.3: Environment Setup (~10 min)

### Slides
- Slide 1: Docker-based development -- Everything runs inside Docker. No environment pollution. Reproducible across machines.
- Slide 2: Building the development image -- `docker build -t edge-ai-performance-aware-course -f Dockerfile .` and `docker run -it -v $(pwd):/workspace edge-ai-performance-aware-course`.
- Slide 3: GPU image for Lesson 7 -- `docker build -t edge-ai-performance-aware-course:gpu -f Dockerfile.gpu .` and `docker run -it --gpus all ...`. Requires NVIDIA Container Toolkit.
- Slide 4: Inside the container -- `colcon build`, `source install/setup.bash`, run tests with `pytest`.
- Slide 5: Jetson setup differences -- Build `course/jetson/Dockerfile.jetson` on the board and run it with `--runtime nvidia`. It starts from an L4T PyTorch image for JetPack 6 (r36.4), not the desktop CUDA image.

### Live Demo
- Build the Docker image from scratch, start the container, run `colcon build`, and execute the Lesson 1 benchmark to verify everything works.

### Key Takeaway
- A working Docker environment is the foundation for every lesson -- invest the time to get it right before proceeding.
