# Performance-aware Edge AI for AI/CV Developers

## Subtitle

Find out how fast your edge hardware could go, measure where the time goes, and fix what matters with C++, CUDA and the right Jetson engine.

## Course Description

Your model works on the desktop. On the drone, robot or camera it has to keep up with live video, on a board with a power limit and memory shared between the CPU and GPU.

Guessing is expensive there. In this course we ran three pipelines at once on a Jetson Orin AGX, with one model on the DLA, a dedicated AI accelerator, to keep the GPU free. It sounded right. Moving that model back to the busy GPU raised total throughput from 140 to 514 frames per second, and only measuring the pipelines together showed it.

This course teaches you to work that way: know the hardware limit, measure, change one thing, and prove it helped.

### What You Will Learn

- **Set a ceiling first**: how fast each stage could run on your hardware, and how far off you are
- **Measure properly**: repeats, ranges and tail latency, on the power mode you will ship
- **Move Python hot paths to C++ and CUDA** that Python imports like any other module (pybind11, nanobind)
- **Place each stage** on the CPU, GPU, DLA, PVA or VIC of a Jetson
- **Share data without copying**: unified memory, POSIX shared memory, CUDA IPC
- **Keep timing predictable**: CPU affinity, hybrid cores and real-time scheduling
- **Deploy it**: JetPack pins, slim containers and pip-installable wheels

### Real-World Focus

Real-world examples of Python code with measurable performance bottlenecks. The running example is my_pipeline, a Python tracker with problems you will recognize:

- Preprocessing that bounces data between the CPU and GPU
- Memory allocated again on every frame
- State machines that compare strings on every frame
- History buffers that copy more than they need

In the capstone you build fast_tracker_utils, a pip-installable package that replaces these with C++. The target is at least 2x faster for each component.

### Who This Course Is For

- AI and computer vision developers whose pipelines have to run in real time
- Engineers deploying models on NVIDIA Jetson Orin
- Python developers who need compiled speed without a full rewrite
- Prerequisites: comfortable with Python and NumPy; no C++ experience required

### What Is Included

Batteries included:

- 25 lessons, a Jetson edition of the GPU lesson, and a capstone project
- Docker images for desktop, GPU and Jetson
- 4 assignments and a quiz for most lessons
- About 1,000 automated tests to check your work
- The benchmark scripts, and the results we measured on an Orin AGX and an Orin NX

### Technical Requirements

- A computer with Docker installed (Linux, macOS, or Windows with WSL2)
- An NVIDIA GPU for the CUDA parts (recommended, not required)
- For the Jetson measurements: a Jetson Orin with JetPack 6.x (optional)
