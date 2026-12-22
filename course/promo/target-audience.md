# Target Audience Profiles

## Primary: Edge AI Developer

**Who they are**: Engineers deploying AI models on NVIDIA Jetson for drones,
robots, vehicles, smart cameras or industrial inspection.

**Pain point**: "My pipeline is fine on a desktop GPU and too slow on the Orin. I
do not know if I should tune it, move a model to another engine, or buy a bigger
board."

**What they want**: To know what the board can really do, and where their time goes.

**Why they buy**: The course measures whole pipelines on an Orin AGX and an Orin NX
and ships the scripts, so they can repeat it on their own board.

## Secondary: AI/CV Developer Working in Python

**Who they are**: Software engineers building computer vision or ML products in
Python (OpenCV, PyTorch). Their code works but misses its latency target.

**Pain point**: "My tracker is too slow for live video. My manager says rewrite it
in C++, but I do not know C++."

**What they want**: Keep their Python workflow, make the slow parts fast.

**Why they buy**: The course shows how to find the hot path first, then replace
only that part with C++ or CUDA.

## Tertiary: ML Ops / Infrastructure Engineer

**Who they are**: Engineers who package and deploy ML models. They deal with
Docker, CI, wheel building and JetPack versions.

**Pain point**: "The ML team hands me a Python script and says 'deploy this.' It
only builds on their laptop."

**What they want**: Wheels that install, slim Jetson images, and CI that catches
failures before production.

**Why they buy**: L9 (packaging), L23 (toolchain changes), L25 (Jetson deployment
checklist) and the capstone cover this.

## Marketing Angles by Audience

| Audience | Hook | Key sections |
|----------|------|-------------|
| Edge AI developer | "Know what your Orin can really do" | L7J, L21, L22, L24, L25 |
| Python AI/CV developer | "Make the slow parts fast without leaving Python" | L1, L4, L5, L10 |
| ML Ops engineer | "Ship it to a Jetson without surprises" | L9, L23, L25, Capstone |

## Keywords for Udemy SEO

- Edge AI performance
- NVIDIA Jetson Orin optimization
- Edge AI deployment Jetson Orin
- TensorRT DLA Jetson
- Computer vision real-time processing
- CUDA programming for Python developers
- Python C++ performance optimization
- pybind11 nanobind tutorial
- Shared memory IPC Python C++
- scikit-build-core wheel packaging
