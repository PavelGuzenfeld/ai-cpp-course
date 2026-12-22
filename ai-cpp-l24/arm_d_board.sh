#!/bin/bash
set -eu

: "${CLIP:?CLIP must name the 1080p30 H.264 clip, transcoded off-board as the README says}"
: "${YOLO_ENGINE:?YOLO_ENGINE must name the YOLOv8s FP16 GPU engine stage_bench.sh builds}"
HERE=$(cd "$(dirname "$0")" && pwd)
LOADAVG=${LOADAVG:-/proc/loadavg}
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
CUDA_INCLUDE=${CUDA_INCLUDE:-/usr/local/cuda/include}
CUDA_LIB=${CUDA_LIB:-/usr/local/cuda/lib64}
TENSORRT_INCLUDE=${TENSORRT_INCLUDE:-/usr/include/aarch64-linux-gnu}
TENSORRT_LIB=${TENSORRT_LIB:-/usr/lib/aarch64-linux-gnu}
VPI_ROOT=${VPI_ROOT:-/opt/nvidia/vpi3}
NVBUFSURFACE_INCLUDE=${NVBUFSURFACE_INCLUDE:-/usr/src/jetson_multimedia_api/include}
EGL_INCLUDE=${EGL_INCLUDE:-$NVBUFSURFACE_INCLUDE}
L4T_LIB=${L4T_LIB:-/usr/lib/aarch64-linux-gnu/nvidia}
CUDA_ARCH=${CUDA_ARCH:-sm_87}

case ${D_PLACEMENT_P2:-dla} in
    dla) : "${RESNET_ENGINE:?RESNET_ENGINE must name the ResNet50 FP16 DLA engine stage_bench.sh builds}" ;;
    gpu)
        [ -n "${RESNET_GPU_ENGINE:-}" ] || { echo "D_PLACEMENT_P2=gpu needs RESNET_GPU_ENGINE, the ResNet50 FP16 GPU engine stage_bench.sh builds" >&2; exit 2; }
        export RESNET_ENGINE=$RESNET_GPU_ENGINE
        ;;
    *) echo "D_PLACEMENT_P2 must be dla or gpu, got $D_PLACEMENT_P2" >&2; exit 2 ;;
esac
case ${D_PLACEMENT_P3:-gpu} in
    gpu | pva) ;;
    *) echo "D_PLACEMENT_P3 must be gpu or pva, got $D_PLACEMENT_P3" >&2; exit 2 ;;
esac

load=$(cut -d' ' -f1 "$LOADAVG")
if ! awk -v l="$load" 'BEGIN { exit !(l < 1.0) }'; then
    echo "load $load is not below 1.0; refusing to start" >&2
    exit 1
fi

SCRATCH=$(mktemp -d /tmp/l24-arm-d.XXXXXX)
trap 'rm -rf "$SCRATCH"' EXIT
export HOME=$SCRATCH/home XDG_CONFIG_HOME=$SCRATCH/config XDG_CACHE_HOME=$SCRATCH/cache XDG_DATA_HOME=$SCRATCH/data
export GST_REGISTRY=$SCRATCH/cache/gst-registry.bin CUDA_CACHE_PATH=$SCRATCH/cache/cuda PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HOME" "$XDG_CONFIG_HOME" "$XDG_CACHE_HOME" "$XDG_DATA_HOME"

missing=0
need() {
    "$@" >/dev/null 2>&1 || { echo "missing: $*" >&2; missing=1; }
}
need command -v g++
need test -x "$NVCC"
need command -v pkg-config
need pkg-config --exists gstreamer-1.0 gstreamer-app-1.0
need test -s "$CLIP"
need test -s "$YOLO_ENGINE"
need test -s "$RESNET_ENGINE"
need test -f "$CUDA_INCLUDE/cudaEGL.h"
need test -f "$TENSORRT_INCLUDE/NvInfer.h"
need test -f "$VPI_ROOT/include/vpi/algo/OpticalFlowPyrLK.h"
need test -f "$NVBUFSURFACE_INCLUDE/nvbufsurface.h"
need test -f "$EGL_INCLUDE/EGL/egl.h"
need test -e "$CUDA_LIB/libcudart.so"
need test -e "$TENSORRT_LIB/libnvinfer.so"
need test -e "$VPI_ROOT/lib64/libnvvpi.so"
need test -e "$L4T_LIB/libnvbufsurface.so"
need test -e "$L4T_LIB/libcuda.so"
for element in filesrc qtdemux h264parse nvv4l2decoder appsink; do
    need gst-inspect-1.0 "$element"
done
need command -v python3
[ "$missing" = 0 ] || exit 1

export ARM_D_BIN=$SCRATCH/arm_d
"$NVCC" -std=c++17 -O2 -arch="$CUDA_ARCH" -c "$HERE/arms/d/kernels.cu" -o "$SCRATCH/kernels.o"
g++ -std=c++20 -O2 -Wall -pthread -I"$HERE/arms/d" -I"$HERE/arms/c" -isystem "$CUDA_INCLUDE" -isystem "$TENSORRT_INCLUDE" \
    -isystem "$VPI_ROOT/include" -isystem "$NVBUFSURFACE_INCLUDE" -isystem "$EGL_INCLUDE" $(pkg-config --cflags gstreamer-1.0 gstreamer-app-1.0) \
    "$HERE/arms/d/board.cpp" "$SCRATCH/kernels.o" -o "$ARM_D_BIN" \
    -L"$CUDA_LIB" -L"$TENSORRT_LIB" -L"$VPI_ROOT/lib64" -L"$L4T_LIB" -Wl,-rpath,"$VPI_ROOT/lib64" -Wl,-rpath,"$L4T_LIB" \
    -lnvinfer -lnvvpi -lnvbufsurface -lcuda -lcudart $(pkg-config --libs gstreamer-1.0 gstreamer-app-1.0)

for mode in capacity realtime; do
    WORK=$SCRATCH/$mode ARM=d MODE=$mode "$HERE/arm_bench.sh"
    [ -z "${LOG_COPY_DIR:-}" ] || cp "$SCRATCH/$mode/arm.log" "$LOG_COPY_DIR/d-$mode.log"
    grep -v "^frame " "$SCRATCH/$mode/arm.log" || true
    python3 "$HERE/arm_table.py" "$SCRATCH/$mode/arm.log" || true
    if grep -q '^NOT_RUN' "$SCRATCH/$mode/arm.log"; then
        for out in "$SCRATCH/$mode"/arm.*/arm.out; do
            echo "== $mode $(basename "$(dirname "$out")")"
            tail -n 40 "$out"
        done
    fi
done
