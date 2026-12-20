#!/bin/bash
set -eu

: "${CLIP:?CLIP must name the 1080p30 H.264 clip, transcoded off-board as the README says}"
: "${YOLO_ENGINE:?YOLO_ENGINE must name the YOLOv8s FP16 GPU engine stage_bench.sh builds}"
: "${RESNET_ENGINE:?RESNET_ENGINE must name the ResNet50 FP16 DLA engine stage_bench.sh builds}"
HERE=$(cd "$(dirname "$0")" && pwd)
LOADAVG=${LOADAVG:-/proc/loadavg}
DEEPSTREAM_INCLUDE=${DEEPSTREAM_INCLUDE:-/opt/nvidia/deepstream/deepstream/sources/includes}
CUDA_INCLUDE=${CUDA_INCLUDE:-/usr/local/cuda/include}

load=$(cut -d' ' -f1 "$LOADAVG")
if ! awk -v l="$load" 'BEGIN { exit !(l < 1.0) }'; then
    echo "load $load is not below 1.0; refusing to start" >&2
    exit 1
fi

SCRATCH=$(mktemp -d /tmp/l24-arm-c.XXXXXX)
trap 'rm -rf "$SCRATCH"' EXIT
export HOME=$SCRATCH/home XDG_CONFIG_HOME=$SCRATCH/config XDG_CACHE_HOME=$SCRATCH/cache XDG_DATA_HOME=$SCRATCH/data
export GST_REGISTRY=$SCRATCH/cache/gst-registry.bin CUDA_CACHE_PATH=$SCRATCH/cache/cuda PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HOME" "$XDG_CONFIG_HOME" "$XDG_CACHE_HOME" "$XDG_DATA_HOME"

missing=0
need() {
    "$@" >/dev/null 2>&1 || { echo "missing: $*" >&2; missing=1; }
}
need command -v g++
need test -s "$CLIP"
need test -s "$YOLO_ENGINE"
need test -s "$RESNET_ENGINE"
need test -f "$DEEPSTREAM_INCLUDE/nvdsinfer_custom_impl.h"
need test -f "$CUDA_INCLUDE/cuda_runtime_api.h"
for element in nvurisrcbin nvv4l2decoder nvstreammux nvinfer nvvideoconvert identity tee queue fakesink appsink; do
    need gst-inspect-1.0 "$element"
done
need python3 -c 'import gi; gi.require_version("Gst", "1.0"); from gi.repository import Gst'
need python3 -c 'import cv2'
need python3 -c 'import numpy'
[ "$missing" = 0 ] || exit 1

export YOLOV8_PARSER_LIB=$SCRATCH/libyolov8_parser.so
g++ -std=c++20 -O2 -Wall -shared -fPIC -I"$DEEPSTREAM_INCLUDE" -I"$CUDA_INCLUDE" "$HERE/arms/c/yolov8_parser.cpp" -o "$YOLOV8_PARSER_LIB"

for mode in capacity realtime; do
    WORK=$SCRATCH/$mode ARM=c MODE=$mode "$HERE/arm_bench.sh"
    [ -z "${LOG_COPY_DIR:-}" ] || cp "$SCRATCH/$mode/arm.log" "$LOG_COPY_DIR/c-$mode.log"
    grep -v "^frame " "$SCRATCH/$mode/arm.log" || true
    python3 "$HERE/arm_table.py" "$SCRATCH/$mode/arm.log" || true
    if grep -q '^NOT_RUN' "$SCRATCH/$mode/arm.log"; then
        for out in "$SCRATCH/$mode"/arm.*/arm.out; do
            echo "== $mode $(basename "$(dirname "$out")")"
            tail -n 40 "$out"
        done
    fi
done
