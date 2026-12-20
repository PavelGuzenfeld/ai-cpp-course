#!/bin/bash
set -u

ROUND_TWO="bench_baseline p2_gpu_engine p2_private_copy p2_scaling_gpu p3_compute_gpu mux_pool_16"
KNOWN_EXPERIMENTS="baseline_capacity baseline_realtime no_p2 no_p1 no_parser blocking $ROUND_TWO"
EXPERIMENTS=${EXPERIMENTS:-$ROUND_TWO}
for experiment in $EXPERIMENTS; do
    case " $KNOWN_EXPERIMENTS " in
        *" $experiment "*) ;;
        *) echo "unknown experiment: $experiment (known: $KNOWN_EXPERIMENTS)" >&2; exit 2 ;;
    esac
done

: "${CLIP:?CLIP must name the 1080p30 H.264 clip, transcoded off-board as the README says}"
: "${YOLO_ENGINE:?YOLO_ENGINE must name the YOLOv8s FP16 GPU engine stage_bench.sh builds}"
: "${RESNET_ENGINE:?RESNET_ENGINE must name the ResNet50 FP16 DLA engine stage_bench.sh builds}"
HERE=$(cd "$(dirname "$0")" && pwd)
LOADAVG=${LOADAVG:-/proc/loadavg}
DEEPSTREAM_INCLUDE=${DEEPSTREAM_INCLUDE:-/opt/nvidia/deepstream/deepstream/sources/includes}
CUDA_INCLUDE=${CUDA_INCLUDE:-/usr/local/cuda/include}
WARMUP_S=${WARMUP_S:-10}
MEASURE_S=${MEASURE_S:-60}
REPEATS=${REPEATS:-5}
QUIET_WAIT_S=${QUIET_WAIT_S:-900}
HANG_MARGIN_S=${HANG_MARGIN_S:-120}

current_load() {
    cut -d' ' -f1 "$LOADAVG"
}

quiet() {
    awk -v l="$(current_load)" 'BEGIN { exit !(l < 1.0) }'
}

if ! quiet; then
    echo "load $(current_load) is not below 1.0; refusing to start" >&2
    exit 1
fi

SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/l24-arm-c-diag.XXXXXX")
child=""
stop_child() {
    [ -z "$child" ] || kill -TERM "$child" 2>/dev/null
}
trap 'rm -rf "$SCRATCH"' EXIT
trap 'stop_child; exit 1' INT TERM HUP
export HOME=$SCRATCH/home XDG_CONFIG_HOME=$SCRATCH/config XDG_CACHE_HOME=$SCRATCH/cache XDG_DATA_HOME=$SCRATCH/data
export GST_REGISTRY=$SCRATCH/cache/gst-registry.bin CUDA_CACHE_PATH=$SCRATCH/cache/cuda PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HOME" "$XDG_CONFIG_HOME" "$XDG_CACHE_HOME" "$XDG_DATA_HOME"

missing=0
need() {
    "$@" >/dev/null 2>&1 || { echo "missing: $*" >&2; missing=1; }
}
need test -s "$CLIP"
need test -s "$YOLO_ENGINE"
need test -s "$RESNET_ENGINE"
need command -v g++
need command -v timeout
need command -v stdbuf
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
g++ -std=c++20 -O2 -Wall -shared -fPIC -I"$DEEPSTREAM_INCLUDE" -I"$CUDA_INCLUDE" "$HERE/arms/c/yolov8_parser.cpp" -o "$YOLOV8_PARSER_LIB" || exit 1

now_us() {
    echo "${EPOCHREALTIME/[.,]/}"
}

seconds_since() {
    local us=$(($2 - $1))
    printf '%d.%02d' $((us / 1000000)) $((us % 1000000 / 10000))
}

stamp() {
    local start=$1 line
    while IFS= read -r line; do
        [[ $line == "frame "* ]] && continue
        printf '%7s %s\n' "$(seconds_since "$start" "$(now_us)")" "$line"
    done
}

replace() {
    local file=$1 old=$2 new=$3 text
    text=$(<"$file")
    if [[ $text != *"$old"* ]]; then
        echo "$(basename "$file") has no '$old'; the variant cannot be built" >&2
        return 1
    fi
    printf '%s\n' "${text/"$old"/"$new"}" >"$file"
}

prepare_arms() {
    local dir=$SCRATCH/arms.$1
    mkdir -p "$dir"
    cp -r "$HERE/arms/a" "$HERE/arms/c" "$dir/" || return 1
    case $1 in
        no_p1) replace "$dir/c/pipeline.launch" 'nvinfer name=infer_P1 config-file-path={p1}' 'identity name=infer_P1' ;;
        no_p2) replace "$dir/c/pipeline.launch" 'nvinfer name=infer_P2 config-file-path={p2}' 'identity name=infer_P2' ;;
        no_parser)
            replace "$dir/c/p1_yolov8.txt" 'network-type=0' 'network-type=100' &&
                replace "$dir/c/p1_yolov8.txt" 'custom-lib-path={parser_lib}' '' &&
                replace "$dir/c/p1_yolov8.txt" 'parse-bbox-func-name=NvDsInferParseYoloV8' ''
            ;;
        p2_gpu_engine)
            if [ ! -s "${RESNET_GPU_ENGINE:-}" ]; then
                echo "p2_gpu_engine needs RESNET_GPU_ENGINE, the ResNet50 FP16 GPU engine stage_bench.sh builds" >&2
                false
            else
                replace "$dir/c/p2_resnet50.txt" 'enable-dla=1' 'enable-dla=0'
            fi
            ;;
        p2_private_copy)
            replace "$dir/c/pipeline.launch" 'queue name=queue_P2 {queue} ! nvinfer' \
                'queue name=queue_P2 {queue} ! nvvideoconvert ! video/x-raw(memory:NVMM),format=RGBA ! nvinfer'
            ;;
        p2_scaling_gpu) replace "$dir/c/p2_resnet50.txt" 'enable-dla=1' $'enable-dla=1\nscaling-compute-hw=1' ;;
        p3_compute_gpu) replace "$dir/c/pipeline.launch" 'queue name=queue_P3 {queue} ! nvvideoconvert !' 'queue name=queue_P3 {queue} ! nvvideoconvert compute-hw=1 !' ;;
        mux_pool_16) replace "$dir/c/pipeline.launch" 'nvstreammux name=mux batch-size=1' 'nvstreammux name=mux batch-size=1 buffer-pool-size=16' ;;
    esac || return 1
    echo "$dir"
}

mode_of() {
    case $1 in
        baseline_realtime) echo realtime ;;
        *) echo capacity ;;
    esac
}

environment_of() {
    case $1 in
        blocking) echo CUDA_LAUNCH_BLOCKING=1 ;;
        p2_gpu_engine) echo "RESNET_ENGINE=$RESNET_GPU_ENGINE" ;;
        *) echo PYTHONUNBUFFERED=1 ;;
    esac
}

FIRST_ERROR='Failed in mem copy\|illegal memory access\|cudaErrorIllegalAddress'

show_failure() {
    local file=$1 error_line=$2
    if [ -n "$error_line" ]; then
        echo "--- from 15 lines before to 40 lines after the first CUDA error"
        sed -n "$((error_line > 15 ? error_line - 15 : 1)),$((error_line + 40))p" "$file"
        echo "--- nvinfer and bus errors"
        grep 'infer_P[12]\|ERROR\|error' "$file" | grep -v 'cudaErrorIllegalAddress\|illegal memory access' | tail -n 20
    fi
    echo "--- last 25 lines"
    tail -n 25 "$file"
    echo "--- kernel log, GPU and DLA lines"
    { dmesg 2>/dev/null || journalctl -k -n 400 --no-pager 2>&1; } | grep -i 'ga10b\|nvgpu\|mmu\|fault\|nvdla\|engine\|journal' | tail -n 40
}

wait_quiet() {
    local deadline=$((SECONDS + QUIET_WAIT_S))
    until quiet; do
        [ "$SECONDS" -lt "$deadline" ] || return 1
        sleep 5
    done
}

rows=()
failed_repeat=0

run_repeat() {
    local name=$1 repeat=$2 arms=$3 mode out start status verdict window_start=- first_error=- error_line frames
    mode=$(mode_of "$name")
    out=$SCRATCH/runs/$name.$repeat
    mkdir -p "$out"
    echo "=== $name mode=$mode repeat=$repeat mem_available_kb=$(awk '/^MemAvailable/ { print $2 }' /proc/meminfo) leftover_arm_c=$(pgrep -fc 'arm_c[.]py')"
    start=$(now_us)
    env PYTHONUNBUFFERED=1 "$(environment_of "$name")" timeout -k 10 "$((WARMUP_S + MEASURE_S + HANG_MARGIN_S))" \
        stdbuf -oL -eL "$arms/c/run" "$mode" "$CLIP" "$WARMUP_S" "$MEASURE_S" "$out" > >(stamp "$start" >"$out/arm.out") 2>&1 &
    child=$!
    wait "$child"
    status=$?
    child=""
    wait
    [ -e "$out/window_start" ] && window_start=$(seconds_since "$start" "$(stat -c %.6Y "$out/window_start" | tr -d .,)")
    error_line=$(grep -m1 -n "$FIRST_ERROR" "$out/arm.out" | cut -d: -f1)
    [ -z "$error_line" ] || first_error=$(sed -n "${error_line}p" "$out/arm.out" | awk '{ print $1 }')
    frames=$(grep -o 'frames_in count=[0-9]*' "$out/arm.out" | cut -d= -f2)
    if [ -n "$error_line" ]; then
        verdict=illegal_access
    elif [ "$status" = 124 ] || [ "$status" = 137 ]; then
        verdict=hung
    elif [ "$status" != 0 ] || [ ! -e "$out/window_end" ]; then
        verdict=failed
    else
        verdict=ok
    fi
    echo "status=$status verdict=$verdict window_start_s=$window_start first_error_s=$first_error window_end=$([ -e "$out/window_end" ] && echo yes || echo no) frames_in=${frames:--}"
    echo "decoder_buffer_unavailable=$(grep -c 'OutputBufferUnavailable' "$out/arm.out") segment_warnings=$(grep -c 'data flow before segment event' "$out/arm.out")"
    grep 'data flow before segment event\|OutputBufferUnavailable' "$out/arm.out" | awk '{ print "  at " $1 "s: " (/segment/ ? "segment warning" : "decoder buffer unavailable") }' | tail -n 12
    if [ "$verdict" != ok ]; then
        show_failure "$out/arm.out" "$error_line"
        failed_repeat=1
    fi
    rows+=("$name $mode $repeat $verdict $status $window_start $first_error ${frames:--}")
}

run_through_driver() {
    local arms=$1 work=$SCRATCH/runs/bench_baseline repeat out verdict error_line frames
    echo "=== bench_baseline: arm_bench.sh, capacity, $REPEATS repeats, no stop at the first failure"
    WORK=$work ARMS_DIR=$arms ARM=c MODE=capacity REPEATS=$REPEATS WARMUP_S=$WARMUP_S MEASURE_S=$MEASURE_S CLIP=$CLIP \
        timeout -k 10 "$((REPEATS * (WARMUP_S + MEASURE_S + 300 + QUIET_WAIT_S)))" "$HERE/arm_bench.sh" &
    child=$!
    wait "$child"
    echo "driver_status=$?"
    child=""
    for repeat in $(seq 1 "$REPEATS"); do
        out=$work/arm.$repeat/arm.out
        [ -e "$out" ] || continue
        error_line=$(grep -m1 -n "$FIRST_ERROR" "$out" | cut -d: -f1)
        frames=$(grep -o 'frames_in count=[0-9]*' "$out" | cut -d= -f2)
        if [ -n "$error_line" ]; then
            verdict=illegal_access
        elif grep -A1 "^@@ arm=c mode=capacity repeat=$repeat " "$work/arm.log" | grep -q '^NOT_RUN'; then
            verdict=failed
        else
            verdict=ok
        fi
        echo "repeat=$repeat verdict=$verdict frames_in=${frames:--}"
        [ "$verdict" = ok ] || show_failure "$out" "$error_line"
        rows+=("bench_baseline capacity $repeat $verdict - - - ${frames:--}")
    done
    grep '^NOT_RUN' "$work/arm.log"
    python3 "$HERE/arm_table.py" "$work/arm.log"
}

run_experiment() {
    local name=$1 arms repeat
    if ! arms=$(prepare_arms "$name"); then
        rows+=("$name $(mode_of "$name") - not_built - - - -")
        return 0
    fi
    if [ "$name" = bench_baseline ]; then
        run_through_driver "$arms"
        return 0
    fi
    for repeat in $(seq 1 "$REPEATS"); do
        if ! wait_quiet; then
            echo "load $(current_load) did not drop below 1.0 in ${QUIET_WAIT_S}s; stopping" >&2
            return 1
        fi
        failed_repeat=0
        run_repeat "$name" "$repeat" "$arms"
        [ "$failed_repeat" = 0 ] || break
    done
}

count=$(wc -w <<<"$EXPERIMENTS")
echo "experiments: $EXPERIMENTS"
echo "estimate: up to $((count * REPEATS * (WARMUP_S + MEASURE_S + 20) / 60)) min plus waits for load below 1.0; each experiment stops at its first failure"
echo "clip: $(basename "$CLIP") $(gst-discoverer-1.0 "$CLIP" 2>/dev/null | grep -m1 -i 'duration' | tr -s ' ')"
for engine in "$YOLO_ENGINE" "$RESNET_ENGINE"; do
    echo "engine: $(basename "$engine") bytes=$(stat -c %s "$engine") sha256=$(sha256sum "$engine" | cut -d' ' -f1)"
done

for experiment in $EXPERIMENTS; do
    run_experiment "$experiment" || break
done

echo "=== summary"
for row in "experiment mode repeat verdict status window_start_s first_error_s frames_in" "${rows[@]}"; do
    printf '%-18s %-9s %-6s %-14s %-6s %-14s %-22s %s\n' $row
done
