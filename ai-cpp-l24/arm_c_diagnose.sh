#!/bin/bash
set -u

ROUND_TWO="bench_baseline p2_gpu_engine p2_private_copy p2_scaling_gpu p3_compute_gpu mux_pool_16"
ROUND_THREE="after_gpu_load after_dla_load after_arm_b"
ROUND_FOUR="pre_baseline pre_p3_copy_vic pre_p3_compute_gpu pre_p3_leaky_queue pre_appsink_drop pre_decoder_extra_surfaces"
CONFIRM="pre_baseline pre_p3_copy_vic pre_p3_compute_gpu after_arm_b_fixed"
KNOWN_EXPERIMENTS="baseline_capacity baseline_realtime no_p2 no_p1 no_parser blocking $ROUND_TWO $ROUND_THREE $ROUND_FOUR after_arm_b_fixed"
EXPERIMENTS=${EXPERIMENTS:-$CONFIRM}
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
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}
LOAD_S=${LOAD_S:-300}
ARM_B_REPEATS=${ARM_B_REPEATS:-3}
JETSON_INDEX=${JETSON_INDEX:-https://pypi.jetson-ai-lab.io/jp6/cu126}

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
case " $EXPERIMENTS " in
    *" after_gpu_load "* | *" after_dla_load "* | *" pre_"*) need test -x "$TRTEXEC" ;;
esac
case " $EXPERIMENTS " in
    *" after_arm_b "* | *" after_arm_b_fixed "*) [ -n "${ARM_B_SITE:-}" ] || need python3 -m pip --version ;;
esac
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
        *_fixed) ;;
        *) replace "$dir/c/pipeline.launch" 'nvvideoconvert{p3_convert} !' 'nvvideoconvert !' || return 1 ;;
    esac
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
        pre_p3_copy_vic) replace "$dir/c/pipeline.launch" 'queue name=queue_P3 {queue} ! nvvideoconvert !' 'queue name=queue_P3 {queue} ! nvvideoconvert copy-hw=2 !' ;;
        pre_p3_compute_gpu) replace "$dir/c/pipeline.launch" 'queue name=queue_P3 {queue} ! nvvideoconvert !' 'queue name=queue_P3 {queue} ! nvvideoconvert compute-hw=1 !' ;;
        pre_p3_leaky_queue) replace "$dir/c/pipeline.launch" 'queue name=queue_P3 {queue} !' 'queue name=queue_P3 {queue} leaky=downstream !' ;;
        pre_appsink_drop) replace "$dir/c/pipeline.launch" 'max-buffers=1 drop=false' 'max-buffers=1 drop=true' ;;
        pre_decoder_extra_surfaces) replace "$dir/c/pipeline.launch" 'nvurisrcbin uri={uri} file-loop=true' 'nvurisrcbin uri={uri} file-loop=true num-extra-surfaces=8' ;;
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

kernel_log() {
    local since=$1 through=$2 lines
    lines=$(journalctl -k --since "@$since" --until "@$through" --no-pager -o cat 2>/dev/null)
    [ -n "$lines" ] || lines=$(dmesg 2>/dev/null | tail -n 300)
    echo "--- kernel log from 3 s before to 3 s after the first CUDA error: GPU, DLA, MMU and fault lines, first 80 of $(grep -ci 'nvgpu\|ga10b\|nvdla\|mmu\|fault\|client\|addr' <<<"$lines")"
    grep -i 'nvgpu\|ga10b\|nvdla\|mmu\|fault\|client\|addr' <<<"$lines" | head -n 80
}

board_state() {
    local zone node
    echo "state: $(for zone in /sys/class/thermal/thermal_zone*; do printf '%s=%s ' "$(cat "$zone/type" 2>/dev/null)" "$(cat "$zone/temp" 2>/dev/null)"; done)"
    for node in /sys/class/devfreq/*; do
        [ -r "$node/cur_freq" ] && echo "state: $(basename "$node") cur_freq=$(cat "$node/cur_freq") max_freq=$(cat "$node/max_freq" 2>/dev/null)"
    done
    echo "state: power $(timeout 5 nvpmodel -q 2>/dev/null | tail -n 2 | head -n 1)"
    echo "state: tegrastats $(timeout 3 tegrastats --interval 1000 2>/dev/null | head -n 1)"
}

show_failure() {
    local file=$1 error_line=$2 since=$3 through=$4
    if [ -n "$error_line" ]; then
        echo "--- from 15 lines before to 40 lines after the first CUDA error"
        sed -n "$((error_line > 15 ? error_line - 15 : 1)),$((error_line + 40))p" "$file"
        echo "--- nvinfer and bus errors"
        grep 'infer_P[12]\|ERROR\|error' "$file" | grep -v 'cudaErrorIllegalAddress\|illegal memory access' | tail -n 20
    fi
    echo "--- last 25 lines"
    tail -n 25 "$file"
    kernel_log "$since" "$through"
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
    board_state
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
        local since=$((start / 1000000)) through
        through=$(date +%s)
        if [ "$first_error" != - ]; then
            since=$((start / 1000000 + ${first_error%.*} - 3))
            through=$((since + 7))
        fi
        show_failure "$out/arm.out" "$error_line" "$since" "$through"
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
        [ "$verdict" = ok ] || show_failure "$out" "$error_line" "$(($(stat -c %Y "$out") - 5))" "$(($(stat -c %Y "$out") + 2))"
        rows+=("bench_baseline capacity $repeat $verdict - - - ${frames:--}")
    done
    grep '^NOT_RUN' "$work/arm.log"
    python3 "$HERE/arm_table.py" "$work/arm.log"
}

run_child() {
    "$@" &
    child=$!
    wait "$child"
    local status=$?
    child=""
    return $status
}

install_arm_b_site() {
    if [ -n "${ARM_B_SITE:-}" ]; then
        echo "$ARM_B_SITE"
        return 0
    fi
    local site=$SCRATCH/site requirements=$HERE/arms/a/requirements.txt jetson_pins ultralytics_pins
    jetson_pins=$(grep -E '^(torch|torchvision)==' "$requirements")
    ultralytics_pins=$(grep -E '^(ultralytics|numpy)==' "$requirements")
    mkdir -p "$site"
    python3 -m pip install -q --no-cache-dir --no-deps --target "$site" --index-url "$JETSON_INDEX" $jetson_pins >&2 &&
        python3 -m pip install -q --no-cache-dir --no-deps --target "$site" $ultralytics_pins >&2 &&
        python3 -m pip install -q --no-cache-dir --target "$site" matplotlib pillow pyyaml requests scipy psutil polars ultralytics-thop >&2 &&
        (cd "$SCRATCH" && PYTHONPATH=$site python3 -c 'import torch; assert torch.cuda.is_available()') >&2 &&
        echo "$site"
}

run_arm_b() {
    local site work=$SCRATCH/runs/arm_b
    if ! site=$(install_arm_b_site); then
        echo "arm B dependencies did not install" >&2
        return 1
    fi
    mkdir -p "$SCRATCH/config/ultralytics" "$SCRATCH/config/matplotlib" "$SCRATCH/cache/torch_home"
    PYTHONPATH=$site YOLO_CONFIG_DIR=$SCRATCH/config/ultralytics MPLCONFIGDIR=$SCRATCH/config/matplotlib \
        TORCH_HOME=$SCRATCH/cache/torch_home YOLO_AUTOINSTALL=False WORK=$work ARMS_DIR=$HERE/arms ARM=b MODE=capacity \
        REPEATS=$ARM_B_REPEATS WARMUP_S=$WARMUP_S MEASURE_S=$MEASURE_S CLIP=$CLIP \
        run_child timeout -k 10 "$((ARM_B_REPEATS * (WARMUP_S + MEASURE_S + 300 + QUIET_WAIT_S)))" "$HERE/arm_bench.sh"
    local status=$?
    grep '^@@\|^NOT_RUN\|^frames_in\|^cpu_cores' "$work/arm.log"
    return $status
}

prelude() {
    local name=$1 status=0 out=$SCRATCH/runs/prelude.$1.out
    mkdir -p "$SCRATCH/runs"
    case $name in
        after_gpu_load | pre_*)
            echo "--- prelude: trtexec on the YOLOv8 GPU engine for ${LOAD_S}s"
            run_child timeout -k 10 "$((LOAD_S + 120))" "$TRTEXEC" --loadEngine="$YOLO_ENGINE" --duration="$LOAD_S" >"$out" 2>&1 || status=$?
            ;;
        after_dla_load)
            echo "--- prelude: trtexec on the ResNet50 DLA engine, DLA core 0, for ${LOAD_S}s"
            run_child timeout -k 10 "$((LOAD_S + 120))" "$TRTEXEC" --loadEngine="$RESNET_ENGINE" --useDLACore=0 --duration="$LOAD_S" >"$out" 2>&1 || status=$?
            ;;
        after_arm_b | after_arm_b_fixed)
            echo "--- prelude: arm B, capacity, $ARM_B_REPEATS repeats through arm_bench.sh"
            run_arm_b >"$out" 2>&1 || status=$?
            ;;
        *) return 0 ;;
    esac
    echo "prelude_status=$status"
    grep -i 'throughput\|GPU Compute Time: min\|^@@\|^NOT_RUN\|^frames_in\|^cpu_cores' "$out" | tail -n 20
    [ "$status" = 0 ] || tail -n 20 "$out"
    board_state
    return "$status"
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
    if ! wait_quiet; then
        echo "load $(current_load) did not drop below 1.0 in ${QUIET_WAIT_S}s; stopping" >&2
        return 1
    fi
    if ! prelude "$name"; then
        rows+=("$name $(mode_of "$name") - prelude_failed - - - -")
        return 0
    fi
    for repeat in $(seq 1 "$(repeats_of "$name")"); do
        if ! wait_quiet; then
            echo "load $(current_load) did not drop below 1.0 in ${QUIET_WAIT_S}s; stopping" >&2
            return 1
        fi
        failed_repeat=0
        run_repeat "$name" "$repeat" "$arms"
        [ "$failed_repeat" = 0 ] || [ "$name" = pre_baseline ] || break
    done
}

repeats_of() {
    case $1 in
        pre_baseline) echo "${CONTROL_REPEATS:-$REPEATS}" ;;
        pre_p3_copy_vic | pre_p3_compute_gpu) echo "${CONFIRM_REPEATS:-10}" ;;
        *) echo "$REPEATS" ;;
    esac
}

echo "experiments: $EXPERIMENTS"
echo "nvvideoconvert: $(gst-inspect-1.0 nvvideoconvert 2>/dev/null | grep -A5 '^ *copy-hw\|^ *compute-hw' | tr -s ' ' | tr '\n' ' ')"
arm_c_repeats=0
prelude_s=0
for experiment in $EXPERIMENTS; do
    arm_c_repeats=$((arm_c_repeats + $(repeats_of "$experiment")))
    case $experiment in
        after_gpu_load | after_dla_load | pre_*) prelude_s=$((prelude_s + LOAD_S)) ;;
        after_arm_b | after_arm_b_fixed) prelude_s=$((prelude_s + ARM_B_REPEATS * (WARMUP_S + MEASURE_S + 30) + 300)) ;;
    esac
done
echo "estimate: up to $(((arm_c_repeats * (WARMUP_S + MEASURE_S + 20) + prelude_s) / 60)) min plus waits for load below 1.0; each experiment but pre_baseline stops at its first failure"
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
