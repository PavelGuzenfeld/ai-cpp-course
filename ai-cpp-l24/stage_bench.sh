#!/bin/bash
set -eu

: "${WORK:?WORK must name a scratch directory}"
HERE=$(cd "$(dirname "$0")" && pwd)
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}
VPI_ROOT=${VPI_ROOT:-/opt/nvidia/vpi3}
REPEATS=${REPEATS:-3}
ITERATIONS=${ITERATIONS:-500}
MAX_LOAD=${MAX_LOAD:-1.0}
QUIET_WAIT_S=${QUIET_WAIT_S:-900}
LOG=${LOG:-$WORK/stage.log}
STAGES=${STAGES:-all}

selected() {
    [ "$STAGES" = all ] && return 0
    case " $STAGES " in
        *" $1:$2 "* | *" $1:$2:${3:-} "*) return 0 ;;
    esac
    return 1
}

require_quiet() {
    local deadline=$((SECONDS + QUIET_WAIT_S)) load
    while load=$(cut -d' ' -f1 /proc/loadavg); ! awk -v l="$load" -v m="$MAX_LOAD" 'BEGIN { exit !(l < m) }'; do
        if [ "$SECONDS" -ge "$deadline" ]; then
            echo "load $load did not drop below $MAX_LOAD in ${QUIET_WAIT_S}s; refusing to measure" >&2
            exit 1
        fi
        sleep 5
    done
}

build_engine() {
    local name=$1 onnx=$2
    [ -s "$WORK/$name.engine" ] && return 0
    shift 2
    "$TRTEXEC" --onnx="$onnx" --fp16 --saveEngine="$WORK/$name.engine" "$@" \
        >"$WORK/$name.build.log" 2>&1
}

build_probe() {
    g++ -std=c++17 -O2 -I"$VPI_ROOT/include" "$HERE/stage_probe.cpp" \
        -L"$VPI_ROOT/lib64" -lnvvpi -Wl,-rpath,"$VPI_ROOT/lib64" -o "$WORK/stage_probe"
}

emit() {
    local stage=$1 engine=$2 repeat=$3 window=${WINDOW:-}
    shift 3
    selected "$stage" "$engine" "$window" || return 0
    printf '@@ stage=%s engine=%s repeat=%s%s\n' "$stage" "$engine" "$repeat" "${window:+ window=$window}" >>"$LOG"
    require_quiet
    if ! "$@" >"$WORK/last.out" 2>&1; then
        printf 'NOT_RUN reason=%s exited non-zero\n' "$1" >>"$LOG"
        return 0
    fi
    grep -E 'GPU Compute Time|STAGE_MS|NOT_RUN' "$WORK/last.out" >>"$LOG" ||
        printf 'NOT_RUN reason=no timing line in tool output\n' >>"$LOG"
}

engine_label() {
    case $1 in
        cpu) echo CPU ;;
        cuda) echo GPU ;;
        vic) echo VIC ;;
        pva) echo PVA ;;
        ofa) echo OFA ;;
    esac
}

trt_time() {
    local engine=$1
    shift
    "$TRTEXEC" --loadEngine="$WORK/$engine.engine" --noDataTransfers --useSpinWait \
        --warmUp=1000 --duration=0 --iterations="$ITERATIONS" "$@"
}

record_environment() {
    {
        echo "meta power=$(nvpmodel -q 2>/dev/null | tail -n 2 | head -n 1)"
        echo "meta load=$(cut -d' ' -f1-3 /proc/loadavg)"
    } >>"$LOG"
}

require_quiet
: >"$LOG"
record_environment
[ "${ENGINES_ONLY:-0}" = 1 ] || build_probe
if [ "$STAGES" = all ]; then
    : "${YOLO_ONNX:?YOLO_ONNX must name the YOLOv8 ONNX file}"
    : "${RESNET_ONNX:?RESNET_ONNX must name the ResNet50 ONNX file}"
    build_engine yolov8_gpu "$YOLO_ONNX"
    build_engine resnet50_gpu "$RESNET_ONNX" --shapes=data:1x3x224x224
    build_engine resnet50_dla "$RESNET_ONNX" --shapes=data:1x3x224x224 --useDLACore=0 --allowGPUFallback \
        --profilingVerbosity=detailed --exportLayerInfo="$WORK/resnet50_dla.layers.json" || true
fi
[ "${ENGINES_ONLY:-0}" != 1 ] || exit 0

for repeat in $(seq 1 "$REPEATS"); do
    for backend in cpu cuda vic; do
        emit resize_cvt "$(engine_label "$backend")" "$repeat" "$WORK/stage_probe" resize_cvt "$backend"
    done
    emit yolov8 GPU "$repeat" trt_time yolov8_gpu
    emit resnet50 GPU "$repeat" trt_time resnet50_gpu
    emit resnet50 DLA "$repeat" trt_time resnet50_dla --useDLACore=0
    for backend in cpu cuda; do
        WINDOW=15 emit p3_flow "$(engine_label "$backend")" "$repeat" "$WORK/stage_probe" p3_flow "$backend" 15
    done
    for backend in cpu cuda; do
        WINDOW=11 emit p3_flow "$(engine_label "$backend")" "$repeat" "$WORK/stage_probe" p3_flow "$backend" 11
    done
    for window in 7 9 11; do
        WINDOW=$window emit p3_flow PVA "$repeat" "$WORK/stage_probe" p3_flow pva "$window"
    done
    for backend in cpu cuda pva; do
        emit p3_pyramid "$(engine_label "$backend")" "$repeat" "$WORK/stage_probe" p3_pyramid "$backend"
        WINDOW=11 emit p3_lk "$(engine_label "$backend")" "$repeat" "$WORK/stage_probe" p3_lk "$backend" 11
    done
    emit p3_submit_floor PVA "$repeat" "$WORK/stage_probe" p3_submit_floor pva
    for format in Y8 Y8_ER U16; do
        WINDOW=11 emit "p3_flow_$(echo "$format" | tr A-Z a-z)" PVA "$repeat" "$WORK/stage_probe" p3_flow pva 11 "$format"
    done
    emit p3_flow_dense OFA "$repeat" "$WORK/stage_probe" p3_flow_dense ofa
done
