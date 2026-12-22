#!/bin/bash
set -u

: "${CLIP:?CLIP must name the 1080p30 H.264 clip, transcoded off-board as the README says}"
: "${YOLO_ONNX:?YOLO_ONNX must name the YOLOv8s ONNX file}"
: "${RESNET_ONNX:?RESNET_ONNX must name the ResNet50 ONNX file}"
: "${YOLO_WEIGHTS:?YOLO_WEIGHTS must name yolov8s.pt}"
: "${RESNET_WEIGHTS:?RESNET_WEIGHTS must name resnet50-11ad3fa6.pth}"
HERE=$(cd "$(dirname "$0")" && pwd)
LOADAVG=${LOADAVG:-/proc/loadavg}
MAX_LOAD=${MAX_LOAD:-1.0}
QUIET_WAIT_S=${QUIET_WAIT_S:-900}
POLL_S=${POLL_S:-5}
JETSON_INDEX=${JETSON_INDEX:-https://pypi.jetson-ai-lab.io/jp6/cu126}
STAGE_BENCH=${STAGE_BENCH:-$HERE/stage_bench.sh}
ARM_BENCH=${ARM_BENCH:-$HERE/arm_bench.sh}
ARM_C_BOARD=${ARM_C_BOARD:-$HERE/arm_c_board.sh}
ARM_D_BOARD=${ARM_D_BOARD:-$HERE/arm_d_board.sh}
ARMS_DIR=${ARMS_DIR:-$HERE/arms}
export REPEATS=${REPEATS:-3} WARMUP_S=${WARMUP_S:-10} MEASURE_S=${MEASURE_S:-60}
export LOADAVG MAX_LOAD QUIET_WAIT_S ARMS_DIR CLIP YOLO_WEIGHTS RESNET_WEIGHTS

current_load() {
    cut -d' ' -f1 "$LOADAVG"
}

below_max() {
    awk -v l="$1" -v m="$MAX_LOAD" 'BEGIN { exit !(l < m) }'
}

load=$(current_load)
if ! below_max "$load"; then
    echo "load $load is not below $MAX_LOAD; refusing to start" >&2
    exit 1
fi

missing=0
need() {
    "$@" >/dev/null 2>&1 || { echo "missing: $*" >&2; missing=1; }
}
need command -v python3
need test -s "$CLIP"
need test -s "$YOLO_ONNX"
need test -s "$RESNET_ONNX"
need test -s "$YOLO_WEIGHTS"
need test -s "$RESNET_WEIGHTS"
[ "$missing" = 0 ] || exit 1

SCRATCH=$(mktemp -d /tmp/l24-full.XXXXXX)
trap 'rm -rf "$SCRATCH"' EXIT
trap 'exit 1' INT TERM
SITE=$SCRATCH/site
LOGS=$SCRATCH/logs
export HOME=$SCRATCH/home XDG_CONFIG_HOME=$SCRATCH/config XDG_CACHE_HOME=$SCRATCH/cache XDG_DATA_HOME=$SCRATCH/data
export GST_REGISTRY=$SCRATCH/cache/gst-registry.bin CUDA_CACHE_PATH=$SCRATCH/cache/cuda PYTHONDONTWRITEBYTECODE=1
export YOLO_CONFIG_DIR=$SCRATCH/config/ultralytics MPLCONFIGDIR=$SCRATCH/config/matplotlib
export TORCH_HOME=$SCRATCH/cache/torch_home YOLO_AUTOINSTALL=False
mkdir -p "$HOME" "$XDG_CONFIG_HOME" "$XDG_CACHE_HOME" "$XDG_DATA_HOME" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$TORCH_HOME" "$SITE" "$LOGS"

wait_quiet() {
    local deadline=$((SECONDS + QUIET_WAIT_S)) now
    until now=$(current_load); below_max "$now"; do
        if [ "$SECONDS" -ge "$deadline" ]; then
            echo "load $now did not drop below $MAX_LOAD in ${QUIET_WAIT_S}s; stopping before arm $1" >&2
            return 1
        fi
        sleep "$POLL_S"
    done
}

build_engines() {
    mkdir -p "$SCRATCH/engines"
    WORK=$SCRATCH/engines ENGINES_ONLY=1 "$STAGE_BENCH" >"$SCRATCH/engines/build.out" 2>&1 || {
        tail -n 40 "$SCRATCH/engines/build.out" >&2
        return 1
    }
    export YOLO_ENGINE=$SCRATCH/engines/yolov8_gpu.engine RESNET_ENGINE=$SCRATCH/engines/resnet50_dla.engine RESNET_GPU_ENGINE=$SCRATCH/engines/resnet50_gpu.engine
    test -s "$YOLO_ENGINE" && test -s "$RESNET_ENGINE" && test -s "$RESNET_GPU_ENGINE"
}

install_python_arms() {
    local requirements=$ARMS_DIR/a/requirements.txt
    local jetson_pins ultralytics_pins
    jetson_pins=$(grep -E '^(torch|torchvision)==' "$requirements")
    ultralytics_pins=$(grep -E '^(ultralytics|numpy)==' "$requirements")
    python3 -m pip install --no-cache-dir --no-deps --target "$SITE" --index-url "$JETSON_INDEX" $jetson_pins &&
        python3 -m pip install --no-cache-dir --no-deps --target "$SITE" $ultralytics_pins &&
        python3 -m pip install --no-cache-dir --target "$SITE" matplotlib pillow pyyaml requests scipy psutil polars ultralytics-thop &&
        (cd "$SCRATCH" && PYTHONPATH=$SITE python3 -c '
import sys, cv2, torch, ultralytics
assert cv2.__version__.startswith("4.8"), cv2.__version__
assert not cv2.__file__.startswith(sys.argv[1]), cv2.__file__
assert torch.cuda.is_available()
' "$SITE")
}

run_bench_arm() {
    local arm=$1 mode status=0
    for mode in capacity realtime; do
        PYTHONPATH=$SITE${PYTHONPATH:+:$PYTHONPATH} ARM=$arm MODE=$mode WORK=$SCRATCH/$arm-$mode LOG=$LOGS/$arm-$mode.log \
            "$ARM_BENCH" || status=1
    done
    return $status
}

run_arm() {
    case $1 in
        a) [ "$python_ready" = 1 ] && run_bench_arm a ;;
        b) [ "$python_ready$engines_ready" = 11 ] && run_bench_arm b ;;
        c) [ "$engines_ready" = 1 ] && LOG_COPY_DIR=$LOGS "$ARM_C_BOARD" ;;
        d) [ "$engines_ready" = 1 ] && LOG_COPY_DIR=$LOGS "$ARM_D_BOARD" ;;
    esac
}

skip_reason() {
    case $1 in
        a) [ "$python_ready" = 1 ] || echo "python dependencies not installed" ;;
        b) [ "$python_ready" = 1 ] || echo "python dependencies not installed"
           [ "$engines_ready" = 1 ] || echo "engines not built" ;;
        c | d) [ "$engines_ready" = 1 ] || echo "engines not built" ;;
    esac
}

python_ready=0
engines_ready=0
build_engines && engines_ready=1 || echo "engine build failed" >&2
install_python_arms && python_ready=1 || echo "python dependency install failed" >&2

failed=""
stopped=""
for arm in a b c d; do
    reason=$(skip_reason "$arm")
    if [ -n "$reason" ]; then
        echo "arm $arm skipped: $reason" >&2
        failed="$failed $arm"
        continue
    fi
    wait_quiet "$arm" || { stopped=$arm; break; }
    run_arm "$arm" || { echo "arm $arm failed" >&2; failed="$failed $arm"; }
done

logs=()
rejected=0
for mode in capacity realtime; do
    for arm in a b c d; do
        log=$LOGS/$arm-$mode.log
        [ -s "$log" ] || continue
        if error=$(python3 "$HERE/arm_table.py" "$log" 2>&1 >/dev/null); then
            logs+=("$log")
        else
            echo "arm_table rejected $arm $mode: $error" >&2
            rejected=1
        fi
    done
done
[ "${#logs[@]}" -eq 0 ] || python3 "$HERE/arm_table.py" "${logs[@]}"

if [ "$engines_ready" = 1 ]; then
    python3 "$HERE/dla_placement.py" "$SCRATCH/engines/resnet50_dla.layers.json" "$SCRATCH/engines/resnet50_dla.build.log" || rejected=1
fi

not_run=0
for log in "$LOGS"/*.log; do
    [ -e "$log" ] && grep -q '^NOT_RUN' "$log" || continue
    not_run=1
    name=$(basename "$log" .log)
    for out in "$SCRATCH/${name}"/arm.*/arm.out; do
        [ -e "$out" ] || continue
        echo "== ${name%-*} ${name#*-} $(basename "$(dirname "$out")")"
        tail -n 40 "$out"
    done
done

[ -z "$failed" ] || echo "arms that failed or were skipped:$failed" >&2
[ -z "$stopped" ] || echo "stopped before arm $stopped: board load stayed high" >&2
[ -z "$failed$stopped" ] && [ "$not_run" = 0 ] && [ "$rejected" = 0 ]
