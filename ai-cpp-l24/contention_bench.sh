#!/bin/bash
set -eu

: "${WORK:?WORK must name a scratch directory}"
HERE=$(cd "$(dirname "$0")" && pwd)
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}
VPI_ROOT=${VPI_ROOT:-/opt/nvidia/vpi3}
REPEATS=${REPEATS:-3}
WINDOW_S=${WINDOW_S:-10}
SETTLE_S=${SETTLE_S:-3}
LK_WINDOW=${LK_WINDOW:-11}
MAX_LOAD=${MAX_LOAD:-1.0}
QUIET_WAIT_S=${QUIET_WAIT_S:-900}
CORUNNERS=${CORUNNERS:-none pva ofa cuda cpu}
LOG=${LOG:-$WORK/contention.log}
VICTIMS="yolov8_gpu resnet50_gpu"
PROBE_PID=
SAMPLER_PID=

stop_background() {
    [ -z "$PROBE_PID" ] || kill -TERM "$PROBE_PID" 2>/dev/null || true
    [ -z "$SAMPLER_PID" ] || kill "$SAMPLER_PID" 2>/dev/null || true
    PROBE_PID=
    SAMPLER_PID=
}
trap stop_background EXIT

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

build_probe() {
    g++ -std=c++17 -O2 -I"$VPI_ROOT/include" "$HERE/stage_probe.cpp" \
        -L"$VPI_ROOT/lib64" -lnvvpi -Wl,-rpath,"$VPI_ROOT/lib64" -o "$WORK/stage_probe"
}

ensure_engines() {
    local name
    for name in $VICTIMS; do
        [ -s "$WORK/$name.engine" ] && continue
        STAGES=all ENGINES_ONLY=1 LOG="$WORK/engines.log" "$HERE/stage_bench.sh"
        return 0
    done
}

gpu_load_file() {
    local candidates candidate
    if [ -n "${GPU_LOAD_FILE+x}" ]; then
        candidates=("$GPU_LOAD_FILE")
    else
        candidates=(/sys/devices/platform/bus@0/17000000.gpu/load /sys/devices/platform/gpu.0/load /sys/devices/gpu.0/load)
    fi
    for candidate in "${candidates[@]}"; do
        if cat "$candidate" >/dev/null 2>&1; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

cpu_counters() {
    awk '/^cpu / { total = 0; for (i = 2; i <= 9; i++) total += $i; print total - $5 - $6, total }' /proc/stat
}

sample_gpu_load() {
    while :; do
        cat "$1" >>"$2" 2>/dev/null || true
        sleep 0.2
    done
}

probe_args() {
    [ "$1" = ofa ] && echo p3_flow_dense ofa || echo p3_flow "$1" "$LK_WINDOW"
}

start_corunner() {
    local corunner=$1
    "$PROBE" $(probe_args "$corunner") --corun >"$WORK/corun.out" 2>&1 &
    PROBE_PID=$!
    sleep "$SETTLE_S"
    kill -0 "$PROBE_PID" 2>/dev/null && return 0
    wait "$PROBE_PID" || true
    PROBE_PID=
    grep -m1 NOT_RUN "$WORK/corun.out" >>"$LOG" ||
        echo "NOT_RUN reason=co-runner exited before the window" >>"$LOG"
    return 1
}

stop_corunner() {
    kill -TERM "$PROBE_PID"
    wait "$PROBE_PID" || true
    PROBE_PID=
}

run_victims() {
    local name pid pids=() failed=0
    for name in $VICTIMS; do
        "$TRTEXEC" --loadEngine="$WORK/$name.engine" --noDataTransfers --useSpinWait \
            --warmUp=1000 --duration="$WINDOW_S" --iterations=10 >"$WORK/$name.out" 2>&1 &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    return "$failed"
}

victim_median() {
    sed -n 's/.*GPU Compute Time:.*median = \([0-9.]*\) ms.*/\1/p' "$WORK/$1.out" | head -n 1
}

cpu_percent() {
    local before=($1) after=($2)
    awk -v b="${before[0]}" -v t="${before[1]}" -v ab="${after[0]}" -v at="${after[1]}" \
        'BEGIN { printf "%.1f", 100 * (ab - b) / (at - t) }'
}

gpu_percent() {
    awk '{ sum += $1; n++ } END { if (n) printf "%.1f", sum / n / 10; else printf "n/a" }' "$1"
}

measure() {
    local corunner=$1 repeat=$2 name median cpu_before cpu_after gpu_file
    printf '@@ corunner=%s repeat=%s\n' "$corunner" "$repeat" >>"$LOG"
    require_quiet
    if [ "$corunner" != none ]; then
        start_corunner "$corunner" || return 0
    fi
    : >"$WORK/gpu.samples"
    if gpu_file=$(gpu_load_file); then
        sample_gpu_load "$gpu_file" "$WORK/gpu.samples" &
        SAMPLER_PID=$!
    fi
    cpu_before=$(cpu_counters)
    run_victims || echo "trtexec exited non-zero" >"$WORK/victim.failed"
    cpu_after=$(cpu_counters)
    [ -z "$SAMPLER_PID" ] || kill "$SAMPLER_PID" 2>/dev/null || true
    SAMPLER_PID=
    [ "$corunner" = none ] || stop_corunner
    if [ -e "$WORK/victim.failed" ]; then
        rm "$WORK/victim.failed"
        echo "NOT_RUN reason=trtexec exited non-zero" >>"$LOG"
        return 0
    fi
    for name in $VICTIMS; do
        median=$(victim_median "$name")
        [ -n "$median" ] || { echo "NOT_RUN reason=no timing line from $name" >>"$LOG"; return 0; }
        printf 'VICTIM_MS stage=%s median=%s\n' "${name%_gpu}" "$median" >>"$LOG"
    done
    printf 'LOAD cpu_pct=%s gpu_pct=%s\n' "$(cpu_percent "$cpu_before" "$cpu_after")" \
        "$(gpu_percent "$WORK/gpu.samples")" >>"$LOG"
    [ "$corunner" = none ] || grep -m1 CORUN_STATS "$WORK/corun.out" >>"$LOG" ||
        echo "NOT_RUN reason=co-runner printed no stats" >>"$LOG"
}

require_quiet
ensure_engines
[ -n "${PROBE:-}" ] || { build_probe; PROBE=$WORK/stage_probe; }
: >"$LOG"
echo "meta load=$(cut -d' ' -f1-3 /proc/loadavg)" >>"$LOG"
for repeat in $(seq 1 "$REPEATS"); do
    for corunner in $CORUNNERS; do
        measure "$corunner" "$repeat"
    done
done
