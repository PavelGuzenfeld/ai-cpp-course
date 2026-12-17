#!/bin/bash
set -u
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}
DURATION=${DURATION:-20}
REPEATS=${REPEATS:-2}
INPUT_SHAPES=${INPUT_SHAPES:-data:1x3x224x224}

log_value() {
    awk -v key="$2" '
        $0 ~ /\[I\] Throughput:/ && key == "qps" { print $(NF-1) }
        $0 ~ /\[I\] Latency: min/ && key != "qps" {
            match($0, key " = [0-9.]+")
            print substr($0, RSTART + length(key) + 3, RLENGTH - length(key) - 3)
        }' "$1"
}

row() {
    local setup=$1 baseline=$2
    shift 2
    local total mean worst ratio
    total=$(for f in "$@"; do log_value "$f" qps; done | awk '{s += $1} END {printf "%.1f", s}')
    mean=$(for f in "$@"; do log_value "$f" mean; done | awk '{s += $1; n++} END {printf "%.2f", s / n}')
    worst=$(for f in "$@"; do log_value "$f" max; done | sort -g | tail -1 | awk '{printf "%.2f", $1}')
    if [ "$baseline" = "-" ]; then baseline=$total; fi
    ratio=$(awk -v t="$total" -v b="$baseline" 'BEGIN {printf "%.2fx", t / b}')
    printf '%s\t%s\t%s\t%s\t%s\n' "$setup" "$total" "$mean" "$worst" "$ratio"
}

if [ "${1:-}" = "--parse" ]; then
    shift
    row "$@"
    exit 0
fi

MODEL=${1:?usage: process_layout_bench.sh MODEL.onnx|MODEL.plan}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

case $MODEL in
    *.onnx)
        "$TRTEXEC" --onnx="$MODEL" --fp16 --shapes="$INPUT_SHAPES" \
            --saveEngine="$WORK/model.plan" >"$WORK/build.log" 2>&1 || exit 1
        ENGINE=$WORK/model.plan ;;
    *) ENGINE=$MODEL ;;
esac

infer() {
    "$TRTEXEC" --loadEngine="$ENGINE" --shapes="$INPUT_SHAPES" --duration="$DURATION" \
        --warmUp=500 --noDataTransfers --useSpinWait --streams="$1" >"$2" 2>&1
}

run_processes() {
    local n=$1 tag=$2 i
    for i in $(seq 1 "$n"); do infer 1 "$WORK/$tag.$i.log" & done
    wait
}

run_streams() {
    infer "$1" "$WORK/$2.1.log"
}

BASELINE=-
printf 'setup\ttotal_qps\tper_model_mean_ms\tper_model_worst_ms\tvs_one_alone\n'
for rep in $(seq 1 "$REPEATS"); do
    run_streams 1 "alone.$rep"
    [ "$BASELINE" = "-" ] && BASELINE=$(row x - "$WORK/alone.$rep.1.log" | cut -f2)
    row "1 model alone" "$BASELINE" "$WORK/alone.$rep.1.log"
    for n in 2 4; do
        run_processes "$n" "p$n.$rep"
        row "$n models, $n processes" "$BASELINE" "$WORK"/p"$n.$rep".*.log
        run_streams "$n" "s$n.$rep"
        row "$n models, $n streams, 1 process" "$BASELINE" "$WORK/s$n.$rep.1.log"
    done
done
