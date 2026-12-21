#!/bin/bash
set -u

: "${MODE:?MODE must be capacity or realtime}"
: "${CLIP:?CLIP must name the normal 75 s clip, transcoded off-board as the README says}"
: "${LONG_CLIP:?LONG_CLIP must name the longer clip, transcoded off-board as the README says}"
HERE=$(cd "$(dirname "$0")" && pwd)
ARMS=${ARMS:-a}
WORK=${WORK:-$(mktemp -d)}
LOADAVG=${LOADAVG:-/proc/loadavg}
MAX_LOAD=${MAX_LOAD:-1.0}
QUIET_WAIT_S=${QUIET_WAIT_S:-900}
POLL_S=${POLL_S:-5}
ARM_BENCH=${ARM_BENCH:-$HERE/arm_bench.sh}
ARM_C_BOARD=${ARM_C_BOARD:-$HERE/arm_c_board.sh}
ARM_D_BOARD=${ARM_D_BOARD:-$HERE/arm_d_board.sh}

for arm in $ARMS; do
    case $arm in
        a | b | c | d) ;;
        *) echo "unknown arm $arm; arms are a, b, c, d" >&2; exit 2 ;;
    esac
done
[ -s "$LONG_CLIP" ] || { echo "missing: $LONG_CLIP" >&2; exit 2; }
[ -s "$CLIP" ] || { echo "missing: $CLIP" >&2; exit 2; }
[ "$(realpath "$CLIP")" != "$(realpath "$LONG_CLIP")" ] || { echo "LONG_CLIP must differ from CLIP" >&2; exit 2; }

current_load() {
    cut -d' ' -f1 "$LOADAVG"
}

below_max() {
    awk -v l="$1" -v m="$MAX_LOAD" 'BEGIN { exit !(l < m) }'
}

wait_quiet() {
    local deadline=$((SECONDS + QUIET_WAIT_S)) now
    until now=$(current_load); below_max "$now"; do
        if [ "$SECONDS" -ge "$deadline" ]; then
            echo "load $now did not drop below $MAX_LOAD in ${QUIET_WAIT_S}s; stopping before arm $1" >&2
            exit 1
        fi
        sleep "$POLL_S"
    done
}

run_arm() {
    local arm=$1 clip=$2 dir=$3
    wait_quiet "$arm"
    mkdir -p "$dir/$arm.work" "$dir/$arm.board"
    case $arm in
        a | b) ARM=$arm CLIP=$clip WORK=$dir/$arm.work LOG=$dir/$arm.log "$ARM_BENCH" ;;
        c) CLIP=$clip LOG_COPY_DIR=$dir/$arm.board "$ARM_C_BOARD" && cp "$dir/$arm.board/c-$MODE.log" "$dir/$arm.log" ;;
        d) CLIP=$clip LOG_COPY_DIR=$dir/$arm.board "$ARM_D_BOARD" && cp "$dir/$arm.board/d-$MODE.log" "$dir/$arm.log" ;;
    esac
}

for arm in $ARMS; do
    run_arm "$arm" "$CLIP" "$WORK/normal" || echo "arm $arm failed on the normal clip" >&2
    run_arm "$arm" "$LONG_CLIP" "$WORK/long" || echo "arm $arm failed on the long clip" >&2
done

python3 "$HERE/clip_loop_table.py" "$WORK/normal" "$WORK/long" $ARMS
