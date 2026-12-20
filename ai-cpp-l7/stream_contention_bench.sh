#!/bin/bash
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
REPEATS=${REPEATS:-4}
MAX_LOAD=${MAX_LOAD:-1.0}
QUIET_WAIT_S=${QUIET_WAIT_S:-900}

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

require_quiet
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
export TMPDIR=$WORK

"$NVCC" -O2 -std=c++17 "$HERE/stream_contention_probe.cu" -o "$WORK/probe"

runs=()
for repeat in $(seq 1 "$REPEATS"); do
    require_quiet
    "$WORK/probe" >"$WORK/run$repeat.out"
    runs+=("$WORK/run$repeat.out")
done

python3 -B "$HERE/stream_contention_table.py" "${runs[@]}"
