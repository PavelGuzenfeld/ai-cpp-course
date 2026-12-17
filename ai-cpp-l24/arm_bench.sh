#!/bin/bash
set -eu

: "${ARM:?ARM must name a directory under arms/}"
: "${MODE:?MODE must be capacity or realtime}"
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$(mktemp -d)}
ARMS_DIR=${ARMS_DIR:-$HERE/arms}
WARMUP_S=${WARMUP_S:-10}
MEASURE_S=${MEASURE_S:-60}
REPEATS=${REPEATS:-3}
MAX_LOAD=${MAX_LOAD:-1.0}
QUIET_WAIT_S=${QUIET_WAIT_S:-900}
CLIP_URL=${CLIP_URL:-https://upload.wikimedia.org/wikipedia/commons/d/d2/DiagonalCrosswalkYongeDundas.webm}
FFMPEG_IMAGE=${FFMPEG_IMAGE:-jrottenberg/ffmpeg:6.1-alpine}
CLIP=${CLIP:-$WORK/clip.mp4}
LOG=${LOG:-$WORK/arm.log}

case $MODE in
    capacity | realtime) ;;
    *) echo "MODE must be capacity or realtime, got $MODE" >&2; exit 2 ;;
esac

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

fetch_clip() {
    [ -s "$CLIP" ] && return 0
    local download=$WORK/download
    mkdir -p "$download"
    curl -fsSL -o "$download/source.webm" "$CLIP_URL"
    docker run --rm --user "$(id -u):$(id -g)" -v "$download:/in:ro" -v "$(dirname "$CLIP"):/out" \
        "$FFMPEG_IMAGE" -hide_banner -loglevel error -stream_loop 1 -i /in/source.webm -t 75 \
        -vf scale=1920:1080,fps=30,format=yuv420p -an -c:v libx264 -preset veryfast -crf 23 -g 30 \
        "/out/$(basename "$CLIP")"
}

busy_jiffies() {
    awk '/^cpu / { print $2 + $3 + $4 + $7 + $8 + $9 }' /proc/stat
}

cpu_cores() {
    awk -v before="$1" -v after="$2" -v hz="$(getconf CLK_TCK)" -v s="$MEASURE_S" \
        'BEGIN { printf "%.2f", (after - before) / hz / s }'
}

run_repeat() {
    local repeat=$1 out=$WORK/arm.$1 before after
    mkdir -p "$out"
    printf '@@ arm=%s mode=%s repeat=%s measured_s=%s\n' "$ARM" "$MODE" "$repeat" "$MEASURE_S" >>"$LOG"
    require_quiet
    "$ARMS_DIR/$ARM/run" "$MODE" "$CLIP" "$WARMUP_S" "$MEASURE_S" "$out" >"$out/arm.out" 2>&1 &
    local pid=$!
    sleep "$WARMUP_S"
    before=$(busy_jiffies)
    sleep "$MEASURE_S"
    after=$(busy_jiffies)
    if wait "$pid"; then
        cat "$out/arm.out" >>"$LOG"
        printf 'cpu_cores=%s\n' "$(cpu_cores "$before" "$after")" >>"$LOG"
    else
        printf 'NOT_RUN reason=arm %s exited non-zero\n' "$ARM" >>"$LOG"
    fi
}

fetch_clip
: >"$LOG"
for repeat in $(seq 1 "$REPEATS"); do
    run_repeat "$repeat"
done
