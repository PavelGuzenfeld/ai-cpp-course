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
CLIP_A_URL=${CLIP_A_URL:-https://upload.wikimedia.org/wikipedia/commons/d/d2/DiagonalCrosswalkYongeDundas.webm}
CLIP_A_SHA256=${CLIP_A_SHA256:-a497af7a6e905ae265fdc2dffd607eaa64a143ebd935137039a4e115bde0e01e}
CLIP_B_URL=${CLIP_B_URL:-https://upload.wikimedia.org/wikipedia/commons/5/58/Gau-Bischofsheim_-_Eine_Minute_an_der_L_415.webm}
CLIP_B_SHA256=${CLIP_B_SHA256:-764b084a3f92c97f7bfc174da587132f80a23d7dbc677d84ca2edbd98ba34542}
CLIP_USER_AGENT=${CLIP_USER_AGENT:-edge-ai-performance-aware-course-clip-fetch/1.0}
FFMPEG_IMAGE=${FFMPEG_IMAGE:-jrottenberg/ffmpeg@sha256:4641478865a2387bb1d180dd9263e7226dab887c0789e02fa077fe919ef543df}
PROC_STAT=${PROC_STAT:-/proc/stat}
CLK_TCK=${CLK_TCK:-$(getconf CLK_TCK)}
WINDOW_WAIT_S=${WINDOW_WAIT_S:-300}
ARM_EXITED=2
CLIP=${CLIP:-$WORK/clip.mp4}
LOG=${LOG:-$WORK/arm.log}
mkdir -p "$WORK" "$(dirname "$CLIP")"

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

download_pinned() {
    local url=$1 sha=$2 dest=$3
    curl -fsSL -A "$CLIP_USER_AGENT" -o "$dest" "$url"
    echo "$sha  $dest" | sha256sum -c --quiet - >/dev/null 2>&1 || {
        echo "sha256 mismatch for $url, expected $sha" >&2
        exit 1
    }
}

fetch_clip() {
    [ -s "$CLIP" ] && return 0
    local download=$WORK/download normalise=scale=1920:1080,setsar=1,fps=30,format=yuv420p
    mkdir -p "$download"
    download_pinned "$CLIP_A_URL" "$CLIP_A_SHA256" "$download/first.webm"
    download_pinned "$CLIP_B_URL" "$CLIP_B_SHA256" "$download/second.webm"
    docker run --rm --user "$(id -u):$(id -g)" -v "$download:/in:ro" -v "$(dirname "$CLIP"):/out" \
        "$FFMPEG_IMAGE" -hide_banner -loglevel error -i /in/first.webm -i /in/second.webm -t 118 \
        -filter_complex "[0:v]$normalise[a];[1:v]$normalise[b];[a][b]concat=n=2:v=1:a=0[v]" -map "[v]" \
        -an -c:v libx264 -preset veryfast -crf 23 -g 30 "/out/$(basename "$CLIP")"
}

busy_jiffies() {
    awk '/^cpu / { print $2 + $3 + $4 + $7 + $8 + $9 }' "$PROC_STAT"
}

wait_for_file() {
    local file=$1 pid=$2 deadline=$((SECONDS + WINDOW_WAIT_S))
    while [ ! -e "$file" ]; do
        if ! kill -0 "$pid" 2>/dev/null; then
            [ -e "$file" ] && return 0
            return "$ARM_EXITED"
        fi
        [ "$SECONDS" -lt "$deadline" ] || return 1
        sleep 0.05
    done
}

mtime() {
    stat -c %.9Y "$1"
}

not_run() {
    printf '@@ arm=%s mode=%s repeat=%s measured_s=%s\nNOT_RUN reason=%s\n' \
        "$ARM" "$MODE" "$1" "$MEASURE_S" "$2" >>"$LOG"
}

abandon() {
    kill "$1" 2>/dev/null || true
    wait "$1" 2>/dev/null || true
    not_run "$2" "$3"
}

run_repeat() {
    local repeat=$1 out=$WORK/arm.$1 before after elapsed status=0
    mkdir -p "$out"
    require_quiet
    "$ARMS_DIR/$ARM/run" "$MODE" "$CLIP" "$WARMUP_S" "$MEASURE_S" "$out" >"$out/arm.out" 2>&1 &
    local pid=$!
    wait_for_file "$out/window_start" "$pid" || status=$?
    if [ "$status" -eq "$ARM_EXITED" ]; then
        local arm_status=0
        wait "$pid" || arm_status=$?
        not_run "$repeat" "arm $ARM exited with status $arm_status before window_start"
        return 0
    elif [ "$status" -ne 0 ]; then
        abandon "$pid" "$repeat" "no window_start from arm $ARM within ${WINDOW_WAIT_S}s"
        return 0
    fi
    status=0
    before=$(busy_jiffies)
    wait_for_file "$out/window_end" "$pid" || status=$?
    if [ "$status" -eq "$ARM_EXITED" ]; then
        local arm_status=0
        wait "$pid" || arm_status=$?
        not_run "$repeat" "arm $ARM exited with status $arm_status before window_end"
        return 0
    elif [ "$status" -ne 0 ]; then
        abandon "$pid" "$repeat" "no window_end from arm $ARM within ${WINDOW_WAIT_S}s"
        return 0
    fi
    after=$(busy_jiffies)
    if ! wait "$pid"; then
        not_run "$repeat" "arm $ARM exited non-zero"
        return 0
    fi
    elapsed=$(awk -v a="$(mtime "$out/window_start")" -v b="$(mtime "$out/window_end")" 'BEGIN { printf "%.2f", b - a }')
    if ! awk -v s="$elapsed" 'BEGIN { exit !(s > 0) }'; then
        not_run "$repeat" "arm $ARM window_end is not after window_start"
        return 0
    fi
    {
        printf '@@ arm=%s mode=%s repeat=%s measured_s=%s\n' "$ARM" "$MODE" "$repeat" "$elapsed"
        cat "$out/arm.out"
        awk -v before="$before" -v after="$after" -v hz="$CLK_TCK" -v s="$elapsed" \
            'BEGIN { printf "cpu_cores=%.2f\n", (after - before) / hz / s }'
    } >>"$LOG"
}


fetch_clip
: >"$LOG"
for repeat in $(seq 1 "$REPEATS"); do
    run_repeat "$repeat"
done
