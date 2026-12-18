#!/bin/bash
set -u
REPS=${REPS:-40}
SETS=${SETS:-5}
SIZE_MIB=${SIZE_MIB:-8}
LOADAVG_FILE=${LOADAVG_FILE:-/proc/loadavg}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

summarize() {
    sort -k1,1n -k2,2n -k3,3n | awk '
        {
            key = $1 SUBSEP $2
            if (!($1 in seen)) { seen[$1] = 1; order[++levels] = $1 }
            if (!(key in count)) { count[key] = 0; setsof[$1] = setsof[$1] " " $2 }
            samples[key, ++count[key]] = $3
        }
        function nearest_rank(key,    rank) {
            rank = int((99 * count[key] + 99) / 100)
            return samples[key, rank]
        }
        END {
            printf "%-14s %14s %9s %26s\n", "busy_threads", "copy_p99_us", "vs_idle", "copies_per_s_calculated"
            knee = "not reached"
            for (l = 1; l <= levels; l++) {
                busy = order[l]
                n = split(setsof[busy], ids, " ")
                for (i = 1; i <= n; i++) p[i] = nearest_rank(busy SUBSEP ids[i])
                for (i = 2; i <= n; i++) {
                    v = p[i]
                    for (j = i - 1; j >= 1 && p[j] > v; j--) p[j + 1] = p[j]
                    p[j + 1] = v
                }
                p99 = p[int((n + 1) / 2)]
                if (l == 1) idle = p99
                printf "%-14s %14.0f %8.2fx %26.0f\n", busy, p99, p99 / idle, 1000000 / p99
                if (knee == "not reached" && p99 > 1.5 * idle) knee = busy " busy threads"
            }
            printf "knee: %s (first p99 above 1.5x idle)\n", knee
        }'
}

if [ "${1:-}" = "--parse" ]; then
    summarize
    exit 0
fi

read -r load1 _ <"$LOADAVG_FILE"
if ! awk -v l="$load1" 'BEGIN {exit !(l < 1.0)}'; then
    echo "load average $load1 is not below 1.0; the sweep needs an idle board" >&2
    exit 1
fi

CORES=$(getconf _NPROCESSORS_ONLN)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
g++ -O2 -std=c++17 -pthread "$HERE/fabric_victim.cpp" -o "$WORK/fabric_victim" || exit 1

levels=0
for n in $(seq 2 2 "$CORES"); do levels="$levels $n"; done
[ $((CORES % 2)) -eq 1 ] && levels="$levels $CORES"

for n in $levels; do
    "$WORK/fabric_victim" "$n" "$REPS" "$SETS" "$SIZE_MIB" >>"$WORK/samples.txt" || exit 1
done

printf 'copy of %s MiB, %s reps x %s sets, %s cores online\n\n' "$SIZE_MIB" "$REPS" "$SETS" "$CORES"
summarize <"$WORK/samples.txt"
