#!/usr/bin/env bash
set -euo pipefail

tracefs=${TRACEFS:-/sys/kernel/tracing}
lab=$(dirname "$(readlink -f "$0")")/sched_lab.py

refuse() {
    echo "sched_trace.sh: $1" >&2
    exit 1
}

[ $# -ge 2 ] || refuse "usage: sched_trace.sh OUTPUT SUBCOMMAND [sched_lab.py arguments]"
[ "$(id -u)" -eq 0 ] || refuse "needs root: enabling sched tracepoints in tracefs is a privileged write"
[ -w "$tracefs/instances" ] || refuse "tracefs not writable: $tracefs/instances"

output=$1
shift
instance=$tracefs/instances/l22-sched-$$
reader=

cleanup() {
    trap '' INT TERM HUP
    set +e
    if [ -n "$reader" ]; then
        echo 0 > "$instance/tracing_on"
        sleep 1
        kill "$reader" 2> /dev/null
        wait "$reader" 2> /dev/null
        awk '/^overrun:/ { n += $2 } END { print "sched_trace.sh: overrun events " n + 0 }' "$instance"/per_cpu/cpu*/stats >&2
    fi
    rmdir "$instance"
}

mkdir "$instance"
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
for event in sched_wakeup sched_wakeup_new sched_switch sched_migrate_task; do
    echo 1 > "$instance/events/sched/$event/enable"
done
cat "$instance/trace_pipe" > "$output" &
reader=$!
python3 "$lab" "$@"
